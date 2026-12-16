// SPDX-License-Identifier: MIT
/* Character-device adapter of the Rust RM API nodes: one control node and one device node
 * per GPU. User memory is copied here; every rule of the protocol lives in Rust
 * (src/nvidia/src/rmapi). */
#include <linux/acpi.h>
#include <linux/atomic.h>
#include <linux/bitops.h>
#include <linux/cache.h>
#include <linux/capability.h>
#include <linux/cdev.h>
#include <linux/cpumask.h>
#include <linux/cred.h>
#include <linux/ctype.h>
#include <linux/delay.h>
#include <linux/device.h>
#include <linux/sysfs.h>
#include <linux/dma-mapping.h>
#include <linux/dma-map-ops.h>
#include <linux/iommu.h>
#include <linux/fdtable.h>
#include <linux/file.h>
#include <linux/fs.h>
#include <linux/highmem.h>
#include <linux/io.h>
#include <linux/list.h>
#include <linux/lockdep.h>
#include <linux/miscdevice.h>
#include <linux/version.h>
#include <linux/mm.h>
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 7, 0)
#include <linux/shrinker.h>
#endif
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/namei.h>
#include <linux/pagemap.h>
#include <linux/pci.h>
#include <linux/pid.h>
#include <linux/pid_namespace.h>
#include <linux/poll.h>
#include <linux/proc_fs.h>
#include <linux/rcupdate.h>
#include <linux/scatterlist.h>
/* the firmware's console as stock nv_get_screen_info reads it (screen_info), where this kernel exports it */
#if defined(NV_RS_HAVE_SYSFB_PRIMARY_DISPLAY)
#include <linux/sysfb.h>
#define NV_RS_FIRMWARE_SCREEN (&sysfb_primary_display.screen)
#elif defined(NV_RS_HAVE_SCREEN_INFO)
#include <linux/screen_info.h>
#define NV_RS_FIRMWARE_SCREEN (&screen_info)
#endif
#include <linux/sched.h>
#include <linux/sched/signal.h>
#include <linux/sched/task.h>
#include <linux/seq_file.h>
#include <linux/slab.h>
#include <linux/sort.h>
#include <linux/string.h>
#include <linux/swiotlb.h>
#include <linux/topology.h>
#include <linux/uaccess.h>
#include <linux/workqueue.h>
#include <linux/vmalloc.h>
#ifdef CONFIG_X86
#include <asm/cpufeature.h>
#include <asm/processor.h>
#include <asm/set_memory.h>
#include <asm/tsc.h>
#endif
#ifdef CONFIG_COMPAT
#include <linux/compat.h>
#endif
#include "dmabuf_p2p.h"
#include "gpu_owner.h"
#include "ioctl_policy.h"
#include "nv_rs_wq.h"
#include "pci_adapter.h"
#include "procfs_params.h"
#include "registry_adapter.h"
#include "rmapi_node.h"
#include "uvm_node.h"
#ifdef CONFIG_PROC_FS
#ifdef __has_include
#if __has_include(<generated/compile.h>)
#include <generated/compile.h>
#endif
#endif
#endif

struct nv_rs_rmapi_gpu {
    u32 domain;
    u8 bus, slot, function, reserved;
    u16 vendor, device;
    u32 irq;
    u64 bar0, bar0_size, bar1, bar1_size, bar2, bar2_size;
    u16 subsystem_vendor, subsystem;
    u8 revision;
    u32 boot0;
    u32 pci_class;
};
struct nv_rs_rmapi_write { u64 address; const u8 *data; size_t length; u8 inline_data[64]; bool use_inline; };
struct nv_rs_os_desc_pin {
    u64 address;
    u64 pages;
    u64 token;
    u32 status;
    bool writable;
    bool taken;
};
extern size_t nv_rs_rmapi_state_size(void);
extern size_t nv_rs_rmapi_state_align(void);
extern int nv_rs_rmapi_init(void *node);
extern int nv_rs_rmapi_gpu_add(void *node, const struct nv_rs_rmapi_gpu *gpu);
extern int nv_rs_rmapi_gpu_remove(void *node, u32 domain, u8 bus, u8 slot);
extern int nv_rs_rmapi_gpu_minor(void *node, u32 domain, u8 bus, u8 slot);
extern int nv_rs_rmapi_gpu_uuid(void *node, u32 gpu_id, u8 *out_uuid);
extern int nv_rs_rmapi_prepare(void *node, u64 owner, u64 file_owner, bool admin, bool control_node,
                               u32 gpu_access, u32 escape, u8 *top, size_t top_length,
                               u64 *address, size_t *length, int *result);
extern int nv_rs_rmapi_prepare_alloc(bool control_node, const u8 *top, size_t top_length,
                                     u64 *address, size_t *length);
extern int nv_rs_rmapi_nested_plan(const u8 *top, size_t top_length, const u8 *params,
                                   size_t params_length, u64 *input, u64 *output, size_t *length);
extern bool nv_rs_rmapi_os_desc_request(u32 escape, const u8 *top, size_t len,
                                        struct nv_rs_os_desc_pin *out);
extern int nv_rs_rmapi_execute(void *node, u64 owner, u64 file_owner, bool admin, bool control_node,
                               u32 gpu_access, u32 escape, u8 *top, size_t top_length,
                               u8 *params, size_t params_length, u8 *nested, size_t nested_length,
                               struct nv_rs_rmapi_write *writes, u32 *write_count,
                               struct nv_rs_os_desc_pin *os_desc, u32 *build_major);
extern size_t nv_rs_rmapi_reserve_build_version(void);
extern void nv_rs_rmapi_finish_build_version(size_t reservation, u32 major);
extern int nv_rs_rmapi_gpu_open(void *node, u32 minor);
extern u32 nv_rs_rmapi_attach_register_count(void);
extern u32 nv_rs_rmapi_attach_register(void *node, u32 minor, u32 index, bool *optional);
extern bool nv_rs_rmapi_gpu_needs_registers(void *node, u32 minor);
extern int nv_rs_rmapi_gpu_attach_registers(void *node, u32 minor, const u32 *values, u32 count);
struct nv_rs_rmapi_cpu_info {
    u32 cpu_type;
    u32 capabilities;
    u32 clock_mhz;
    u32 l1_data_cache_kb;
    u32 l2_data_cache_kb;
    u32 data_cache_line_bytes;
    u32 num_logical_cpus;
    u32 num_physical_cpus;
    u8 name[52];
    u32 family;
    u32 model;
    u8 stepping;
    u32 cores_on_die;
};
extern int nv_rs_rmapi_set_cpu_info(void *node, const struct nv_rs_rmapi_cpu_info *info);
extern int nv_rs_rmapi_set_host_bridge(void *node, u16 vendor, u16 device);
extern int nv_rs_rmapi_set_force_p2p(void *node, u32 force_p2p_mask);
extern bool nv_rs_rmapi_set_gsp_abi(u32 gsp_abi_ver);
extern void nv_rs_rmapi_set_strict_version_check(bool strict);
extern size_t nv_rs_rmapi_get_driver_version(char *version, size_t len);
extern void nv_rs_rmapi_set_driver_version(const char *version, size_t len);
extern int nv_rs_rmapi_hint_caller_version(void *node, u64 file_owner, u32 pid,
                                           const char *version, size_t len);
extern bool nv_rs_rmapi_driver_version_supported(void);
#ifndef NV_RS_PCI_TEST_EDU
extern int nv_rs_profile_select(const u8 *value, size_t len, u8 *version, size_t version_len, u32 *open_items);
extern const char *nv_rs_ga10x_gsp_rm(void);
#endif
/* the release of the selected driver profile (ga10x_gsp_rm), empty on the 580.178.04 path */
static char nv_rs_profile_version[32];
extern int nv_rs_rmapi_gpu_release(void *node, u32 minor);
extern u32 nv_rs_rmapi_register_fd(bool caller_registered, bool target_control,
                                   bool target_registered, bool same_file);
/* the Rust DmabufResolved and DmabufRange */
struct nv_rs_dmabuf_resolved {
    u32 gpu_minor;
    u32 gpu_id;
    u64 client_owner;
    u32 num_ranges;
    u32 reserved;
};
struct nv_rs_dmabuf_range {
    u64 bar1_offset;
    u64 size;
};
extern u32 nv_rs_rmapi_resolve_dmabuf_object(void *node, u64 owner, u64 control_owner,
                                             bool admin, u32 h_client,
                                             u32 h_memory, u64 offset, u64 size,
                                             struct nv_rs_dmabuf_resolved *out,
                                             struct nv_rs_dmabuf_range *ranges, u32 max_ranges,
                                             struct nv_rs_dmabuf_pin *pin);
extern void nv_rs_rmapi_dmabuf_unpin(void *node, const struct nv_rs_dmabuf_pin *pin);
extern int nv_rs_rmapi_copy_fault(u32 escape, u8 *top, size_t top_length, bool output);
extern int nv_rs_rmapi_close(void *node, u64 owner);
extern u32 nv_rs_rmapi_drain_uvm_unpins(void);
extern u32 nv_rs_rmapi_rc_recover_fault(u32 gpu_id, u64 inst_ptr, u32 xid_code,
                                        u32 *ch_out, u32 *tsg_out, u32 *diag_out);
extern u32 nv_rs_rmapi_rc_recover_pgraph_fault(u32 gpu_id, u64 runtime_gen, u64 inst_ptr,
                                               u32 xid_code, u32 *ch_out, u32 *tsg_out,
                                               u32 *diag_out, bool *stale_out, bool *retry_out);
extern void nv_rs_rmapi_service_interrupts_for_gpu(u32 gpu_id);
extern void nv_rs_rmapi_hbm_slot_reclaim(void *node, u32 gpu_id);
extern bool nv_rs_modeset_register_gpu(u32 gpu_id, u32 domain, u8 bus, u8 slot, u8 function,
                                       void *os_device_ptr);
extern bool nv_rs_modeset_unregister_gpu(u32 gpu_id);
extern u8 nv_rs_uvm_dma_bits_for_boot0(u32 boot0);

struct nv_rs_gpu_nice_row {
    u32 pid;
    u32 uid;
    s32 linux_nice;
    s32 gpu_nice;
    u64 timeslice_us;
    u64 start_time;
    u16 gr_tsgs;
    u16 ce_tsgs;
    u16 other_tsgs;
    u8 has_override;
    u8 is_desktop;
    u8 class_id;
    u8 interleave;
    u8 gfx_preempt;
    u8 compute_preempt;
    char comm[16];
    u8 interleave_fallback;
    u8 ambiguous_pid;
    u8 pad[2];
};
extern int nv_rs_gpu_nice_set_policy(void *node, int auto_nice, int desktop_boost,
                                     int preempt_policy, bool drain);
extern void nv_rs_gpu_nice_get_policy(void *node, u32 *auto_out, u32 *desktop_out, u32 *preempt_out,
                                      u32 *pids_out, u32 *tsgs_out);
extern void nv_rs_gpu_nice_refresh_fallbacks(void *node);
extern int nv_rs_gpu_nice_get_row(void *node, u32 index, struct nv_rs_gpu_nice_row *out);
extern u32 nv_rs_gpu_nice_active_count(void *node);
extern bool nv_rs_gpu_nice_has_tracked(void *node);
extern u32 nv_rs_gpu_nice_list_pids(void *node, u32 *out_pids, u32 cap);
extern int nv_rs_gpu_nice_query_pid(void *node, u32 pid, u64 live_start_time, u32 *uid_out,
                                    s32 *eff_nice_out, s32 *linux_nice_out, u8 *has_override_out);
extern s32 nv_rs_gpu_nice_preview_nice(void *node, u32 pid, u64 live_start_time, s32 live_nice,
                                       const u8 *comm, size_t comm_len,
                                       bool live_has_desktop_cap, bool ignore_override);
extern int nv_rs_gpu_nice_set_pid(void *node, u32 pid, u64 start_time, u32 uid, const u8 *comm,
                                  size_t comm_len, int has_desktop_cap, s32 linux_nice,
                                  s32 override_nice, bool clear_override, int admin_desktop);
extern int nv_rs_gpu_nice_sync_pid(void *node, u32 pid, u64 start_time, u32 uid, s32 linux_nice,
                                   const u8 *comm, size_t comm_len, int has_desktop_cap,
                                   bool alive, bool drain);
extern void nv_rs_gpu_nice_drain(void *node, bool tick_backoff);
extern int nv_rs_gpu_nice_desktop_comm(void *node, bool add, const u8 *name, size_t name_len);
extern size_t nv_rs_gpu_nice_copy_custom_comms(void *node, u8 *out, size_t cap);
extern int nv_rs_gpu_nice_drm_master(void *node, u32 gpu_id, u32 pid, u64 start_time);

/* One lock for the whole node: it stands in for the original's RM API lock. User copies
 * are made outside it. */
static DEFINE_MUTEX(nv_rs_rmapi_lock);
/* Portable waiter count (works on all kernels 5.15–7.3+ and PREEMPT_RT without
 * reaching into struct mutex internals). Uncontended fast path succeeds on
 * mutex_trylock() with zero extra atomic traffic on nv_rs_rmapi_lock_waiters. */
static atomic_t nv_rs_rmapi_lock_waiters = ATOMIC_INIT(0);

static inline void nv_rs_rmapi_lock_acquire(void)
{
    if (likely(mutex_trylock(&nv_rs_rmapi_lock)))
        return;
    atomic_inc(&nv_rs_rmapi_lock_waiters);
    mutex_lock(&nv_rs_rmapi_lock);
    atomic_dec(&nv_rs_rmapi_lock_waiters);
}

static inline int nv_rs_rmapi_lock_acquire_interruptible(void)
{
    int rc;

    if (likely(mutex_trylock(&nv_rs_rmapi_lock)))
        return 0;
    atomic_inc(&nv_rs_rmapi_lock_waiters);
    rc = mutex_lock_interruptible(&nv_rs_rmapi_lock);
    atomic_dec(&nv_rs_rmapi_lock_waiters);
    return rc;
}

#ifndef NV_RS_PCI_TEST_EDU
extern void nv_rs_uvm_reclaim_backings(void);
extern bool nv_rs_uvm_drain_deferred_work(void);
void nv_rs_uvm_queue_backing_reclaim(bool retry);

static void nv_rs_uvm_backing_reclaim_workfn(struct work_struct *work)
{
    nv_rs_uvm_reclaim_backings();
    if (nv_rs_uvm_drain_deferred_work())
        nv_rs_uvm_queue_backing_reclaim(true);
}

static DECLARE_DELAYED_WORK(nv_rs_uvm_backing_reclaim_work, nv_rs_uvm_backing_reclaim_workfn);
static DEFINE_SPINLOCK(nv_rs_uvm_backing_reclaim_lock);
static bool nv_rs_uvm_backing_reclaim_stopping;

void nv_rs_uvm_queue_backing_reclaim(bool retry)
{
    unsigned long flags;

    spin_lock_irqsave(&nv_rs_uvm_backing_reclaim_lock, flags);
    if (!nv_rs_uvm_backing_reclaim_stopping)
        schedule_delayed_work(&nv_rs_uvm_backing_reclaim_work, retry ? msecs_to_jiffies(100) : 0);
    spin_unlock_irqrestore(&nv_rs_uvm_backing_reclaim_lock, flags);
}
#endif

/* PID identity and lifetime wrappers for the Rust build-version table. */
struct pid *nv_rs_rmapi_current_tgid(bool retain);
struct pid *nv_rs_rmapi_current_tgid(bool retain)
{
    struct pid *tgid = task_tgid(current);

    return retain ? get_pid(tgid) : tgid;
}

void nv_rs_rmapi_put_tgid(struct pid *tgid);
void nv_rs_rmapi_put_tgid(struct pid *tgid)
{
    put_pid(tgid);
}

bool nv_rs_rmapi_tgid_alive(struct pid *tgid);
bool nv_rs_rmapi_tgid_alive(struct pid *tgid)
{
    bool alive;

    rcu_read_lock();
    alive = pid_task(tgid, PIDTYPE_TGID) != NULL;
    rcu_read_unlock();
    return alive;
}

/* The UVM node and GA10x code take this lock to change the object tables, use GSP-RM's RPC
 * channel or access video memory through the BAR0 window. Acquire it before the UVM lock.
 * The ioctl pins user pages before acquiring this lock. */
void nv_rs_rmapi_node_lock(void);
void nv_rs_rmapi_node_lock(void)
{
    nv_rs_rmapi_lock_acquire();
}
int nv_rs_rmapi_node_trylock(void);
int nv_rs_rmapi_node_trylock(void)
{
    return mutex_trylock(&nv_rs_rmapi_lock);
}
void nv_rs_rmapi_node_unlock(void);
void nv_rs_rmapi_node_unlock(void)
{
    mutex_unlock(&nv_rs_rmapi_lock);
}
bool nv_rs_rmapi_lock_is_contended(void);
bool nv_rs_rmapi_lock_is_contended(void)
{
    return atomic_read(&nv_rs_rmapi_lock_waiters) > 0;
}
/* Dedicated leaf spinlock guarding the lock-decoupled 0x00da SemaphoreSurface
 * fast table in gsp_route.rs. Using a real Linux spinlock disables preemption
 * on SMP preempt (and inherits priority on PREEMPT_RT) so SCHED_FIFO
 * ga10x_thread cannot stall behind a preempted SCHED_OTHER holder. */
static DEFINE_SPINLOCK(nv_rs_fast_semsurf_lock);
void nv_rs_fast_semsurf_lock_acquire(void);
void nv_rs_fast_semsurf_lock_acquire(void)
{
    spin_lock(&nv_rs_fast_semsurf_lock);
}
void nv_rs_fast_semsurf_lock_release(void);
void nv_rs_fast_semsurf_lock_release(void)
{
    spin_unlock(&nv_rs_fast_semsurf_lock);
}
/* Leaf mutex serializing GLOBAL_VERSION_STORE reads/writes so preemptible and PREEMPT_RT
 * kernels cannot livelock a same-CPU reader against a preempted writer. Zero inner locks. */
static DEFINE_MUTEX(nv_rs_version_lock_mtx);
void nv_rs_version_lock(void);
void nv_rs_version_lock(void)
{
    mutex_lock(&nv_rs_version_lock_mtx);
}
void nv_rs_version_unlock(void);
void nv_rs_version_unlock(void)
{
    mutex_unlock(&nv_rs_version_lock_mtx);
}
static void *nv_rs_rmapi_state;
static DEFINE_SPINLOCK(nv_rs_gpu_nice_sched_lock);
static atomic_t nv_rs_gpu_nice_stopping = ATOMIC_INIT(0);
static void nv_rs_gpu_nice_work_fn(struct work_struct *work);
static DECLARE_DELAYED_WORK(nv_rs_gpu_nice_work, nv_rs_gpu_nice_work_fn);

#ifndef NV_RS_PCI_TEST_EDU
/* RUSD: the 620-layout shadows of GSP-RM 580 buffers that 0xde objects map are refreshed from
 * GSP-RM's page at the poll interval (gsp_route::rusd_refresh) while any is mapped. */
extern u32 nv_rs_rusd_refresh(void *node);
static atomic_t nv_rs_rusd_stopping = ATOMIC_INIT(0);
static void nv_rs_rusd_work_fn(struct work_struct *work);
static DECLARE_DELAYED_WORK(nv_rs_rusd_work, nv_rs_rusd_work_fn);

/* Rust side, nv_rs_rmapi_lock held; a pending refresh keeps its time. */
void nv_rs_rusd_schedule(u32 ms);
void nv_rs_rusd_schedule(u32 ms)
{
    if (!atomic_read(&nv_rs_rusd_stopping))
        schedule_delayed_work(&nv_rs_rusd_work, msecs_to_jiffies(ms));
}

static void nv_rs_rusd_work_fn(struct work_struct *work)
{
    u32 ms = 0;

    nv_rs_rmapi_lock_acquire();
    if (nv_rs_rmapi_state && !atomic_read(&nv_rs_rusd_stopping))
        ms = nv_rs_rusd_refresh(nv_rs_rmapi_state);
    mutex_unlock(&nv_rs_rmapi_lock);
    if (ms)
        nv_rs_rusd_schedule(ms);
}
#endif

static int gpu_nice_auto = 1;
static int gpu_desktop_boost = 1;

static void nv_rs_gpu_nice_apply_params_locked(bool drain)
{
    if (!nv_rs_rmapi_state)
        return;
    (void)nv_rs_gpu_nice_set_policy(nv_rs_rmapi_state,
                                    READ_ONCE(gpu_nice_auto) ? 1 : 0,
                                    READ_ONCE(gpu_desktop_boost) ? 1 : 0,
                                    -1,
                                    drain);
}

static void nv_rs_gpu_nice_schedule_if_active(bool has_tracked)
{
    unsigned long flags;

    if (!has_tracked)
        return;
    spin_lock_irqsave(&nv_rs_gpu_nice_sched_lock, flags);
    if (!atomic_read(&nv_rs_gpu_nice_stopping))
        queue_delayed_work(NV_RS_SYSTEM_DFL_WQ, &nv_rs_gpu_nice_work, msecs_to_jiffies(250));
    spin_unlock_irqrestore(&nv_rs_gpu_nice_sched_lock, flags);
}

static int nv_rs_gpu_nice_param_set(const char *val, const struct kernel_param *kp)
{
    int v = 0;
    int rc = kstrtoint(val, 0, &v);

    if (rc)
        return rc;
    if (v != 0 && v != 1)
        return -EINVAL;
    if (nv_rs_rmapi_state && !atomic_read(&nv_rs_gpu_nice_stopping)) {
        bool has_tracked = false;
        if (nv_rs_rmapi_lock_acquire_interruptible())
            return -ERESTARTSYS;
        WRITE_ONCE(*(int *)kp->arg, v);
        if (nv_rs_rmapi_state && !atomic_read(&nv_rs_gpu_nice_stopping)) {
            nv_rs_gpu_nice_apply_params_locked(true);
            has_tracked = nv_rs_gpu_nice_has_tracked(nv_rs_rmapi_state);
        }
        mutex_unlock(&nv_rs_rmapi_lock);
        nv_rs_gpu_nice_schedule_if_active(has_tracked);
    } else {
        WRITE_ONCE(*(int *)kp->arg, v);
    }
    return 0;
}

static const struct kernel_param_ops nv_rs_gpu_nice_param_ops = {
    .set = nv_rs_gpu_nice_param_set,
    .get = param_get_int,
};

module_param_cb(gpu_nice_auto, &nv_rs_gpu_nice_param_ops, &gpu_nice_auto, 0644);
MODULE_PARM_DESC(gpu_nice_auto,
                 "Automatically map Linux process nice (-20..+19) to GPU TSG priority (1=on, 0=off)");

module_param_cb(gpu_desktop_boost, &nv_rs_gpu_nice_param_ops, &gpu_desktop_boost, 0644);
MODULE_PARM_DESC(gpu_desktop_boost,
                 "Protect interactive desktop/compositor GPU workloads with HIGH interleave (1=on, 0=off)");

/* Caller holds rcu_read_lock(). Returns a live thread in `leader`'s thread group,
 * or NULL when the entire thread group has exited (including unreaped zombies). */
static struct task_struct *nv_rs_live_tg_thread(struct task_struct *leader)
{
    struct signal_struct *sig;
    struct task_struct *t;

    if (!leader || !pid_alive(leader))
        return NULL;
    if (!READ_ONCE(leader->exit_state))
        return leader;
    sig = READ_ONCE(leader->signal);
    if (!sig)
        return NULL;
    __for_each_thread(sig, t) {
        if (!READ_ONCE(t->exit_state))
            return t;
    }
    return NULL;
}

/* Caller holds rcu_read_lock(). Resolves TGID-instance start time from `leader` and
 * derives live task metadata (nice, uid, euid, desktop capability, comm) from the same
 * `nv_rs_live_tg_thread(leader)` selector used by polling and ioctl paths. */
static bool nv_rs_sample_tg_meta_rcu(struct task_struct *leader,
                                     u64 *start_time_out,
                                     s32 *nice_out,
                                     u32 *uid_out,
                                     u32 *euid_out,
                                     u8 *comm_out,
                                     size_t comm_len,
                                     bool *trusted_cap_out)
{
    struct task_struct *live = nv_rs_live_tg_thread(leader);
    const struct cred *cred;

    if (!live)
        return false;
    cred = __task_cred(live);
    if (start_time_out)
        *start_time_out = leader->start_boottime;
    if (nice_out)
        *nice_out = task_nice(live);
    if (uid_out)
        *uid_out = cred ? from_kuid_munged(&init_user_ns, cred->uid) : (u32)-1;
    if (euid_out)
        *euid_out = cred ? from_kuid_munged(&init_user_ns, cred->euid) : (u32)-1;
    if (trusted_cap_out) {
        *trusted_cap_out = cred && cred->user_ns == &init_user_ns &&
            (cap_raised(cred->cap_effective, CAP_SYS_NICE) ||
             cap_raised(cred->cap_effective, CAP_SYS_ADMIN));
    }
    if (comm_out && comm_len) {
        size_t n = min_t(size_t, comm_len - 1, TASK_COMM_LEN - 1);
        task_lock(live);
        memcpy(comm_out, live->comm, n);
        task_unlock(live);
        comm_out[n] = '\0';
    }
    return true;
}

static struct task_struct *nv_rs_current_tg_leader_rcu(void)
{
    struct task_struct *leader = READ_ONCE(current->group_leader);
    return leader ? leader : current;
}

static int nv_rs_pid_info(u32 init_pid, u64 *start_time_out, s32 *nice_out, u32 *uid_out,
                          u32 *euid_out, u8 *comm_out, size_t comm_len, bool *trusted_cap_out)
{
    struct pid *p;
    struct task_struct *leader;
    int rc = -ESRCH;

    if (!init_pid)
        return -EINVAL;
    rcu_read_lock();
    p = find_pid_ns((pid_t)init_pid, &init_pid_ns);
    leader = p ? pid_task(p, PIDTYPE_TGID) : NULL;
    if (nv_rs_sample_tg_meta_rcu(leader, start_time_out, nice_out, uid_out, euid_out,
                                 comm_out, comm_len, trusted_cap_out))
        rc = 0;
    rcu_read_unlock();
    return rc;
}

static void nv_rs_gpu_nice_reap_dead_locked(void)
{
    u32 pids[64];
    u32 count, i;

    if (!nv_rs_rmapi_state)
        return;
    count = nv_rs_gpu_nice_list_pids(nv_rs_rmapi_state, pids, ARRAY_SIZE(pids));
    for (i = 0; i < count; i++) {
        u64 st = 0;
        if (nv_rs_pid_info(pids[i], &st, NULL, NULL, NULL, NULL, 0, NULL) != 0) {
            (void)nv_rs_gpu_nice_sync_pid(nv_rs_rmapi_state, pids[i], 0, 0, 0, NULL, 0,
                                          -1, false, false);
        } else {
            (void)nv_rs_gpu_nice_query_pid(nv_rs_rmapi_state, pids[i], st, NULL, NULL, NULL,
                                           NULL);
        }
    }
}

static void nv_rs_gpu_nice_sync_all_locked(bool tick_backoff)
{
    u32 pids[64];
    u32 count, i;

    if (!nv_rs_rmapi_state)
        return;
    nv_rs_gpu_nice_apply_params_locked(false);
    count = nv_rs_gpu_nice_list_pids(nv_rs_rmapi_state, pids, ARRAY_SIZE(pids));
    for (i = 0; i < count; i++) {
        u64 start_time = 0;
        s32 lnice = 0;
        u32 uid = 0;
        bool trusted_cap = false;
        u8 comm[16] = { 0 };
        int rc = nv_rs_pid_info(pids[i], &start_time, &lnice, &uid, NULL, comm, sizeof(comm),
                                &trusted_cap);
        (void)nv_rs_gpu_nice_sync_pid(nv_rs_rmapi_state, pids[i], start_time, uid, lnice,
                                      (rc == 0) ? comm : NULL,
                                      (rc == 0) ? strnlen((const char *)comm, sizeof(comm)) : 0,
                                      (rc == 0) ? (trusted_cap ? 1 : 0) : -1,
                                      rc == 0, false);
    }
    nv_rs_gpu_nice_drain(nv_rs_rmapi_state, tick_backoff);
}

static void nv_rs_gpu_nice_work_fn(struct work_struct *work)
{
    bool has_tracked = false;
    (void)work;

    if (atomic_read(&nv_rs_gpu_nice_stopping))
        return;
    nv_rs_rmapi_lock_acquire();
    if (nv_rs_rmapi_state && !atomic_read(&nv_rs_gpu_nice_stopping)) {
        nv_rs_gpu_nice_sync_all_locked(true);
        has_tracked = nv_rs_gpu_nice_has_tracked(nv_rs_rmapi_state);
    }
    mutex_unlock(&nv_rs_rmapi_lock);
    nv_rs_gpu_nice_schedule_if_active(has_tracked);
}

/* Kernel-verified DRM Master hook invoked from nvidia_rs_drm -> nvidia_rs_modeset
 * on active master detection (`atomic_commit` slow path on master change) and
 * `master_drop` (`pid == 0`). `start_time` matches `leader->start_boottime`. */
void nv_rs_gpu_nice_set_drm_master(u32 gpu_id, u32 pid, u64 start_time);
void nv_rs_gpu_nice_set_drm_master(u32 gpu_id, u32 pid, u64 start_time)
{
    bool has_tracked = false;

    if (!nv_rs_rmapi_state || atomic_read(&nv_rs_gpu_nice_stopping))
        return;
    mutex_lock(&nv_rs_rmapi_lock);
    if (nv_rs_rmapi_state && !atomic_read(&nv_rs_gpu_nice_stopping)) {
        nv_rs_gpu_nice_apply_params_locked(false);
        (void)nv_rs_gpu_nice_drm_master(nv_rs_rmapi_state, gpu_id, pid, start_time);
        has_tracked = nv_rs_gpu_nice_has_tracked(nv_rs_rmapi_state);
    }
    mutex_unlock(&nv_rs_rmapi_lock);
    nv_rs_gpu_nice_schedule_if_active(has_tracked);
}
EXPORT_SYMBOL_GPL(nv_rs_gpu_nice_set_drm_master);
#define NV_RS_RMAPI_MAX_GPUS 32
#define NV_RS_ESC_RM_GET_EVENT_DATA 0x52
#define NV_RS_ESC_REGISTER_FD 0xc9
#define NV_RS_ESC_ALLOC_OS_EVENT 0xce
#define NV_RS_ESC_FREE_OS_EVENT 0xcf
#define NV_RS_ESC_QUERY_DEVICE_INTR 0xd5
#define NV_RS_ESC_SET_NUMA_STATUS 0xd8
#define NV_RS_ESC_EXPORT_TO_DMABUF_FD 0xd9
#define NV_RS_DMABUF_EXPORT_IOCTL_SIZE 2608U
struct nv_rs_file_map_record {
    u64 owner;
    void *alloc_ptr;
    u64 page_index;
    u64 io_phys;
    u64 io_bytes;
    u32 protection;
    u32 caching;
    bool is_io;
};
struct nv_rs_io_scatter_seg {
    u64 io_phys;
    u64 io_bytes;
    u64 end_off;
};
struct nv_rs_io_scatter {
    u32 count;
    u32 pad;
    struct nv_rs_io_scatter_seg segs[];
};
struct nv_rs_extent {
    u64 base;
    u64 last;
};
extern int nv_rs_file_map_insert_alloc(u64 owner, void *alloc_ptr, u64 page_index,
                                       u32 protection, u32 caching);
extern int nv_rs_file_map_insert_io(u64 owner, u64 io_phys, u64 io_bytes,
                                    u32 protection, u32 caching);
extern int nv_rs_file_map_insert_io_scatter(u64 owner, void *scatter_ptr, u64 io_bytes,
                                            u32 protection, u32 caching);
extern bool nv_rs_file_map_get(u64 owner, struct nv_rs_file_map_record *out);
extern bool nv_rs_file_map_take(u64 owner, struct nv_rs_file_map_record *out);
extern void *nv_rs_file_map_remove(u64 owner);
extern u32 nv_rs_gpu_slot_activate(u32 minor, u32 gpu_id, u64 bar0, u64 bar0_size,
                                   u64 bar1, u64 bar1_size);
extern u32 nv_rs_gpu_slot_deactivate(u32 minor);
extern bool nv_rs_gpu_slot_is_live_gen(u32 minor, u32 generation);
extern bool nv_rs_gpu_slot_set_numa(u32 minor, s32 status);
extern bool nv_rs_gpu_slot_validate_bar0(u32 minor, u32 generation, u64 offset, u64 length,
                                         u64 *out_phys);
extern bool nv_rs_gpu_slot_validate_bar1(u32 minor, u32 generation, u64 aligned_off,
                                         u64 aligned_len, u64 raw_off, u64 *out_io_phys,
                                         u64 *out_user_addr);

/* The opened file is the owner of the clients allocated through it. `gpu` is the device
 * node's minor number in the Rust GPU table, or -1 for the control node. `control` is the
 * control file NV_ESC_REGISTER_FD associated with this file; the reference is held until
 * release, as the original holds the control file's reference. Per-file mmap contexts live
 * in Rust's `FileMappingLedger` (`src/nvidia/src/rmapi/alloc_registry.rs`). */
struct nv_rs_dyn_bar1_map;

#define NV_RS_EVENT_QUEUE_MAX 4096u

struct nv_rs_rmapi_event_node {
    struct list_head list;
    u32 h_object;
    u32 notify_index;
    u32 info32;
    u16 info16;
};

/* Matches stock `NvUnixEvent` (nvos.h): 16 bytes with trailing 2-byte alignment padding. */
struct nv_rs_unix_event {
    u32 h_object;
    u32 notify_index;
    u32 info32;
    u16 info16;
    u16 reserved;
};

struct nv_rs_rmapi_file {
    u64 owner;
    int gpu;
    /* Generation of the device node the file was opened on: a file that outlives its GPU
     * must not count for a later GPU that reuses the minor number. */
    unsigned int generation;
    struct file *control;
    struct file *file;
    struct file *userd_control;
    unsigned long userd_pgoff;
    bool userd_file;
    u32 userd_gpu_id;
    u32 userd_block;
    /* One reference per successful RM map, protected by the USERD lock. */
    u32 userd_map_refs;
    struct list_head userd_link;
    /* Active dynamic BAR1 mapping attached to this GPU file (protected by nv_rs_dyn_bar1_lock). */
    struct nv_rs_dyn_bar1_map *dyn_bar1_map;
    wait_queue_head_t wait;
    /* bit 0 = a dataless OS event was posted to this file (nv_rs_rmapi_file_post) */
    unsigned long events;
    /* FIFO of data-bearing OS events (`NV_ESC_RM_GET_EVENT_DATA` -> `NvUnixEvent`). */
    spinlock_t event_lock;
    struct list_head event_queue;
    u32 event_queue_len;
    /* Deferred free so hardirq fast-post can drop `nv_rs_fast_nonstall_lock` before waking. */
    struct rcu_head rcu;
};
#define NV_RS_RMAPI_GCX_GC6 0x1   /* PDB_PROP_GPU_RTD3_GC6_SUPPORTED */
#define NV_RS_RMAPI_GCX_GCOFF 0x2 /* PDB_PROP_GPU_RTD3_GCOFF_SUPPORTED or _LEGACY_GCOFF_SUPPORTED */
struct nv_rs_rmapi_gpu_node {
    struct miscdevice misc;
    char name[32];
    char bdf[32];
    bool live;
    bool pascal_userd_gpu;
    bool userd_runtime_live;
    bool userd_pm_lost;
    bool dyn_bar1_runtime_live;
    bool dyn_bar1_pm_lost;
    unsigned int generation;
    /* Register access of the GPU (nv_rs_rmapi_node_gpu_reader); NULL without one. */
    int (*read32)(void *cookie, u64 offset, u32 *value);
    void (*release)(void *cookie);
    void *cookie;
    struct nv_rs_gpu_owner *owner;
    struct device *dev;
    struct pci_dev *pdev;
    u32 gpu_id;
    u32 boot0;
    u8 dma_bits;
    u16 device_id;
    u32 irq;
    bool is_platform;
    atomic_t runtime_start_users;
    /* NV_RS_RMAPI_GCX_*: GC6 / GC-OFF support from the GSP-RM static config (nv_rs_rmapi_set_gcx_support). */
    atomic_t gcx_support;
    atomic_t idle_pstate_mode;
    atomic64_t idle_pstate_transitions;
    atomic64_t idle_pstate_total_secs;
    atomic64_t power_cap_mw;
    atomic_t tensor_fp32_rate;
    int minor_index;
#ifdef CONFIG_PROC_FS
    struct proc_dir_entry *proc_dir;
    struct proc_dir_entry *caps_dir;
#endif
};
static DECLARE_WAIT_QUEUE_HEAD(nv_rs_rmapi_owner_wq);
#define NV_RS_RMAPI_ATTACH_REGISTERS 48
/* Indexed by the minor number the Rust table gave the GPU; guarded by nv_rs_rmapi_lock. */
static struct nv_rs_rmapi_gpu_node nv_rs_rmapi_gpu_nodes[NV_RS_RMAPI_MAX_GPUS];
static DEFINE_SPINLOCK(nv_rs_rmapi_gpu_dev_lock);
static DEFINE_MUTEX(nv_rs_rmapi_alloc_lock);
/* Revoke serializes zaps and keeps file contexts alive across the unlocked zap.
 * mmap/fault take only USERD then allocation lock, never the revoke or RM lock. */
static DEFINE_MUTEX(nv_rs_rmapi_userd_revoke_lock);
static DEFINE_MUTEX(nv_rs_rmapi_userd_lock);
static LIST_HEAD(nv_rs_rmapi_userd_files);
static unsigned long nv_rs_rmapi_userd_last_pgoff;
static const struct file_operations nv_rs_rmapi_operations;
static const struct file_operations nv_rs_rmapi_gpu_operations;
static const struct file_operations nv_rs_rmapi_gpu_cdev_operations;

#define NV_RS_NV_MAJOR 195
#define NV_RS_NV_CTL_MINOR 255
static bool nv_rs_chrdev_ctl_registered;
static bool nv_rs_chrdev_gpu_registered;
static bool nv_rs_std_major_ready;
static struct cdev nv_rs_rmapi_ctl_cdev;
static struct cdev nv_rs_rmapi_gpu_cdev;
static bool nv_rs_sysfs_nvidia_linked;

static inline bool nv_rs_is_gpu_file(const struct file *file)
{
    return file && (file->f_op == &nv_rs_rmapi_gpu_operations ||
                    file->f_op == &nv_rs_rmapi_gpu_cdev_operations);
}

static struct nv_rs_rmapi_file *nv_rs_rmapi_context(struct file *file, int gpu)
{
    struct nv_rs_rmapi_file *context = kzalloc(sizeof(*context), GFP_KERNEL);
    if (!context)
        return NULL;
    context->owner = (u64)(unsigned long)context;
    context->gpu = gpu;
    context->file = file;
    INIT_LIST_HEAD(&context->userd_link);
    init_waitqueue_head(&context->wait);
    spin_lock_init(&context->event_lock);
    INIT_LIST_HEAD(&context->event_queue);
    return context;
}

/* System memory of the RM API (class 0x3e): the operating-system side the Rust provider
 * src/nvidia/kernel/rmapi_memory.rs calls. Every function below runs under
 * nv_rs_rmapi_lock, from an ioctl or a release of one of this driver's RM API nodes; none
 * touches a device. The pages are ordinary kernel pages. On x86 an allocation of the
 * uncached or write-combined cache type gets an uncached kernel mapping and user mappings
 * of its type, as the original's (nv_set_memory_type, nv_encode_caching); elsewhere it
 * stays cached. Pinned user pages (0x71) whose range lies wholly in uncached user mappings of
 * such allocations get uncached kernel and user mappings, those wholly in write-combined ones
 * write-combined mappings; any other range that lies partly in them is refused
 * (NV_ERR_INVALID_ADDRESS).
 *
 * An allocation lives while it has users: the RM object (until nv_rs_rmapi_os_free_pages)
 * and every file that carries a mapping context of it (until the file is released; the
 * original defers its nv_free_pages the same way), and every pinned-user-pages record whose
 * range was pinned through a user mapping of it (until that record is destroyed). User
 * mappings do not count: the page references vm_insert_page took keep their pages after the
 * record is gone. */
#define NV_RS_RMAPI_MEMORY_MAX_PAGES ((256ull << 20) >> PAGE_SHIFT)
static u64 nv_rs_rmapi_memory_max_pages(void)
{
    u64 live_gpus = 0;
    u64 base_pages;
    int i;
    for (i = 0; i < NV_RS_RMAPI_MAX_GPUS; i++) {
        if (nv_rs_rmapi_gpu_nodes[i].live)
            live_gpus++;
    }
    if (live_gpus == 0)
        live_gpus = 1;
    base_pages = live_gpus * NV_RS_RMAPI_MEMORY_MAX_PAGES;
    if (nv_rs_runtime_engines()) {
        u64 ram_half = (u64)totalram_pages() / 2;
        if (ram_half > base_pages)
            return ram_half;
    }
    return base_pages;
}
/* Ceiling for every page this file holds, allocated or pinned user memory together: 7/8 of
 * RAM, so the two budgets cannot add up past what the host has. */
static u64 nv_rs_rmapi_total_max_pages(void)
{
    u64 ram = (u64)totalram_pages();
    return ram - ram / 8;
}
#define NV_RS_STATUS_BUSY_RETRY 0x03
#define NV_RS_STATUS_INSUFFICIENT_RESOURCES 0x1a
#define NV_RS_STATUS_INVALID_ADDRESS 0x1e
#define NV_RS_STATUS_INVALID_ARGUMENT 0x1f
#define NV_RS_STATUS_INVALID_STATE 0x40
#define NV_RS_STATUS_NO_MEMORY 0x51
#define NV_RS_STATUS_NOT_SUPPORTED 0x56
#define NV_RS_STATUS_OBJECT_NOT_FOUND 0x57
#define NV_RS_STATUS_STATE_IN_USE 0x63
/* Rust-owned allocation/refcount/budget registry (src/nvidia/kernel/rmapi_memory.rs). */
bool nv_rs_alloc_reg_can_admit(u64 count, bool user_pinned, bool pool_reuse, u64 pool_pages,
                               u64 total_max, u64 mem_max);
bool nv_rs_alloc_reg_insert(void *alloc_ptr, u64 count, u64 charge, u64 map_charge, bool user_pinned,
                             u64 *out_token);
/* Admission that keeps the charge reserved until nv_rs_alloc_reg_insert takes it over, or nv_rs_alloc_reg_unreserve
 * returns it: the pages a charge pays for are produced with nv_rs_rmapi_alloc_lock released, so a check that only
 * reads the budget (nv_rs_alloc_reg_can_admit) lets every caller in flight spend the same headroom. */
bool nv_rs_alloc_reg_reserve(u64 count, bool user_pinned, bool pool_reuse, u64 pool_pages, u64 total_max,
                             u64 mem_max);
void nv_rs_alloc_reg_unreserve(u64 count, bool user_pinned);
/* The encoded addresses of a record's first per-device DMA map, admitted with the record (nv_rs_rmapi_pin_charge,
 * nv_rs_rmapi_os_alloc_pages) and taken over by that map (nv_rs_alloc_reg_charge_map), so a record admitted up to a
 * ceiling can still be mapped. */
bool nv_rs_alloc_reg_reserve_map(u64 pages, bool user_pinned, u64 pool_pages, u64 total_max, u64 mem_max);
void nv_rs_alloc_reg_unreserve_map(u64 pages, bool user_pinned);
void nv_rs_alloc_reg_pool_popped(u64 pages);
u64 nv_rs_alloc_reg_pool_claim(void);
u64 nv_rs_alloc_reg_reserved_pages(void);
/* The pool size to trim to before retrying a failed admission (AllocLedger::pool_trim_target): accounts for live
 * driver charges and both budget limits, and returns false - without a target - when even an empty pool cannot
 * admit the request, so the retained pool is not evicted for nothing. */
bool nv_rs_alloc_reg_pool_trim_target(u64 count, u64 map_pages, u64 pool_pages, u64 total_max, u64 mem_max,
                                      u64 *out_target);
bool nv_rs_alloc_reg_pool_trim_target_fresh(u64 pages, bool user_pinned, u64 pool_pages, u64 total_max,
                                            u64 mem_max, u64 *out_target);
/* A charge no record carries - an extent's pages, a record's per-device DMA map - admitted and released as a unit. */
bool nv_rs_alloc_reg_charge_extra(u64 pages, bool user_pinned, u64 pool_pages, u64 total_max, u64 mem_max);
void nv_rs_alloc_reg_uncharge_extra(u64 pages, bool user_pinned);
/* Drops the charge a removed record handed back (nv_rs_alloc_reg_put_ptr, nv_rs_alloc_reg_mark_freed_and_put,
 * nv_rs_alloc_reg_pop_any) once the pages it paid for are pooled or freed. */
void nv_rs_alloc_reg_release_charge(u64 charge, bool user_pinned);
/* A record's own map charge first, a fresh admission for the rest: false when the rest does not fit, leaving the
 * record's reservation untouched. */
bool nv_rs_alloc_reg_charge_map(u64 token, u64 pages, bool user_pinned, u64 pool_pages, u64 total_max,
                                u64 mem_max, u64 *out_taken);
u64 nv_rs_alloc_reg_map_fresh_need(u64 token, u64 pages);
/* A map charge that never reached a map: what the record named by `token` had reserved for it goes back to that
 * reservation, or to the budget when the record is gone. A token and not the record's address: the map outlives the
 * lock that created it, so its record can be freed and its address taken by another one before the charge returns. */
void nv_rs_alloc_reg_return_map_charge(u64 token, u64 pages, bool user_pinned);
/* A charge owned by a shared-file extent, not by a record: admitted and released as a unit. */
bool nv_rs_alloc_reg_charge_shared(u64 pages, u64 pool_pages, u64 total_max, u64 mem_max);
void nv_rs_alloc_reg_uncharge_shared(u64 pages);
void *nv_rs_alloc_reg_find(u64 token);
void *nv_rs_alloc_reg_retain(u64 token);
void *nv_rs_alloc_reg_retain_any(u64 token);
bool nv_rs_alloc_reg_retain_ptr(void *alloc_ptr);
/* The cache type of a range pinned for class 0x71 (PinnedRangeCache in src/nvidia/src/rmapi/alloc_registry.rs):
 * NV_MEMORY_* 0, 1 or 2, or NV_RS_PINNED_RANGE_REFUSED. */
#define NV_RS_PINNED_RANGE_REFUSED 0xffffffffu
u64 nv_rs_pinned_area_bytes(u64 start, u64 end, u64 vm_start, u64 vm_end);
u32 nv_rs_pinned_range_cache(u64 range_bytes, u64 uncached_bytes, u64 write_combined_bytes);
/* The most allocations a range pinned for class 0x71 may lie in user mappings of, and the most it holds
 * (PinnedSources in alloc_registry.rs); past it the range is refused with NV_ERR_INSUFFICIENT_RESOURCES. */
#define NV_RS_PINNED_SOURCES_MAX 1024u
bool nv_rs_pinned_sources_add(void **owners, u64 *owner_count, void **sources, u64 *source_count, u64 capacity,
                              void *owner, void *const *held, u64 held_count);
/* Removals hand the record's charge back through `out_charge` instead of dropping it: the caller releases it
 * (nv_rs_alloc_reg_release_charge) after the pages it paid for are pooled or freed. */
bool nv_rs_alloc_reg_mark_freed_and_put(u64 token, void **out_ptr, u64 *out_charge);
bool nv_rs_alloc_reg_put_token(u64 token, void **out_ptr, u64 *out_charge);
bool nv_rs_alloc_reg_put_ptr(void *alloc_ptr, u64 *out_charge);
void nv_rs_alloc_reg_for_each(void (*cb)(void *alloc_ptr, void *ctx), void *ctx);
u64 nv_rs_alloc_reg_total_pages(void);
void *nv_rs_alloc_reg_pop_any(u64 *out_charge);
/* Forgets a record with its pages still allocated: a device may still write them (a retired RUSD buffer), so
 * neither its objects nor the node-exit drain may free them. Under nv_rs_rmapi_alloc_lock. */
void *nv_rs_alloc_reg_abandon(u64 token);
void nv_rs_alloc_reg_release_storage(void);
void *nv_rs_dma_reg_find(void *alloc_ptr, u32 gpu_id, void *dev_ptr);
bool nv_rs_dma_reg_can_admit(void *alloc_ptr, void *exclude_dm, bool needs_sync);
u32 nv_rs_dma_reg_insert(void *alloc_ptr, u32 gpu_id, void *dev_ptr, void *dm_ptr,
                         bool needs_sync);
bool nv_rs_dma_reg_mark_needs_sync(void *alloc_ptr, u32 gpu_id, void *dev_ptr);
bool nv_rs_dma_reg_clear_needs_sync(void *alloc_ptr, u32 gpu_id, void *dev_ptr);
bool nv_rs_dma_reg_has_any_needs_sync(void);
size_t nv_rs_dma_reg_slot_len(void);
bool nv_rs_dma_reg_entry_at(size_t idx, void **out_alloc_ptr, void **out_dev_ptr,
                            void **out_dm_ptr, bool *out_needs_sync);
void *nv_rs_dma_reg_remove(void *alloc_ptr, u32 gpu_id, void *dev_ptr);
void *nv_rs_dma_reg_pop_for_alloc(void *alloc_ptr);
void *nv_rs_dma_reg_pop_for_dev(void *dev_ptr);
void nv_rs_dma_reg_for_each_alloc(void *alloc_ptr, void (*cb)(void *dm_ptr, void *ctx), void *ctx);

struct nv_rs_rmapi_dma_map {
    struct device *dev;
    enum dma_data_direction dir; /* Direction used to map, sync, and unmap this record. */
    /* The token of the record this map belongs to: it is how the part of `charge` the record had reserved for this map
     * finds its way back when the map goes before using it (nv_rs_alloc_reg_return_map_charge). A token rather than
     * the record's address, because the map outlives the lock that created it: the record can be freed, and its
     * address taken by another one, before the map is destroyed. */
    u64 alloc_token;
    u32 gpu_id;
    bool contiguous;
    /* `charge` is exactly what was admitted for this map - the encoded addresses every mapping needs and, for a range
     * of more than one page, the scatterlist of the whole-allocation path - so the refund matches what was paid
     * (nv_rs_rmapi_dma_map_pages). */
    bool user_pinned;
    u64 charge;
    /* Pages of `charge` that came from the record's reservation for its first map: they return to that reservation
     * rather than to the budget when the map is destroyed. */
    u64 reserved;
    u64 count;
    /* The whole allocation mapped in one scatterlist (`sg_mapped`), as the original maps every allocation of more
     * than one page (nv_dma_map_pages -> nv_dma_map_scatterlist). Otherwise each page is mapped on its own as it is
     * first asked for, or a single contiguous range of `map_bytes` bytes (e.g. RUSD). */
    struct sg_table sgt;
    bool sg_mapped;
    u64 map_bytes;
    bool coherent;
    bool needs_sync;
    unsigned long *mapped_pfn_ranks;
    unsigned long *mapped_pfn_bits;
    u64 mapped_pfn_unique;
    u64 mapped_pfn_charge;
    /* Cached sorted unique PFNs for per-page fallback maps (`!sg_mapped && !map_bytes &&
     * !contiguous`), lazily rebuilt under `nv_rs_rmapi_alloc_lock` when `mapped_pfn_gen`
     * advances after a new `encoded[p]` entry is populated. */
    unsigned long *sorted_mapped_pfns;
    u64 sorted_mapped_count;
    u64 sorted_mapped_charge;
    u64 mapped_pages_count;
    u64 mapped_pfn_gen;
    u64 sorted_mapped_gen;
    unsigned long mapped_min_pfn;
    unsigned long mapped_max_pfn;
    /* Linked onto `nv_rs_rmapi_pending_unmap_list` under `nv_rs_rmapi_alloc_lock`
     * while an unlocked streaming `dma_unmap_*` is in flight for this record (device
     * teardown, final allocation release, or failed new-record rollback).
     * `pending_owner_alloc` stays alive with valid `pages[]` until unlinked. */
    struct list_head pending_unmap_node;
    struct nv_rs_rmapi_alloc *pending_owner_alloc;
    u64 encoded[]; /* 0 = unmapped; otherwise (u64)dma_addr + 1 */
};
struct nv_rs_ext_release_work {
    struct work_struct work;
    void (*release_fn)(void *priv);
    void *release_priv;
    struct module *release_owner;
};

static struct workqueue_struct *nv_rs_ext_release_wq;

static void nv_rs_ext_release_work_fn(struct work_struct *work)
{
    struct nv_rs_ext_release_work *rel =
        container_of(work, struct nv_rs_ext_release_work, work);
    void (*fn)(void *) = rel->release_fn;
    void *priv = rel->release_priv;
    struct module *owner = rel->release_owner;

    kfree(rel);
    if (fn)
        fn(priv);
    if (owner)
        module_put(owner);
}

struct nv_rs_rmapi_alloc {
    u64 token, count;
    u32 cache;
    bool contiguous;
    bool user_pinned;
    bool kms_pages;
    bool writable;
    /* Pre-mapped DMA addresses owned externally (e.g. imported PRIME DMA-BUF sg_table
     * exported via DRM_IOCTL_NVIDIA_GEM_EXPORT_DMABUF_MEMORY). `pages[]` has 0 entries;
     * GPU DMA lookups read `external_dma_addrs[]` directly and final teardown defers
     * `external_rel_work` onto `nv_rs_ext_release_wq` outside `nv_rs_rmapi_lock`. */
    bool external_dma;
    /* `cache` is uncached or write-combined and the kernel mapping of the pages was made uncached
     * (nv_rs_sysmem_make_uncached): user mappings carry `cache`, the kernel mapping (vmap) is uncached as the
     * original's for either type, and the pages get their write-back attribute back before they are freed or
     * pooled. For pinned user pages (`user_pinned`, nv_rs_rmapi_os_lock_user_pages): every page of the range lies in
     * a user mapping of such allocations, all of one type, which is `cache`; kernel and user mappings follow it and
     * the pages' attribute stays their allocation's. */
    bool kernel_uc;
    /* Pinned user pages: the allocations of this node whose user mappings the range was pinned through, each once
     * however many areas of the range map it and holding one use until this record is destroyed, so none restores
     * write-back, pools or frees its pages while this record still pins and maps them. Never another pinned record
     * (nv_rs_rmapi_pin_scan). */
    struct nv_rs_rmapi_alloc **sources;
    u64 source_count;
    u32 external_gpu_id;
    u64 *external_dma_addrs;
    struct nv_rs_ext_release_work *external_rel_work;
    /* Slot of the charged shared-file extent this record rides on (nv_rs_rmapi_shared_extents), or -1 when the
     * range is not shared-file backed and the record carries its own charge. */
    int extent;
    void *kernel;
    void *coherent_cpu;
    dma_addr_t coherent_dma;
    struct device *coherent_dev;
    size_t coherent_bytes;
    /* Active semaphore-surface atomic CAS pins on this allocation: while non-zero,
     * any new streaming DMA mapping that requires explicit sync / bounce buffering
     * is rejected so an accepted auto-update waiter cannot lose atomic CAS support. */
    u64 atomic_pin_count;
    /* Lazily computed physical PFN bounds and sorted unique PFNs of `pages[0..count]`
     * under `nv_rs_rmapi_alloc_lock` to prune and accelerate alias-overlap checks
     * without quadratic scans. */
    unsigned long min_pfn;
    unsigned long max_pfn;
    unsigned long *sorted_pfns;
    u64 sorted_pfn_count;
    u64 sorted_pfns_charge;
    bool pfn_bounds_valid;
    struct page *pages[];
};
/* Global counts and pending-unmap list protected by `nv_rs_rmapi_alloc_lock` so O(1)
 * fast paths skip alias scans when no allocation holds an atomic pin or has an in-flight
 * unlocked DMA unmap, while preserving exact per-DMA-map page visibility across device
 * teardown, final-release unmaps, and failed new-batch rollbacks. */
static u64 nv_rs_rmapi_total_atomic_pins;
static u32 nv_rs_rmapi_total_pending_dma_unmaps;
static bool nv_rs_rmapi_pending_unmap_had_busy;
static LIST_HEAD(nv_rs_rmapi_pending_unmap_list);
static DECLARE_WAIT_QUEUE_HEAD(nv_rs_rmapi_pending_unmap_wq);
#ifndef NV_RS_PCI_TEST_EDU
static bool nv_rs_rmapi_events_stopping;
void nv_rs_rmapi_engine_events_later(void);
static void nv_rs_rmapi_fast_nonstall_purge_owner(u64 owner);
static void nv_rs_rmapi_fast_nonstall_reset(void);
#else
static inline void nv_rs_rmapi_fast_nonstall_purge_owner(u64 owner) { (void)owner; }
static inline void nv_rs_rmapi_fast_nonstall_reset(void) {}
#endif
/* The user mappings of system memory (nv_rs_rmapi_mmap); vm_private_data is the allocation. */
static const struct vm_operations_struct nv_rs_rmapi_vm_operations;
static unsigned long nv_rs_rmapi_gpu_cache_flushes;
static atomic64_t nv_rs_rmapi_kvalloc_live = ATOMIC64_INIT(0);

/*
 * System memory page pool with client-close trimming (ported from
 * NVreg_SystemMemoryPoolRetainMB).
 *
 * Pooled pages are subtracted from MemAvailable until reclaimed, so on
 * unified-memory systems (where every GPU allocation is system memory) a
 * large pool left behind after a CUDA process exits looks like a leak.
 *   0: return all pooled pages to the OS immediately / on client close.
 *  -1: disable trimming on client close (pool grows for reuse until unload).
 *  >0: retain up to this many MiB in the pool and across client closes.
 */
static int system_memory_pool_retain_mb = 0;
module_param(system_memory_pool_retain_mb, int, 0644);
MODULE_PARM_DESC(system_memory_pool_retain_mb,
                 "MiB of freed system memory pages to retain in pool on client close (0=trim all, -1=disable trim)");
module_param_named(NVreg_SystemMemoryPoolRetainMB, system_memory_pool_retain_mb, int, 0644);

/*
 * Shrinker-backed high-order PAT page pool for already-UC- sysmem pages (O7,
 * matching stock nv-vm.c:121,324-370,1058). Keeps order-5..9 (128 KiB..2 MiB)
 * contiguous UC- chunks (shared by cache==1 UC and cache==2 WC allocations)
 * with fast WC-vmap background zero-scrubbing so repeated pushbuffer allocs
 * avoid set_pages_array_uc/wb IPI+WBINVD. All pooled pages are restored to WB
 * and freed under kernel shrinker pressure and on module exit.
 */
static unsigned int pat_page_pool_mb = 160;
module_param(pat_page_pool_mb, uint, 0644);
MODULE_PARM_DESC(pat_page_pool_mb,
                 "Max MiB of high-order UC- sysmem pages cached in shrinker-backed PAT pool (0=disabled, default 160)");

/*
 * Configurable PCIe P2P override bitmask (default 0x11 = PCIe BAR1 P2P Read+Write
 * unlocked; pass 0x211 to also opt into PCIe P2P Atomics).
 */
static unsigned int force_p2p = 0x11;
module_param(force_p2p, uint, 0444);
MODULE_PARM_DESC(force_p2p,
                 "PCIe P2P override bitmask (default 0x11 = Read+Write; 0x211 = Read+Write+Atomics)");
module_param_named(NVreg_ForceP2P, force_p2p, uint, 0444);

/*
 * GSP-RM wire protocol ABI version for Turing-Blackwell-Rubin GPUs:
 *   620 (default) = 620.70.06 MCTP+NVDM+GMCAPI framing & firmware paths
 *   580           = 580.178.04 legacy 0x30 XOR-checksum framing & firmware paths
 */
static unsigned int gsp_abi = 620;
module_param(gsp_abi, uint, 0444);
MODULE_PARM_DESC(gsp_abi,
                 "GSP-RM wire protocol ABI for Turing-Blackwell-Rubin (620=620.70.06/620.73.04 MCTP+NVDM default, 580=580.178.04); independent of driver_version");

#ifdef NV_RS_PCI_TEST_EDU
static char *driver_version = "580.178.04";
static bool strict_version_check = true;
module_param(driver_version, charp, 0444);
MODULE_PARM_DESC(driver_version,
                 "Reported NVIDIA userspace driver version string (NV_RS_PCI_TEST_EDU default \"580.178.04\"; set \"auto\" to derive from gsp_abi and adopt valid client versions when strict_version_check=0)");
module_param(strict_version_check, bool, 0444);
MODULE_PARM_DESC(strict_version_check,
                 "Enforce strict stock NV_ESC_CHECK_VERSION_STR matching against driver_version (NV_RS_PCI_TEST_EDU default 1=strict stock, 0=permissive auto-negotiation)");
#else
static char *driver_version = "auto";
static bool strict_version_check;
module_param(driver_version, charp, 0444);
MODULE_PARM_DESC(driver_version,
                 "Reported NVIDIA userspace driver version string (default \"auto\": derives 620.73.04/580.178.04 from gsp_abi, and adopts valid client versions when strict_version_check=0; or set an explicit string)");
module_param(strict_version_check, bool, 0444);
MODULE_PARM_DESC(strict_version_check,
                 "Enforce strict stock NV_ESC_CHECK_VERSION_STR matching against driver_version (0=permissive auto-negotiation default, 1=strict stock)");
#endif

extern bool nv_rs_sysmem_pool_push(void *page);
extern u32 nv_rs_sysmem_pool_pop_batch(struct page **out, u32 limit);
extern void *nv_rs_sysmem_pool_pop_for_trim(u64 retain_pages);
extern u64 nv_rs_sysmem_pool_len(void);
extern void nv_rs_sysmem_pool_release_storage(void);

/*
 * Optional stock major-195 character devices (/dev/nvidiactl = 195:255, /dev/nvidia<N> = 195:N).
 * Default off so dual-GPU side-by-side runs with stock nvidia.ko never collide on major 195.
 * Enable for standalone desktop boots and Stage 1 (stock nvidia-modeset.ko's
 * nvkms_fd_is_nvidia_chardev requires MAJOR(rdev) == 195); minor 254 stays free for modeset.
 */
static bool compat_chardev_major;
module_param(compat_chardev_major, bool, 0444);
MODULE_PARM_DESC(compat_chardev_major,
                 "Register stock major-195 /dev/nvidiactl (195:255) and /dev/nvidia<N> (195:N) nodes (default 0)");

#define NV_RS_COMPAT_MAJOR 195U
#define NV_RS_COMPAT_CTL_MINOR 255U
static struct class *nv_rs_compat_class;
static struct cdev nv_rs_compat_ctl_cdev;
static struct cdev nv_rs_compat_gpu_cdev;
static bool nv_rs_compat_ctl_registered;
static bool nv_rs_compat_gpu_registered;

#if defined(NV_RS_CLASS_DEVNODE_CONST_DEV) || (!defined(NV_RS_KBUILD_PROBED) && LINUX_VERSION_CODE >= KERNEL_VERSION(6, 2, 0))
static char *nv_rs_compat_devnode(const struct device *dev, umode_t *mode)
#else
static char *nv_rs_compat_devnode(struct device *dev, umode_t *mode)
#endif
{
    (void)dev;
    if (mode)
        *mode = 0666;
    return NULL;
}

static DEFINE_MUTEX(nv_rs_sysmem_pool_lock);

#ifdef CONFIG_PROC_FS
#ifdef LINUX_COMPILER
#define NV_RS_COMPILER_STRING LINUX_COMPILER
#else
#define NV_RS_COMPILER_STRING "gcc version " __VERSION__
#endif

static struct proc_dir_entry *nv_rs_proc_nvidia;
static struct proc_dir_entry *nv_rs_proc_gpus;
static struct proc_dir_entry *nv_rs_proc_caps;
static struct proc_dir_entry *nv_rs_proc_caps_mig;
static struct proc_dir_entry *nv_rs_proc_nvidia_caps;

/* Minimal "nvidia-caps" character device matching NVIDIA 580.178.04 nv-caps.c.
 * NVML reads /proc/driver/nvidia/capabilities/mig/{config,monitor} and looks up
 * the "nvidia-caps" major in /proc/devices; exposing the procfs capability files
 * without registering this chrdev causes NVML to abort with "GPU access blocked". */
#define NV_RS_CAPS_MINOR_COUNT             8192u
#define NV_RS_CAP_MINOR_NVLINK_FABRIC_MGMT 0u
#define NV_RS_CAP_MINOR_MIG_CONFIG         1u
#define NV_RS_CAP_MINOR_MIG_MONITOR        2u
#define NV_RS_CAP_MIG_MAX_GPUS             32u
#define NV_RS_CAP_MIG_MAX_GIS              15u
#define NV_RS_CAP_MIG_MAX_CIS              8u
#define NV_RS_CAP_MINOR_MIG_GPU_BASE       3u
#define NV_RS_CAP_MINOR_FABRIC_IMEX_MGMT   \
    (NV_RS_CAP_MINOR_MIG_GPU_BASE +        \
     NV_RS_CAP_MIG_MAX_GPUS * NV_RS_CAP_MIG_MAX_GIS * (1u + NV_RS_CAP_MIG_MAX_CIS))

static struct cdev nv_rs_caps_cdev;
static dev_t nv_rs_caps_devno;
static bool nv_rs_caps_registered;

static int nv_rs_caps_open(struct inode *inode, struct file *file)
{
    (void)inode;
    (void)file;
    return 0;
}

static int nv_rs_caps_release(struct inode *inode, struct file *file)
{
    (void)inode;
    (void)file;
    return 0;
}

static const struct file_operations nv_rs_caps_fops = {
    .owner = THIS_MODULE,
    .open = nv_rs_caps_open,
    .release = nv_rs_caps_release,
};

static int nv_rs_caps_chrdev_init(void)
{
    int rc;

    BUILD_BUG_ON(NV_RS_CAP_MINOR_FABRIC_IMEX_MGMT != 4323u);
    BUILD_BUG_ON(NV_RS_CAP_MINOR_FABRIC_IMEX_MGMT >= NV_RS_CAPS_MINOR_COUNT);
    if (nv_rs_caps_registered)
        return 0;
    rc = alloc_chrdev_region(&nv_rs_caps_devno, 0, NV_RS_CAPS_MINOR_COUNT, "nvidia-caps");
    if (rc < 0)
        return rc;
    cdev_init(&nv_rs_caps_cdev, &nv_rs_caps_fops);
    nv_rs_caps_cdev.owner = THIS_MODULE;
    rc = cdev_add(&nv_rs_caps_cdev, nv_rs_caps_devno, NV_RS_CAPS_MINOR_COUNT);
    if (rc < 0) {
        unregister_chrdev_region(nv_rs_caps_devno, NV_RS_CAPS_MINOR_COUNT);
        return rc;
    }
    nv_rs_caps_registered = true;
    return 0;
}

static void nv_rs_caps_chrdev_exit(void)
{
    if (!nv_rs_caps_registered)
        return;
    cdev_del(&nv_rs_caps_cdev);
    unregister_chrdev_region(nv_rs_caps_devno, NV_RS_CAPS_MINOR_COUNT);
    nv_rs_caps_registered = false;
}

static int nv_rs_proc_params_show(struct seq_file *m, void *v)
{
    struct nv_rs_proc_params_live live = {
        .unpriv_profiling = nv_rs_unpriv_profiling(),
        .nvlink = nv_rs_nvlink_enabled(),
        .enable_resizable_bar = nv_rs_pci_resizable_bar_enabled(),
    };

    (void)v;
    live.enable_msi = nv_rs_registry_msi_options(&live.registry_dwords, &live.registry_dwords_per_device);
    nv_rs_proc_params_render(m, &live);
    return 0;
}

/* warnings/README and patches/README (stock nv_procfs_read_text_file). */
static int nv_rs_proc_text_show(struct seq_file *m, void *v)
{
    (void)v;
    seq_puts(m, m->private);
    return 0;
}

static int nv_rs_proc_registry_show(struct seq_file *m, void *v)
{
    (void)v;
    seq_puts(m, "Binary: \"\"\n");
    return 0;
}

static int nv_rs_proc_version_show(struct seq_file *m, void *v)
{
    char ver[64];
    size_t len = 0;

    (void)v;
    memset(ver, 0, sizeof(ver));
    if (nv_rs_rmapi_state) {
        nv_rs_rmapi_lock_acquire();
        len = nv_rs_rmapi_get_driver_version(ver, sizeof(ver));
        mutex_unlock(&nv_rs_rmapi_lock);
    }
    if (len == 0 || ver[0] == '\0')
        strscpy(ver, nv_rs_profile_version[0] ? nv_rs_profile_version : (gsp_abi == 580) ? "580.178.04" : "620.73.04",
                sizeof(ver));
    seq_printf(m, "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  %s  Release Build  (nvdriver clean-room Rust)\n", ver);
    seq_printf(m, "GCC version:  %s\n", NV_RS_COMPILER_STRING);
    return 0;
}

/* Stock 580.178.04 also reports the mode nvidia-modprobe must give the node: mig/monitor is
 * 292 (0444), every other capability 256 (0400). Without the line the helper falls back to its
 * 438 (0666) default. DeviceFileModify stays 0: nvdriver never creates or chmods a device file,
 * udev and tools/bind_dev_nodes.sh own the nodes (matching /proc/driver/nvidia/params). */
#define NV_RS_CAP_MODE_DEFAULT 256u
#define NV_RS_CAP_MODE_MONITOR 292u

static int nv_rs_proc_cap_show(struct seq_file *m, void *v)
{
    unsigned int minor = (unsigned int)(uintptr_t)m->private;
    unsigned int mode = minor == NV_RS_CAP_MINOR_MIG_MONITOR ? NV_RS_CAP_MODE_MONITOR
                                                             : NV_RS_CAP_MODE_DEFAULT;
    (void)v;
    seq_printf(m, "DeviceFileMinor: %u\nDeviceFileMode: %u\nDeviceFileModify: 0\n", minor, mode);
    return 0;
}

static int nv_rs_proc_caps_mig_minors_show(struct seq_file *m, void *v)
{
    unsigned int gpu, gi, ci;
    unsigned int minor = NV_RS_CAP_MINOR_MIG_GPU_BASE;

    (void)v;
    seq_printf(m, "config %u\nmonitor %u\n",
               NV_RS_CAP_MINOR_MIG_CONFIG, NV_RS_CAP_MINOR_MIG_MONITOR);
    for (gpu = 0; gpu < NV_RS_CAP_MIG_MAX_GPUS; gpu++) {
        for (gi = 0; gi < NV_RS_CAP_MIG_MAX_GIS; gi++) {
            seq_printf(m, "gpu%u/gi%u/access %u\n", gpu, gi, minor++);
            for (ci = 0; ci < NV_RS_CAP_MIG_MAX_CIS; ci++)
                seq_printf(m, "gpu%u/gi%u/ci%u/access %u\n", gpu, gi, ci, minor++);
        }
    }
    return 0;
}

static int nv_rs_proc_caps_nvlink_minors_show(struct seq_file *m, void *v)
{
    (void)v;
    seq_printf(m, "fabric-mgmt %u\n", NV_RS_CAP_MINOR_NVLINK_FABRIC_MGMT);
    return 0;
}

static int nv_rs_proc_caps_sys_minors_show(struct seq_file *m, void *v)
{
    (void)v;
    seq_printf(m, "fabric-imex-mgmt %u\n", NV_RS_CAP_MINOR_FABRIC_IMEX_MGMT);
    return 0;
}

static const char *nv_rs_tensor_fp32_rate_str(int rate)
{
    switch (rate) {
    case 1:
        return "half";
    case 2:
        return "full";
    default:
        return "unknown";
    }
}

static int nv_rs_proc_gpu_info_show(struct seq_file *m, void *v)
{
    struct nv_rs_rmapi_gpu_node *node = m->private;
    unsigned long flags;
    u16 vid = 0, did = 0, svid = 0, sdid = 0;
    u32 irq = 0, gpu_id = 0, boot0 = 0;
    u64 dma_mask = 0;
    int minor = -1;
    int rate = node ? atomic_read(&node->tensor_fp32_rate) : 0;
    bool is_pcie = true;
    bool is_platform = false;
    bool have_pdev = false;
    bool have_uuid = false;
    u8 uuid[16] = { 0 };

    (void)v;
    if (node) {
        spin_lock_irqsave(&nv_rs_rmapi_gpu_dev_lock, flags);
        if (node->live && node->pdev) {
            vid = node->pdev->vendor;
            did = node->pdev->device;
            svid = node->pdev->subsystem_vendor;
            sdid = node->pdev->subsystem_device;
            irq = node->pdev->irq;
            dma_mask = node->pdev->dma_mask;
            is_pcie = pci_is_pcie(node->pdev);
            have_pdev = true;
        } else if (node->live && node->is_platform) {
            u8 dma_bits = (node->dma_bits > 0 && node->dma_bits <= 64) ? node->dma_bits : 47;

            did = node->device_id;
            irq = node->irq;
            dma_mask = (dma_bits == 64) ? ~0ULL : ((1ULL << dma_bits) - 1ULL);
            is_pcie = false;
            is_platform = true;
        }
        gpu_id = node->gpu_id;
        boot0 = node->boot0;
        minor = node->minor_index;
        spin_unlock_irqrestore(&nv_rs_rmapi_gpu_dev_lock, flags);
    }

    if (have_pdev && nv_rs_rmapi_state) {
        nv_rs_rmapi_lock_acquire();
        if (nv_rs_rmapi_state &&
            nv_rs_rmapi_gpu_uuid(nv_rs_rmapi_state, gpu_id, uuid) == 1)
            have_uuid = true;
        mutex_unlock(&nv_rs_rmapi_lock);
    }

    seq_printf(m, "Model: \t\t NVIDIA GPU (0x%04x)\n", did);
    seq_printf(m, "IRQ:   \t\t %u\n", irq);
    if (have_pdev) {
        if (!have_uuid) {
            u32 pci_dev_id = ((u32)did << 16) | (u32)vid;
            u32 pci_sub_id = ((u32)sdid << 16) | (u32)svid;
            u32 w0 = pci_dev_id ^ 0x56313030u;
            u32 w1 = pci_sub_id ^ boot0;
            u32 w2 = gpu_id ^ 0x4e565253u;
            u32 w3 = ((boot0 << 13) | (boot0 >> 19)) ^ ((gpu_id >> 5) | (gpu_id << 27));
            uuid[0] = (u8)w0;
            uuid[1] = (u8)(w0 >> 8);
            uuid[2] = (u8)(w0 >> 16);
            uuid[3] = (u8)(w0 >> 24);
            uuid[4] = (u8)w1;
            uuid[5] = (u8)(w1 >> 8);
            uuid[6] = (u8)(w1 >> 16);
            uuid[7] = (u8)(w1 >> 24);
            uuid[8] = (u8)w2;
            uuid[9] = (u8)(w2 >> 8);
            uuid[10] = (u8)(w2 >> 16);
            uuid[11] = (u8)(w2 >> 24);
            uuid[12] = (u8)w3;
            uuid[13] = (u8)(w3 >> 8);
            uuid[14] = (u8)(w3 >> 16);
            uuid[15] = (u8)(w3 >> 24);
        }
        seq_printf(m, "GPU UUID: \t GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x\n",
                   uuid[0], uuid[1], uuid[2], uuid[3],
                   uuid[4], uuid[5], uuid[6], uuid[7],
                   uuid[8], uuid[9], uuid[10], uuid[11],
                   uuid[12], uuid[13], uuid[14], uuid[15]);
    } else {
        seq_puts(m, "GPU UUID: \t GPU-????????-????-????-????-????????????\n");
    }
    seq_puts(m, "Video BIOS: \t ??.??.??.??.??\n");
    seq_printf(m, "Bus Type: \t %s\n", is_platform ? "Platform" : (is_pcie ? "PCIe" : "PCI"));
    seq_printf(m, "DMA Size: \t %u bits\n", (unsigned int)hweight64(dma_mask));
    seq_printf(m, "DMA Mask: \t 0x%llx\n", (unsigned long long)dma_mask);
    seq_printf(m, "Bus Location: \t %s\n", node ? node->bdf : "unknown");
    seq_printf(m, "Device Minor: \t %d\n", minor);
    seq_puts(m, "GPU Excluded:\t No\n");
    seq_printf(m, "Live PCI IRQ: \t %s\n", nv_rs_live_pci_irq() ? "Enabled" : "Disabled");
    seq_printf(m, "Tensor FP32-Acc Rate: \t %s\n", nv_rs_tensor_fp32_rate_str(rate));
    return 0;
}

static const char *nv_rs_idle_pstate_mode_str(int mode)
{
    if (!nv_rs_idle_pstate())
        return "disabled";
    return mode == 1 ? "low-power" : "active";
}

/* nv_platform_supports_s0ix (580.178.04 nv.c): the FADT's LOW_POWER_S0 (S0 idle) flag. */
static bool nv_rs_platform_supports_s0ix(void)
{
#if defined(CONFIG_ACPI)
    return (acpi_gbl_FADT.flags & ACPI_FADT_LOW_POWER_S0) != 0;
#else
    return false;
#endif
}

static const char *nv_rs_supported_str(bool supported)
{
    return supported ? "Supported" : "Not Supported";
}

/* nv_procfs_read_power (580.178.04 nv-procfs.c) with rm_get_power_info's values, then nvdriver's own lines.
 * GC6 / GC-OFF: RmGetGpuGcxSupport, from the GSP-RM static config; "Not Supported" without one (stock's
 * PDB_PROP_GPU_UNIX_DYNAMIC_POWER_SUPPORTED is clear before Turing). S0ix status: s0ix_pm_enabled, never set
 * here (no EnableS0ixPowerManagement). Dynamic Boost: os_get_dynamic_boost_support answers "Not Supported"
 * when NV0000_CTRL_CMD_SYSTEM_NVPCF_GET_POWER_MODE_INFO is NOT_SUPPORTED, and this driver does not serve it. */
static int nv_rs_proc_gpu_power_show(struct seq_file *m, void *v)
{
    struct nv_rs_rmapi_gpu_node *node = m->private;
    int gcx = node ? atomic_read(&node->gcx_support) : 0;
    int mode = node ? atomic_read(&node->idle_pstate_mode) : 0;
    s64 transitions = node ? atomic64_read(&node->idle_pstate_transitions) : 0;
    s64 idle_secs = node ? atomic64_read(&node->idle_pstate_total_secs) : 0;
    s64 cap_mw = node ? atomic64_read(&node->power_cap_mw) : 0;

    (void)v;
    seq_puts(m, "Runtime D3 status:          Not supported\n");
    seq_puts(m, "Video Memory:               Active\n");
    seq_puts(m, "\nGPU Hardware Support:\n");
    seq_printf(m, " Video Memory Self Refresh: %s\n", nv_rs_supported_str(gcx & NV_RS_RMAPI_GCX_GC6));
    seq_printf(m, " Video Memory Off:          %s\n\n", nv_rs_supported_str(gcx & NV_RS_RMAPI_GCX_GCOFF));
    seq_puts(m, "S0ix Power Management:\n");
    seq_printf(m, " Platform Support:          %s\n", nv_rs_supported_str(nv_rs_platform_supports_s0ix()));
    seq_puts(m, " Status:                    Disabled\n\n");
    seq_puts(m, "Notebook Dynamic Boost:     Not Supported\n\n");
    seq_printf(m, "Idle P-State Governor:      %s\n", nv_rs_idle_pstate_mode_str(mode));
    seq_printf(m, "Idle P-State Transitions:   %lld\n", (long long)transitions);
    seq_printf(m, "Idle P-State Total Seconds: %lld\n", (long long)idle_secs);
    if (cap_mw > 0)
        seq_printf(m, "Power Limit Override:       %llu.%03llu W (%lld mW)\n",
                   (unsigned long long)cap_mw / 1000ULL,
                   (unsigned long long)cap_mw % 1000ULL, (long long)cap_mw);
    else
        seq_puts(m, "Power Limit Override:       Default\n");
    return 0;
}

static int nv_rs_proc_gpu_registry_show(struct seq_file *m, void *v)
{
    (void)v;
    seq_printf(m, "RuntimeEngines=%u\nLivePciIrq=%u\nDynBar1P2P=%u\nUnlockAdaTensor=%u\nUnlockNvencSessions=%u\nDisableCudaP2=%u\nGpcClkOffsetMhz=%d\nMemClkOffsetMhz=%d\nDisableEcc=%u\nUnprivProfiling=%u\nIdlePstate=%u\nIdlePstateDelayS=%u\nIdlePstateGpcKhz=%u\n",
               nv_rs_runtime_engines() ? 1u : 0u,
               nv_rs_live_pci_irq() ? 1u : 0u,
               nv_rs_dyn_bar1_p2p() ? 1u : 0u,
               nv_rs_unlock_ada_tensor() ? 1u : 0u,
               nv_rs_unlock_nvenc_sessions() ? 1u : 0u,
               nv_rs_disable_cuda_p2() ? 1u : 0u,
               nv_rs_gpc_clk_offset_mhz(),
               nv_rs_mem_clk_offset_mhz(),
               nv_rs_disable_ecc() ? 1u : 0u,
               nv_rs_unpriv_profiling() ? 1u : 0u,
               nv_rs_idle_pstate() ? 1u : 0u,
               nv_rs_idle_pstate_delay_s(),
               nv_rs_idle_pstate_gpc_khz());
    return 0;
}

static const char *nv_rs_gpu_prio_class_name(u8 cls)
{
    switch (cls) {
    case 0: return "rt";
    case 1: return "desktop";
    case 2: return "normal";
    case 3: return "bg";
    case 4: return "idle";
    default: return "unknown";
    }
}

static const char *nv_rs_gpu_prio_interleave_name(u8 lvl, u8 fallback)
{
    if (fallback) {
        switch (lvl) {
        case 0: return "LOW/unif";
        case 1: return "MED/unif";
        case 2: return "HIGH/unif";
        default: return "?/unif";
        }
    }
    switch (lvl) {
    case 0: return "LOW";
    case 1: return "MED";
    case 2: return "HIGH";
    default: return "?";
    }
}

static const char *nv_rs_gpu_prio_preempt_name(u8 gfx, u8 compute)
{
    if (gfx == 0 && compute == 0)
        return "WFI";
    if (gfx != 0 && compute == 2)
        return "GFXP/CILP";
    if (gfx != 0 && compute == 1)
        return "GFXP/CTA";
    if (gfx != 0)
        return "GFXP/WFI";
    if (compute == 2)
        return "WFI/CILP";
    return "WFI/CTA";
}

static void nv_rs_escape_comm(const u8 *src, size_t src_len, char *dst, size_t dst_cap)
{
    static const char hex[] = "0123456789abcdef";
    size_t i = 0, pos = 0;

    if (!dst || !dst_cap)
        return;
    while (i < src_len && src[i] != '\0') {
        u8 c = src[i++];
        if (c == '\\') {
            if (pos + 2 >= dst_cap)
                break;
            dst[pos++] = '\\';
            dst[pos++] = '\\';
        } else if (c <= 0x20 || c >= 0x7f) {
            if (pos + 4 >= dst_cap)
                break;
            dst[pos++] = '\\';
            dst[pos++] = 'x';
            dst[pos++] = hex[(c >> 4) & 0xf];
            dst[pos++] = hex[c & 0xf];
        } else {
            if (pos + 1 >= dst_cap)
                break;
            dst[pos++] = (char)c;
        }
    }
    dst[pos] = '\0';
}

static int nv_rs_proc_gpu_prio_show(struct seq_file *m, void *v)
{
    u32 auto_on = 1, desktop_on = 1, preempt_on = 1, pids = 0, tsgs = 0;
    char custom_comms[280];
    struct nv_rs_gpu_nice_row row;
    u32 idx = 0;
    bool in_init_ns;
    (void)v;

    if (!nv_rs_rmapi_state) {
        seq_puts(m, "# unavailable\n");
        return 0;
    }

    BUILD_BUG_ON(sizeof(struct nv_rs_gpu_nice_row) != 64);
    memset(custom_comms, 0, sizeof(custom_comms));
    in_init_ns = (task_active_pid_ns(current) == &init_pid_ns);

    nv_rs_rmapi_lock_acquire();
    nv_rs_gpu_nice_refresh_fallbacks(nv_rs_rmapi_state);
    nv_rs_gpu_nice_get_policy(nv_rs_rmapi_state, &auto_on, &desktop_on, &preempt_on, &pids, &tsgs);
    (void)nv_rs_gpu_nice_copy_custom_comms(nv_rs_rmapi_state, (u8 *)custom_comms, sizeof(custom_comms));
    seq_printf(m, "# policy: auto=%u desktop_boost=%u preempt=%u tracked_pids=%u active_tsgs=%u\n",
               auto_on, desktop_on, preempt_on, pids, tsgs);
    seq_printf(m, "# desktop_comms: builtin=kwin_wayland,kwin_x11,gnome-shell,mutter,Hyprland,sway,Xorg,Xwayland,gamescope,weston,niri,river,labwc,wayfire,picom,compiz,cage,cosmic-comp%s%s\n",
               custom_comms[0] ? " custom=" : "",
               custom_comms[0] ? custom_comms : "");
    seq_puts(m, "PID     UID     COMM             LINUX_NICE GPU_NICE OVERRIDE CLASS    INTERLEAVE TIMESLICE_US TSGS_GR TSGS_CE TSGS_OTH PREEMPT    DESKTOP\n");
    while (nv_rs_gpu_nice_get_row(nv_rs_rmapi_state, idx, &row) == 1) {
        char comm_esc[64];
        char pid_col[16];
        u32 disp_pid = row.pid;
        bool has_live = false;

        if (!in_init_ns || row.start_time != 0 || row.ambiguous_pid) {
            struct pid *p;
            struct task_struct *leader = NULL;
            pid_t vnr = 0;
            bool reused = false;
            rcu_read_lock();
            p = find_pid_ns((pid_t)row.pid, &init_pid_ns);
            if (p) {
                leader = pid_task(p, PIDTYPE_TGID);
                if (leader) {
                    if (row.start_time != 0 && leader->start_boottime != row.start_time) {
                        reused = true;
                    } else {
                        has_live = nv_rs_live_tg_thread(leader) != NULL;
                        if (!in_init_ns)
                            vnr = pid_vnr(p);
                    }
                } else {
                    struct task_struct *tid_task = pid_task(p, PIDTYPE_PID);
                    if (tid_task && !READ_ONCE(tid_task->exit_state))
                        reused = true;
                }
            }
            rcu_read_unlock();
            if (reused || (!in_init_ns && vnr <= 0)) {
                idx++;
                continue;
            }
            if (!in_init_ns)
                disp_pid = (u32)vnr;
        }
        if (row.ambiguous_pid && !has_live)
            snprintf(pid_col, sizeof(pid_col), "retired");
        else
            snprintf(pid_col, sizeof(pid_col), "%u", disp_pid);
        nv_rs_escape_comm((const u8 *)row.comm, sizeof(row.comm), comm_esc, sizeof(comm_esc));
        seq_printf(m, "%-7s %-7u %-16s %-10d %-8d %-8s %-8s %-10s %-12llu %-7u %-7u %-7u %-10s %s\n",
                   pid_col,
                   row.uid,
                   comm_esc[0] ? comm_esc : "?",
                   row.linux_nice,
                   row.gpu_nice,
                   row.has_override ? "override" : "auto",
                   nv_rs_gpu_prio_class_name(row.class_id),
                   nv_rs_gpu_prio_interleave_name(row.interleave, row.interleave_fallback),
                   (unsigned long long)row.timeslice_us,
                   row.gr_tsgs,
                   row.ce_tsgs,
                   row.other_tsgs,
                   nv_rs_gpu_prio_preempt_name(row.gfx_preempt, row.compute_preempt),
                   row.is_desktop ? "yes" : "no");
        idx++;
    }
    mutex_unlock(&nv_rs_rmapi_lock);
    return 0;
}

static int nv_rs_proc_gpu_prio_open(struct inode *inode, struct file *file)
{
    (void)inode;
    return single_open(file, nv_rs_proc_gpu_prio_show, NULL);
}

static ssize_t nv_rs_proc_gpu_prio_write(struct file *file, const char __user *ubuf,
                                         size_t count, loff_t *ppos)
{
    char buf[256];
    char *p, *cmd, *arg1, *arg2;
    size_t len;
    int rc = 0;
    bool has_active = false;
    (void)ppos;

    if (!nv_rs_rmapi_state)
        return -ENODEV;
    if (count == 0)
        return 0;
    if (count >= sizeof(buf))
        return -EINVAL;
    if (copy_from_user(buf, ubuf, count))
        return -EFAULT;
    if (memchr(buf, '\0', count) != NULL)
        return -EINVAL;
    buf[count] = '\0';
    len = count;
    while (len > 0 && isspace((unsigned char)buf[len - 1]))
        buf[--len] = '\0';
    p = skip_spaces(buf);
    if (*p == '\0' || *p == '#')
        return (ssize_t)count;

    cmd = strsep(&p, " \t");
    if (!cmd)
        return -EINVAL;

    if (strcmp(cmd, "pid") == 0) {
        u32 vpid = 0;
        u32 init_pid = 0;
        u64 live_start_time = 0;
        bool clear_ov = false;
        int admin_desktop = -1;
        s32 val = 0;
        s32 live_nice = 0;
        u32 live_uid = 0;
        u32 live_euid = 0;
        bool live_cap = false;
        u8 live_comm[16] = { 0 };
        int live_rc = -ESRCH;
        bool in_init_ns;
        struct pid *p_vpid;
        struct task_struct *task;
        u32 tracked_uid = 0;
        s32 cur_eff = 0, cur_lnice = 0;
        u8 has_ov = 0;
        int tracked;
        u32 target_uid, caller_uid;
        bool has_cap;

        arg1 = p ? strsep(&p, " \t") : NULL;
        arg2 = p ? strsep(&p, " \t") : NULL;
        if (!arg1 || !arg2 || *arg1 == '\0' || *arg2 == '\0' ||
            (p && *skip_spaces(p) != '\0'))
            return -EINVAL;
        if (kstrtou32(arg1, 10, &vpid) || vpid == 0)
            return -EINVAL;
        if (strcmp(arg2, "auto") == 0) {
            clear_ov = true;
            admin_desktop = 0;
        } else if (strcmp(arg2, "desktop") == 0) {
            clear_ov = true;
            admin_desktop = 1;
        } else {
            if (kstrtos32(arg2, 10, &val) || val < -20 || val > 19)
                return -EINVAL;
        }

        rcu_read_lock();
        in_init_ns = (task_active_pid_ns(current) == &init_pid_ns);
        p_vpid = find_vpid((pid_t)vpid);
        task = p_vpid ? pid_task(p_vpid, PIDTYPE_TGID) : NULL;
        if (task) {
            if (nv_rs_sample_tg_meta_rcu(task, &live_start_time, &live_nice, &live_uid,
                                         &live_euid, live_comm, sizeof(live_comm), &live_cap)) {
                init_pid = (u32)task_tgid_nr(task);
                live_rc = 0;
            }
        } else if (p_vpid) {
            task = pid_task(p_vpid, PIDTYPE_PID);
            if (task && !READ_ONCE(task->exit_state)) {
                struct task_struct *leader = READ_ONCE(task->group_leader);
                const struct cred *cred = __task_cred(task);
                size_t n;
                if (!leader || !pid_alive(leader))
                    leader = task;
                init_pid = (u32)task_tgid_nr(leader);
                live_start_time = leader->start_boottime;
                live_nice = task_nice(task);
                live_uid = cred ? from_kuid_munged(&init_user_ns, cred->uid) : (u32)-1;
                live_euid = cred ? from_kuid_munged(&init_user_ns, cred->euid) : (u32)-1;
                live_cap = cred && cred->user_ns == &init_user_ns &&
                    (cap_raised(cred->cap_effective, CAP_SYS_NICE) ||
                     cap_raised(cred->cap_effective, CAP_SYS_ADMIN));
                n = min_t(size_t, sizeof(live_comm) - 1, TASK_COMM_LEN - 1);
                task_lock(task);
                memcpy(live_comm, task->comm, n);
                task_unlock(task);
                live_comm[n] = '\0';
                live_rc = 0;
            }
        }
        rcu_read_unlock();

        if (live_rc != 0) {
            if (!in_init_ns)
                return -ESRCH;
            init_pid = vpid;
        }

        /* Privilege is the opener's (file->f_cred), not the writer's: the file is
         * 0666, and a setuid writer on an inherited fd must not lend its rights. */
        caller_uid = from_kuid_munged(&init_user_ns, file->f_cred->euid);
        has_cap = file_ns_capable(file, &init_user_ns, CAP_SYS_NICE) ||
                  file_ns_capable(file, &init_user_ns, CAP_SYS_ADMIN);
        if (admin_desktop == 1 && !has_cap)
            return -EPERM;

        if (nv_rs_rmapi_lock_acquire_interruptible())
            return -ERESTARTSYS;
        {
            u64 re_start_time = 0;
            s32 re_nice = 0;
            u32 re_uid = 0;
            u32 re_euid = 0;
            bool re_cap = false;
            u8 re_comm[16] = { 0 };
            int re_rc = nv_rs_pid_info(init_pid, &re_start_time, &re_nice, &re_uid, &re_euid,
                                       re_comm, sizeof(re_comm), &re_cap);
            if (live_rc == 0) {
                if (re_rc != 0 || re_start_time != live_start_time) {
                    mutex_unlock(&nv_rs_rmapi_lock);
                    return -ESRCH;
                }
                if (re_uid != live_uid || re_euid != live_euid) {
                    mutex_unlock(&nv_rs_rmapi_lock);
                    return -EPERM;
                }
                live_nice = re_nice;
                live_cap = re_cap;
                memcpy(live_comm, re_comm, sizeof(live_comm));
            } else if (re_rc == 0) {
                /* PID was recycled while waiting for the lock; reject stale override. */
                mutex_unlock(&nv_rs_rmapi_lock);
                return -ESRCH;
            }
        }
        nv_rs_gpu_nice_apply_params_locked(false);
        tracked = nv_rs_gpu_nice_query_pid(nv_rs_rmapi_state, init_pid, live_start_time,
                                           &tracked_uid, &cur_eff, &cur_lnice, &has_ov);
        if (live_rc != 0 && !tracked) {
            mutex_unlock(&nv_rs_rmapi_lock);
            return -ESRCH;
        }
        target_uid = (live_rc == 0) ? live_uid : tracked_uid;
        {
            const u8 *comm_ptr = (live_rc == 0) ? live_comm : NULL;
            size_t comm_n = (live_rc == 0) ? strnlen((const char *)live_comm, sizeof(live_comm)) : 0;
            int cap_arg = (live_rc == 0) ? (live_cap ? 1 : 0) : -1;
            if (!has_cap) {
                s32 cur_eff_pol = nv_rs_gpu_nice_preview_nice(nv_rs_rmapi_state, init_pid,
                                                              live_start_time,
                                                              (live_rc == 0) ? live_nice : cur_lnice,
                                                              comm_ptr, comm_n, live_cap, false);
                if (caller_uid != target_uid && (live_rc != 0 || caller_uid != live_euid)) {
                    mutex_unlock(&nv_rs_rmapi_lock);
                    return -EPERM;
                }
                if (!clear_ov) {
                    if (val < cur_eff_pol) {
                        mutex_unlock(&nv_rs_rmapi_lock);
                        return -EACCES;
                    }
                } else if (tracked) {
                    s32 after_eff = nv_rs_gpu_nice_preview_nice(nv_rs_rmapi_state, init_pid,
                                                                live_start_time,
                                                                (live_rc == 0) ? live_nice : cur_lnice,
                                                                comm_ptr, comm_n, live_cap, true);
                    if (after_eff < cur_eff_pol) {
                        mutex_unlock(&nv_rs_rmapi_lock);
                        return -EACCES;
                    }
                }
            }
            rc = nv_rs_gpu_nice_set_pid(nv_rs_rmapi_state, init_pid, live_start_time, target_uid,
                                        comm_ptr, comm_n, cap_arg,
                                        (live_rc == 0) ? live_nice : cur_lnice,
                                        val, clear_ov, admin_desktop);
            if (rc == -ENOMEM) {
                nv_rs_gpu_nice_reap_dead_locked();
                rc = nv_rs_gpu_nice_set_pid(nv_rs_rmapi_state, init_pid, live_start_time, target_uid,
                                            comm_ptr, comm_n, cap_arg,
                                            (live_rc == 0) ? live_nice : cur_lnice,
                                            val, clear_ov, admin_desktop);
            }
        }
        has_active = nv_rs_gpu_nice_has_tracked(nv_rs_rmapi_state);
        mutex_unlock(&nv_rs_rmapi_lock);
        nv_rs_gpu_nice_schedule_if_active(has_active);
        return rc ? rc : (ssize_t)count;
    }

    if (!file_ns_capable(file, &init_user_ns, CAP_SYS_NICE) &&
        !file_ns_capable(file, &init_user_ns, CAP_SYS_ADMIN))
        return -EPERM;

    if (strcmp(cmd, "auto") == 0 || strcmp(cmd, "desktop_boost") == 0 ||
        strcmp(cmd, "preempt") == 0) {
        u32 v = 0;
        arg1 = p ? strsep(&p, " \t") : NULL;
        if (!arg1 || *arg1 == '\0' || (p && *skip_spaces(p) != '\0') ||
            kstrtou32(arg1, 10, &v) || v > 1)
            return -EINVAL;
        if (nv_rs_rmapi_lock_acquire_interruptible())
            return -ERESTARTSYS;
        if (strcmp(cmd, "auto") == 0) {
            WRITE_ONCE(gpu_nice_auto, (int)v);
            rc = nv_rs_gpu_nice_set_policy(nv_rs_rmapi_state, (int)v, -1, -1, true);
        } else if (strcmp(cmd, "desktop_boost") == 0) {
            WRITE_ONCE(gpu_desktop_boost, (int)v);
            rc = nv_rs_gpu_nice_set_policy(nv_rs_rmapi_state, -1, (int)v, -1, true);
        } else {
            rc = nv_rs_gpu_nice_set_policy(nv_rs_rmapi_state, -1, -1, (int)v, true);
        }
        has_active = nv_rs_gpu_nice_has_tracked(nv_rs_rmapi_state);
        mutex_unlock(&nv_rs_rmapi_lock);
        nv_rs_gpu_nice_schedule_if_active(has_active);
        return rc ? rc : (ssize_t)count;
    }

    if (strcmp(cmd, "desktop_comm") == 0) {
        bool add;
        arg1 = p ? strsep(&p, " \t") : NULL;
        arg2 = p ? strsep(&p, " \t") : NULL;
        if (!arg1 || !arg2 || *arg2 == '\0' || (p && *skip_spaces(p) != '\0'))
            return -EINVAL;
        if (strcmp(arg1, "add") == 0)
            add = true;
        else if (strcmp(arg1, "del") == 0)
            add = false;
        else
            return -EINVAL;
        if (nv_rs_rmapi_lock_acquire_interruptible())
            return -ERESTARTSYS;
        rc = nv_rs_gpu_nice_desktop_comm(nv_rs_rmapi_state, add,
                                         (const u8 *)arg2, strlen(arg2));
        has_active = nv_rs_gpu_nice_has_tracked(nv_rs_rmapi_state);
        mutex_unlock(&nv_rs_rmapi_lock);
        nv_rs_gpu_nice_schedule_if_active(has_active);
        return rc ? rc : (ssize_t)count;
    }

    if (strcmp(cmd, "sync") == 0) {
        if (p && *skip_spaces(p) != '\0')
            return -EINVAL;
        if (nv_rs_rmapi_lock_acquire_interruptible())
            return -ERESTARTSYS;
        nv_rs_gpu_nice_sync_all_locked(false);
        has_active = nv_rs_gpu_nice_has_tracked(nv_rs_rmapi_state);
        mutex_unlock(&nv_rs_rmapi_lock);
        nv_rs_gpu_nice_schedule_if_active(has_active);
        return (ssize_t)count;
    }

    return -EINVAL;
}

static const struct proc_ops nv_rs_proc_gpu_prio_ops = {
    .proc_open    = nv_rs_proc_gpu_prio_open,
    .proc_read    = seq_read,
    .proc_write   = nv_rs_proc_gpu_prio_write,
    .proc_lseek   = seq_lseek,
    .proc_release = single_release,
};

static void nv_rs_proc_init(void)
{
    struct path existing;
    struct proc_dir_entry *dir;

    if (!nv_rs_runtime_engines())
        return;
    if (kern_path("/proc/driver/nvidia", LOOKUP_FOLLOW, &existing) == 0) {
        path_put(&existing);
        pr_info("nvidia_rs: /proc/driver/nvidia already exists; skipping procfs tree\n");
        return;
    }
    nv_rs_proc_nvidia = proc_mkdir("driver/nvidia", NULL);
    if (!nv_rs_proc_nvidia)
        return;
    proc_create_single("params", 0444, nv_rs_proc_nvidia, nv_rs_proc_params_show);
    proc_create_single("registry", 0444, nv_rs_proc_nvidia, nv_rs_proc_registry_show);
    dir = proc_mkdir("warnings", nv_rs_proc_nvidia);
    if (dir)
        proc_create_single_data("README", 0444, dir, nv_rs_proc_text_show,
                                (void *)nv_rs_proc_warnings_readme);
    dir = proc_mkdir("patches", nv_rs_proc_nvidia);
    if (dir)
        proc_create_single_data("README", 0444, dir, nv_rs_proc_text_show,
                                (void *)nv_rs_proc_patches_readme);
    proc_create_single("version", 0444, nv_rs_proc_nvidia, nv_rs_proc_version_show);
    proc_create("gpu-prio", 0666, nv_rs_proc_nvidia, &nv_rs_proc_gpu_prio_ops);
    nv_rs_proc_gpus = proc_mkdir("gpus", nv_rs_proc_nvidia);
    if (kern_path("/proc/driver/nvidia-caps", LOOKUP_FOLLOW, &existing) == 0) {
        path_put(&existing);
        pr_info("nvidia_rs: /proc/driver/nvidia-caps already exists; skipping nvidia-caps chrdev\n");
    } else if (nv_rs_caps_chrdev_init() == 0) {
        nv_rs_proc_caps = proc_mkdir("capabilities", nv_rs_proc_nvidia);
        if (nv_rs_proc_caps) {
            proc_create_single_data("fabric-imex-mgmt", 0444, nv_rs_proc_caps,
                                    nv_rs_proc_cap_show,
                                    (void *)(uintptr_t)NV_RS_CAP_MINOR_FABRIC_IMEX_MGMT);
            nv_rs_proc_caps_mig = proc_mkdir("mig", nv_rs_proc_caps);
            if (nv_rs_proc_caps_mig) {
                proc_create_single_data("config", 0444, nv_rs_proc_caps_mig,
                                        nv_rs_proc_cap_show,
                                        (void *)(uintptr_t)NV_RS_CAP_MINOR_MIG_CONFIG);
                proc_create_single_data("monitor", 0444, nv_rs_proc_caps_mig,
                                        nv_rs_proc_cap_show,
                                        (void *)(uintptr_t)NV_RS_CAP_MINOR_MIG_MONITOR);
            }
        }
        nv_rs_proc_nvidia_caps = proc_mkdir("driver/nvidia-caps", NULL);
        if (nv_rs_proc_nvidia_caps) {
            proc_create_single("mig-minors", 0444, nv_rs_proc_nvidia_caps,
                               nv_rs_proc_caps_mig_minors_show);
            proc_create_single("nvlink-minors", 0444, nv_rs_proc_nvidia_caps,
                               nv_rs_proc_caps_nvlink_minors_show);
            proc_create_single("sys-minors", 0444, nv_rs_proc_nvidia_caps,
                               nv_rs_proc_caps_sys_minors_show);
        }
    } else {
        pr_warn("nvidia_rs: failed to register nvidia-caps chrdev; skipping capabilities procfs\n");
    }
}

static void nv_rs_proc_exit(void)
{
    if (nv_rs_proc_nvidia_caps) {
        proc_remove(nv_rs_proc_nvidia_caps);
        nv_rs_proc_nvidia_caps = NULL;
    }
    if (nv_rs_proc_nvidia) {
        proc_remove(nv_rs_proc_nvidia);
        nv_rs_proc_nvidia = NULL;
        nv_rs_proc_gpus = NULL;
        nv_rs_proc_caps = NULL;
        nv_rs_proc_caps_mig = NULL;
    }
    nv_rs_caps_chrdev_exit();
}
#else
static inline void nv_rs_proc_init(void) {}
static inline void nv_rs_proc_exit(void) {}
#endif

enum nv_rs_pool_kind {
    NV_RS_POOL_NONE = 0,
    NV_RS_POOL_WB = 1,
    NV_RS_POOL_PAT = 2,
};
/* Per-pool in-flight reservation claims and their live credit in Rust `AllocLedger::pool_claim`,
 * protected by `nv_rs_rmapi_alloc_lock`. Conservation invariant:
 *   AllocLedger::pool_claim == nv_rs_pool_credit[NV_RS_POOL_WB] + nv_rs_pool_credit[NV_RS_POOL_PAT]
 *   and nv_rs_pool_credit[k] <= min(nv_rs_pool_claims[k], avail[k])
 * Every credit page is retired at most once across pop, detach, trim, shortfall, rollback, and
 * insert, so one pool's reclaim can never double-debit or wipe another pool's in-flight claim. */
static u64 nv_rs_pool_claims[3];
static u64 nv_rs_pool_credit[3];

static inline void nv_rs_pool_sync_credit_locked(enum nv_rs_pool_kind kind, u64 avail_after)
{
    u64 cap;

    if (kind == NV_RS_POOL_NONE)
        return;
    cap = min_t(u64, nv_rs_pool_claims[kind], avail_after);
    if (nv_rs_pool_credit[kind] > cap) {
        u64 retire = nv_rs_pool_credit[kind] - cap;
        nv_rs_pool_credit[kind] = cap;
        nv_rs_alloc_reg_pool_popped(retire);
    }
}

static inline void nv_rs_pool_claim_release_locked(enum nv_rs_pool_kind kind, u64 *local_claim)
{
    u64 drop;

    if (!*local_claim || kind == NV_RS_POOL_NONE) {
        *local_claim = 0;
        return;
    }
    drop = min_t(u64, *local_claim, nv_rs_pool_claims[kind]);
    nv_rs_pool_claims[kind] -= drop;
    *local_claim = 0;
    if (nv_rs_pool_credit[kind] > nv_rs_pool_claims[kind]) {
        u64 retire = nv_rs_pool_credit[kind] - nv_rs_pool_claims[kind];
        nv_rs_pool_credit[kind] = nv_rs_pool_claims[kind];
        nv_rs_alloc_reg_pool_popped(retire);
    }
}

#ifdef CONFIG_X86
#define NV_RS_PAT_MIN_ORDER 5U
#define NV_RS_PAT_MAX_ORDER 9U
#define NV_RS_PAT_NUM_ORDERS (NV_RS_PAT_MAX_ORDER - NV_RS_PAT_MIN_ORDER + 1U)

struct nv_rs_pat_chunk {
    struct list_head node;
    struct page *head;
    u32 nr_pages;
    u8 order_idx;
};

struct nv_rs_pat_pool_state {
    struct list_head clean_list[NV_RS_PAT_NUM_ORDERS];
    struct list_head dirty_list[NV_RS_PAT_NUM_ORDERS];
    u64 order_pages[NV_RS_PAT_NUM_ORDERS];
    u64 pages;
    u64 in_scrub_pages;
};

static DEFINE_SPINLOCK(nv_rs_pat_pool_lock);
static struct nv_rs_pat_pool_state nv_rs_pat_pool;
static atomic64_t nv_rs_pat_pool_total = ATOMIC64_INIT(0);
static atomic64_t nv_rs_pat_in_scrub_total = ATOMIC64_INIT(0);
static atomic64_t nv_rs_pat_pending_free_total = ATOMIC64_INIT(0);
static atomic64_t nv_rs_pat_leaked_total = ATOMIC64_INIT(0);
static atomic_t nv_rs_pat_pool_stopping = ATOMIC_INIT(1);
static bool nv_rs_pat_pool_inited;
static struct work_struct nv_rs_pat_scrub_work;
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 7, 0)
static struct shrinker *nv_rs_pat_shrinker;
#else
static struct shrinker nv_rs_pat_shrinker;
static bool nv_rs_pat_shrinker_registered;
#endif

static inline u64 nv_rs_pat_pool_total_pages(void)
{
    s64 n = atomic64_read(&nv_rs_pat_pool_total);
    return n > 0 ? (u64)n : 0ULL;
}

static inline u64 nv_rs_rmapi_total_pool_pages(void)
{
    return nv_rs_sysmem_pool_len() + nv_rs_pat_pool_total_pages();
}

static bool nv_rs_pat_pool_enabled(void)
{
    return smp_load_acquire(&nv_rs_pat_pool_inited) &&
           READ_ONCE(pat_page_pool_mb) > 0 &&
           atomic_read(&nv_rs_pat_pool_stopping) == 0;
}

/* Returns true iff the PAT pool is enabled, has at least `count` unclaimed
 * poppable pages in orders `<= count`, AND can greedily cover every page of
 * `count` with pooled chunks (preventing `memory_max` bypass on small or
 * uncoverable allocations). Caller holds `nv_rs_rmapi_alloc_lock`. */
static bool nv_rs_pat_pool_can_reuse(u64 count, u64 claimed)
{
    u64 total_avail, avail_fit = 0, rem = count;
    int oi;

    if (!nv_rs_pat_pool_enabled() ||
        count < (1ULL << NV_RS_PAT_MIN_ORDER) ||
        (count & ((1ULL << NV_RS_PAT_MIN_ORDER) - 1)) != 0)
        return false;

    spin_lock(&nv_rs_pat_pool_lock);
    total_avail = nv_rs_pat_pool.pages > nv_rs_pat_pool.in_scrub_pages
                      ? nv_rs_pat_pool.pages - nv_rs_pat_pool.in_scrub_pages
                      : 0;
    for (oi = (int)NV_RS_PAT_NUM_ORDERS - 1; oi >= 0; oi--) {
        u64 span = 1ULL << (NV_RS_PAT_MIN_ORDER + (unsigned int)oi);

        if (span <= count) {
            u64 avail_o = nv_rs_pat_pool.order_pages[oi];

            avail_fit += avail_o;
            if (rem >= span && avail_o >= span) {
                u64 take = min_t(u64, avail_o, (rem / span) * span);
                rem -= take;
            }
        }
    }
    spin_unlock(&nv_rs_pat_pool_lock);

    return rem == 0 &&
           total_avail > claimed && total_avail - claimed >= count &&
           avail_fit > claimed && avail_fit - claimed >= count;
}

/* Zeroes a contiguous UC- chunk directly through its UC- kernel direct-map
 * address (matching its direct-map PAT attribute with a single memory type,
 * avoiding x86 WC/UC- aliasing and avoiding global IPI TLB shootdowns). In
 * background mode (`check_stop == true`), yields every 64 KiB and aborts promptly
 * when the pool is stopping. */
static bool nv_rs_pat_scrub_chunk(struct nv_rs_pat_chunk *chunk, bool check_stop)
{
    u8 *base = (u8 *)page_address(chunk->head);
    u32 off = 0;
    bool completed = true;

    if (WARN_ON_ONCE(!base))
        return false;

    while (off < chunk->nr_pages) {
        u32 step = min_t(u32, chunk->nr_pages - off, 16U);

        if (check_stop && atomic_read(&nv_rs_pat_pool_stopping)) {
            completed = false;
            break;
        }
        memset(base + ((size_t)off << PAGE_SHIFT), 0, (size_t)step << PAGE_SHIFT);
        off += step;
        if (check_stop)
            cond_resched();
    }
    mb();
    return completed;
}

/* Restores write-back PAT attribute and returns every chunk on `free_list` to
 * the page allocator. Every chunk on `free_list` stays counted in both
 * `nv_rs_pat_pool_total` and `nv_rs_pat_pending_free_total` until release
 * completes (preserving the charge-until-release invariant across trim,
 * shrinker, bad-scrub, and exit callers). Pages whose WB restoration fails
 * remain accounted in `nv_rs_pat_pool_total` (and `nv_rs_pat_leaked_total`)
 * without re-entering reusable pool lists. Runs outside all locks. */
static u64 nv_rs_pat_chunk_free_list(struct list_head *free_list)
{
    struct nv_rs_pat_chunk *chunk, *tmp;
    u64 freed = 0;

    list_for_each_entry_safe(chunk, tmp, free_list, node) {
        u32 nr = chunk->nr_pages;
        int rc;

        list_del(&chunk->node);
        rc = set_pages_wb(chunk->head, (int)nr);
        if (rc == 0) {
            u32 k;
            for (k = 0; k < nr; k++)
                __free_page(chunk->head + k);
            atomic64_sub((s64)nr, &nv_rs_pat_pool_total);
            freed += nr;
        } else {
            atomic64_add((s64)nr, &nv_rs_pat_leaked_total);
            pr_warn_ratelimited("nvidia_rs: leaking %u PAT-pooled pages whose WB attribute could not be restored (%d)\n",
                                nr, rc);
        }
        atomic64_sub((s64)nr, &nv_rs_pat_pending_free_total);
        kfree(chunk);
    }
    return freed;
}

/* Detaches up to (at least) `target_pages` of pooled chunks into `reclaim`
 * while caller holds `nv_rs_rmapi_alloc_lock`, returning the exact order-0
 * page count removed and retiring `NV_RS_POOL_PAT` claim credit at most once.
 * When `min_keep_avail > 0`, only detaches chunks that leave at least
 * `min_keep_avail` poppable PAT pages intact so idle chunks are reclaimed
 * before disturbing in-flight PAT reservations. Detached pages stay accounted
 * in `nv_rs_pat_pool_total` (tracked via `nv_rs_pat_pending_free_total`) until
 * `nv_rs_pat_chunk_free_list()` completes WB restoration and release. */
static u64 nv_rs_pat_pool_detach_locked(struct list_head *reclaim, u64 target_pages,
                                        u64 min_keep_avail)
{
    u64 detached = 0, avail_after;
    unsigned int dirty_pass;

    if (!target_pages)
        return 0;

    spin_lock(&nv_rs_pat_pool_lock);
    avail_after = nv_rs_pat_pool.pages > nv_rs_pat_pool.in_scrub_pages
                      ? nv_rs_pat_pool.pages - nv_rs_pat_pool.in_scrub_pages
                      : 0;
    for (dirty_pass = 0; dirty_pass < 2 && detached < target_pages; dirty_pass++) {
        struct list_head *lists = dirty_pass == 0 ? nv_rs_pat_pool.dirty_list
                                                  : nv_rs_pat_pool.clean_list;
        int oi;

        for (oi = (int)NV_RS_PAT_NUM_ORDERS - 1; oi >= 0 && detached < target_pages; oi--) {
            while (!list_empty(&lists[oi]) && detached < target_pages) {
                struct nv_rs_pat_chunk *c =
                    list_first_entry(&lists[oi], struct nv_rs_pat_chunk, node);
                if (min_keep_avail > 0 &&
                    (avail_after < min_keep_avail || avail_after - min_keep_avail < c->nr_pages))
                    break;
                list_move_tail(&c->node, reclaim);
                nv_rs_pat_pool.order_pages[oi] -= c->nr_pages;
                nv_rs_pat_pool.pages -= c->nr_pages;
                avail_after = nv_rs_pat_pool.pages > nv_rs_pat_pool.in_scrub_pages
                                  ? nv_rs_pat_pool.pages - nv_rs_pat_pool.in_scrub_pages
                                  : 0;
                detached += c->nr_pages;
            }
        }
    }
    if (detached)
        atomic64_add((s64)detached, &nv_rs_pat_pending_free_total);
    spin_unlock(&nv_rs_pat_pool_lock);

    if (detached)
        nv_rs_pool_sync_credit_locked(NV_RS_POOL_PAT, avail_after);
    return detached;
}

static void nv_rs_pat_scrub_work_fn(struct work_struct *work)
{
    (void)work;
    for (;;) {
        struct nv_rs_pat_chunk *chunk = NULL;
        int oi;

        if (atomic_read(&nv_rs_pat_pool_stopping))
            break;

        spin_lock(&nv_rs_pat_pool_lock);
        for (oi = (int)NV_RS_PAT_NUM_ORDERS - 1; oi >= 0; oi--) {
            if (!list_empty(&nv_rs_pat_pool.dirty_list[oi])) {
                chunk = list_first_entry(&nv_rs_pat_pool.dirty_list[oi],
                                         struct nv_rs_pat_chunk, node);
                list_del_init(&chunk->node);
                nv_rs_pat_pool.order_pages[oi] -= chunk->nr_pages;
                nv_rs_pat_pool.in_scrub_pages += chunk->nr_pages;
                atomic64_add((s64)chunk->nr_pages, &nv_rs_pat_in_scrub_total);
                break;
            }
        }
        spin_unlock(&nv_rs_pat_pool_lock);

        if (!chunk)
            break;

        if (nv_rs_pat_scrub_chunk(chunk, true)) {
            spin_lock(&nv_rs_pat_pool_lock);
            nv_rs_pat_pool.in_scrub_pages -= chunk->nr_pages;
            atomic64_sub((s64)chunk->nr_pages, &nv_rs_pat_in_scrub_total);
            nv_rs_pat_pool.order_pages[chunk->order_idx] += chunk->nr_pages;
            if (atomic_read(&nv_rs_pat_pool_stopping)) {
                list_add(&chunk->node, &nv_rs_pat_pool.dirty_list[chunk->order_idx]);
                spin_unlock(&nv_rs_pat_pool_lock);
                break;
            }
            list_add(&chunk->node, &nv_rs_pat_pool.clean_list[chunk->order_idx]);
            spin_unlock(&nv_rs_pat_pool_lock);
        } else {
            spin_lock(&nv_rs_pat_pool_lock);
            nv_rs_pat_pool.in_scrub_pages -= chunk->nr_pages;
            atomic64_sub((s64)chunk->nr_pages, &nv_rs_pat_in_scrub_total);
            nv_rs_pat_pool.order_pages[chunk->order_idx] += chunk->nr_pages;
            list_add(&chunk->node, &nv_rs_pat_pool.dirty_list[chunk->order_idx]);
            spin_unlock(&nv_rs_pat_pool_lock);
            break;
        }
        cond_resched();
    }
}

static bool nv_rs_pat_run_contiguous(struct page **pages, u64 start, u32 span)
{
    struct page *head = pages[start];
    unsigned long base_pfn;
    u8 *base_addr;
    u32 k;

    if (!head || PageHighMem(head) || PageCompound(head) || page_count(head) != 1)
        return false;
    base_pfn = page_to_pfn(head);
    if (!IS_ALIGNED(base_pfn, span))
        return false;
    base_addr = page_address(head);
    if (!base_addr)
        return false;
    for (k = 1; k < span; k++) {
        struct page *p = pages[start + k];
        if (p != head + k || PageCompound(p) || page_count(p) != 1)
            return false;
        if (page_to_pfn(p) != base_pfn + k)
            return false;
        if (page_address(p) != base_addr + ((size_t)k << PAGE_SHIFT))
            return false;
    }
    return true;
}

static bool nv_rs_pat_pool_try_push_chunk(u8 order_idx, struct page *head, u32 span)
{
    u64 cap_pages = ((u64)READ_ONCE(pat_page_pool_mb) << 20) >> PAGE_SHIFT;
    struct nv_rs_pat_chunk *chunk;
    bool pushed = false;

    if (!cap_pages || nv_rs_pat_pool_total_pages() + span > cap_pages)
        return false;

    chunk = kmalloc(sizeof(*chunk), GFP_KERNEL | __GFP_NOWARN);
    if (!chunk)
        return false;
    INIT_LIST_HEAD(&chunk->node);
    chunk->head = head;
    chunk->nr_pages = span;
    chunk->order_idx = order_idx;

    spin_lock(&nv_rs_pat_pool_lock);
    if (!atomic_read(&nv_rs_pat_pool_stopping) &&
        nv_rs_pat_pool_total_pages() + span <= cap_pages) {
        list_add(&chunk->node, &nv_rs_pat_pool.dirty_list[order_idx]);
        nv_rs_pat_pool.order_pages[order_idx] += span;
        nv_rs_pat_pool.pages += span;
        atomic64_add((s64)span, &nv_rs_pat_pool_total);
        pushed = true;
    }
    spin_unlock(&nv_rs_pat_pool_lock);

    if (!pushed)
        kfree(chunk);
    return pushed;
}

/* Scans `pages[0..count]` of a UC- allocation for aligned contiguous order-5..9
 * chunks, pushes them into the UC- PAT pool, compacts non-pooled pages
 * in-place into `pages[0..leftover]`, and returns `leftover`. */
static u64 nv_rs_pat_pool_push_pages(struct page **pages, u64 count)
{
    u64 i = 0, leftover = 0;
    bool any_pushed = false;
    bool cap_hit = false;

    while (i < count) {
        bool chunk_pushed = false;

        if (!cap_hit && count - i >= (1ULL << NV_RS_PAT_MIN_ORDER)) {
            int ord;

            for (ord = (int)NV_RS_PAT_MAX_ORDER; ord >= (int)NV_RS_PAT_MIN_ORDER; ord--) {
                u32 span = 1U << ord;

                if (i + span <= count && nv_rs_pat_run_contiguous(pages, i, span)) {
                    if (nv_rs_pat_pool_try_push_chunk((u8)(ord - (int)NV_RS_PAT_MIN_ORDER),
                                                      pages[i], span)) {
                        i += span;
                        any_pushed = true;
                        chunk_pushed = true;
                    } else {
                        cap_hit = true;
                    }
                    break;
                }
            }
        }
        if (!chunk_pushed)
            pages[leftover++] = pages[i++];
    }

    if (any_pushed && !atomic_read(&nv_rs_pat_pool_stopping))
        queue_work(NV_RS_SYSTEM_DFL_WQ, &nv_rs_pat_scrub_work);
    return leftover;
}

/* Pops up to `count` already-UC- zeroed pages from the PAT pool (shared by
 * cache==1 UC and cache==2 WC allocations). Clean chunks are returned with zero
 * scrubbing; dirty chunks are scrubbed inline via temporary WC `vmap`. */
static u64 nv_rs_pat_pool_pop_pages(struct page **out_pages, u64 count,
                                    enum nv_rs_pool_kind claim_kind, u64 *local_claim)
{
    LIST_HEAD(clean_chunks);
    LIST_HEAD(dirty_chunks);
    LIST_HEAD(bad_chunks);
    u64 remain = count, popped = 0, filled = 0, avail_after = 0;
    struct nv_rs_pat_chunk *chunk, *tmp;

    if (!nv_rs_pat_pool_enabled() ||
        count < (1ULL << NV_RS_PAT_MIN_ORDER) ||
        nv_rs_pat_pool_total_pages() == 0)
        return 0;

    mutex_lock(&nv_rs_rmapi_alloc_lock);
    spin_lock(&nv_rs_pat_pool_lock);
    while (remain >= (1ULL << NV_RS_PAT_MIN_ORDER)) {
        bool got = false;
        int oi;

        for (oi = (int)NV_RS_PAT_NUM_ORDERS - 1; oi >= 0; oi--) {
            u64 span = 1ULL << (NV_RS_PAT_MIN_ORDER + (unsigned int)oi);

            if (remain >= span && !list_empty(&nv_rs_pat_pool.clean_list[oi])) {
                chunk = list_first_entry(&nv_rs_pat_pool.clean_list[oi],
                                         struct nv_rs_pat_chunk, node);
                list_move_tail(&chunk->node, &clean_chunks);
                nv_rs_pat_pool.order_pages[oi] -= span;
                nv_rs_pat_pool.pages -= span;
                remain -= span;
                popped += span;
                got = true;
                break;
            }
        }
        if (!got) {
            for (oi = (int)NV_RS_PAT_NUM_ORDERS - 1; oi >= 0; oi--) {
                u64 span = 1ULL << (NV_RS_PAT_MIN_ORDER + (unsigned int)oi);

                if (remain >= span && !list_empty(&nv_rs_pat_pool.dirty_list[oi])) {
                    chunk = list_first_entry(&nv_rs_pat_pool.dirty_list[oi],
                                             struct nv_rs_pat_chunk, node);
                    list_move_tail(&chunk->node, &dirty_chunks);
                    nv_rs_pat_pool.order_pages[oi] -= span;
                    nv_rs_pat_pool.pages -= span;
                    remain -= span;
                    popped += span;
                    got = true;
                    break;
                }
            }
        }
        if (!got)
            break;
    }
    if (popped)
        atomic64_sub((s64)popped, &nv_rs_pat_pool_total);
    avail_after = nv_rs_pat_pool.pages > nv_rs_pat_pool.in_scrub_pages
                      ? nv_rs_pat_pool.pages - nv_rs_pat_pool.in_scrub_pages
                      : 0;
    spin_unlock(&nv_rs_pat_pool_lock);
    if (popped) {
        u64 my_used = (claim_kind == NV_RS_POOL_PAT) ? min_t(u64, popped, *local_claim) : 0;

        if (my_used) {
            u64 drop = min_t(u64, my_used, nv_rs_pool_claims[NV_RS_POOL_PAT]);
            *local_claim -= my_used;
            nv_rs_pool_claims[NV_RS_POOL_PAT] -= drop;
        }
        nv_rs_pool_sync_credit_locked(NV_RS_POOL_PAT, avail_after);
    }
    mutex_unlock(&nv_rs_rmapi_alloc_lock);

    list_for_each_entry_safe(chunk, tmp, &clean_chunks, node) {
        u32 k;
        list_del(&chunk->node);
        for (k = 0; k < chunk->nr_pages; k++)
            out_pages[filled++] = chunk->head + k;
        kfree(chunk);
    }
    list_for_each_entry_safe(chunk, tmp, &dirty_chunks, node) {
        u32 k;
        if (!nv_rs_pat_scrub_chunk(chunk, false)) {
            atomic64_add((s64)chunk->nr_pages, &nv_rs_pat_pool_total);
            atomic64_add((s64)chunk->nr_pages, &nv_rs_pat_pending_free_total);
            list_move_tail(&chunk->node, &bad_chunks);
            continue;
        }
        list_del(&chunk->node);
        for (k = 0; k < chunk->nr_pages; k++)
            out_pages[filled++] = chunk->head + k;
        kfree(chunk);
        cond_resched();
    }
    if (!list_empty(&bad_chunks))
        (void)nv_rs_pat_chunk_free_list(&bad_chunks);
    return filled;
}

static void nv_rs_pat_pool_trim_to(u64 target_total_pages, bool preserve_claims)
{
    bool flushed_scrub = false;

    for (;;) {
        LIST_HEAD(reclaim);
        u64 total, detached = 0;
        bool need_flush = false;

        mutex_lock(&nv_rs_rmapi_alloc_lock);
        total = nv_rs_rmapi_total_pool_pages();
        if (total > target_total_pages) {
            u64 keep = preserve_claims ? nv_rs_pool_claims[NV_RS_POOL_PAT] : 0;
            detached = nv_rs_pat_pool_detach_locked(&reclaim, total - target_total_pages, keep);
            if (!detached && !flushed_scrub && atomic64_read(&nv_rs_pat_in_scrub_total) > 0)
                need_flush = true;
        }
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        if (detached) {
            (void)nv_rs_pat_chunk_free_list(&reclaim);
            continue;
        }
        if (need_flush) {
            flushed_scrub = true;
            flush_work(&nv_rs_pat_scrub_work);
            continue;
        }
        break;
    }
}

static unsigned long nv_rs_pat_shrinker_count(struct shrinker *s, struct shrink_control *sc)
{
    s64 total = atomic64_read(&nv_rs_pat_pool_total) -
                atomic64_read(&nv_rs_pat_in_scrub_total) -
                atomic64_read(&nv_rs_pat_pending_free_total) -
                atomic64_read(&nv_rs_pat_leaked_total);

    (void)s;
    (void)sc;
    if (total <= 0) {
#ifdef SHRINK_EMPTY
        return SHRINK_EMPTY;
#else
        return 0;
#endif
    }
    return (unsigned long)total;
}

static unsigned long nv_rs_pat_shrinker_scan(struct shrinker *s, struct shrink_control *sc)
{
    LIST_HEAD(reclaim);
    u64 detached;
    unsigned long target = sc ? sc->nr_to_scan : 0;

    (void)s;
    if (!target)
        return 0;
    if (!gfpflags_allow_blocking(sc->gfp_mask))
        return SHRINK_STOP;
    /* Trylock avoids direct-reclaim self-deadlock when a GFP_KERNEL allocation
     * runs under nv_rs_rmapi_alloc_lock. */
    if (!mutex_trylock(&nv_rs_rmapi_alloc_lock))
        return SHRINK_STOP;
    detached = nv_rs_pat_pool_detach_locked(&reclaim, (u64)target, 0);
    mutex_unlock(&nv_rs_rmapi_alloc_lock);

    if (!detached)
        return SHRINK_STOP;
    {
        u64 freed = nv_rs_pat_chunk_free_list(&reclaim);
        return freed ? (unsigned long)freed : SHRINK_STOP;
    }
}

static void nv_rs_pat_pool_init(void)
{
    unsigned int oi;
    bool registered = false;

    for (oi = 0; oi < NV_RS_PAT_NUM_ORDERS; oi++) {
        INIT_LIST_HEAD(&nv_rs_pat_pool.clean_list[oi]);
        INIT_LIST_HEAD(&nv_rs_pat_pool.dirty_list[oi]);
        nv_rs_pat_pool.order_pages[oi] = 0;
    }
    nv_rs_pat_pool.pages = 0;
    nv_rs_pat_pool.in_scrub_pages = 0;
    atomic64_set(&nv_rs_pat_pool_total, 0);
    atomic64_set(&nv_rs_pat_in_scrub_total, 0);
    atomic64_set(&nv_rs_pat_pending_free_total, 0);
    atomic64_set(&nv_rs_pat_leaked_total, 0);
    INIT_WORK(&nv_rs_pat_scrub_work, nv_rs_pat_scrub_work_fn);
    atomic_set(&nv_rs_pat_pool_stopping, 1);
    smp_store_release(&nv_rs_pat_pool_inited, false);

#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 7, 0)
    nv_rs_pat_shrinker = shrinker_alloc(0, "nv-rs-pat-pool");
    if (nv_rs_pat_shrinker) {
        nv_rs_pat_shrinker->count_objects = nv_rs_pat_shrinker_count;
        nv_rs_pat_shrinker->scan_objects = nv_rs_pat_shrinker_scan;
        nv_rs_pat_shrinker->seeks = DEFAULT_SEEKS;
        nv_rs_pat_shrinker->batch = 512;
        shrinker_register(nv_rs_pat_shrinker);
        registered = true;
    } else {
        pr_warn("nvidia_rs: failed to allocate PAT pool shrinker; leaving PAT pool disabled\n");
    }
#elif LINUX_VERSION_CODE >= KERNEL_VERSION(6, 0, 0)
    memset(&nv_rs_pat_shrinker, 0, sizeof(nv_rs_pat_shrinker));
    nv_rs_pat_shrinker.count_objects = nv_rs_pat_shrinker_count;
    nv_rs_pat_shrinker.scan_objects = nv_rs_pat_shrinker_scan;
    nv_rs_pat_shrinker.seeks = DEFAULT_SEEKS;
    nv_rs_pat_shrinker.batch = 512;
    if (register_shrinker(&nv_rs_pat_shrinker, "nv-rs-pat-pool") == 0) {
        nv_rs_pat_shrinker_registered = true;
        registered = true;
    } else {
        pr_warn("nvidia_rs: failed to register PAT pool shrinker; leaving PAT pool disabled\n");
    }
#else
    memset(&nv_rs_pat_shrinker, 0, sizeof(nv_rs_pat_shrinker));
    nv_rs_pat_shrinker.count_objects = nv_rs_pat_shrinker_count;
    nv_rs_pat_shrinker.scan_objects = nv_rs_pat_shrinker_scan;
    nv_rs_pat_shrinker.seeks = DEFAULT_SEEKS;
    nv_rs_pat_shrinker.batch = 512;
    if (register_shrinker(&nv_rs_pat_shrinker) == 0) {
        nv_rs_pat_shrinker_registered = true;
        registered = true;
    } else {
        pr_warn("nvidia_rs: failed to register PAT pool shrinker; leaving PAT pool disabled\n");
    }
#endif
    if (registered) {
        atomic_set(&nv_rs_pat_pool_stopping, 0);
        smp_store_release(&nv_rs_pat_pool_inited, true);
    }
}

static void nv_rs_pat_pool_exit(void)
{
    LIST_HEAD(reclaim);

    if (!smp_load_acquire(&nv_rs_pat_pool_inited))
        return;

#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 7, 0)
    if (nv_rs_pat_shrinker) {
        shrinker_free(nv_rs_pat_shrinker);
        nv_rs_pat_shrinker = NULL;
    }
#else
    if (nv_rs_pat_shrinker_registered) {
        unregister_shrinker(&nv_rs_pat_shrinker);
        nv_rs_pat_shrinker_registered = false;
    }
#endif
    atomic_set(&nv_rs_pat_pool_stopping, 1);
    cancel_work_sync(&nv_rs_pat_scrub_work);

    mutex_lock(&nv_rs_rmapi_alloc_lock);
    (void)nv_rs_pat_pool_detach_locked(&reclaim, U64_MAX, 0);
    mutex_unlock(&nv_rs_rmapi_alloc_lock);

    (void)nv_rs_pat_chunk_free_list(&reclaim);
    WARN_ON_ONCE(atomic64_read(&nv_rs_pat_pool_total) != atomic64_read(&nv_rs_pat_leaked_total));
    WARN_ON_ONCE(atomic64_read(&nv_rs_pat_pending_free_total) != 0);
    WARN_ON_ONCE(atomic64_read(&nv_rs_pat_in_scrub_total) != 0);
    smp_store_release(&nv_rs_pat_pool_inited, false);
}
#else
#define NV_RS_PAT_MIN_ORDER 5U
static inline u64 nv_rs_pat_pool_total_pages(void) { return 0; }
static inline u64 nv_rs_rmapi_total_pool_pages(void) { return nv_rs_sysmem_pool_len(); }
static inline bool nv_rs_pat_pool_can_reuse(u64 count, u64 claimed)
{
    (void)count;
    (void)claimed;
    return false;
}
static inline bool nv_rs_pat_pool_enabled(void) { return false; }
static inline u64 nv_rs_pat_pool_push_pages(struct page **pages, u64 count)
{
    (void)pages;
    return count;
}
static inline u64 nv_rs_pat_pool_pop_pages(struct page **out_pages, u64 count,
                                           enum nv_rs_pool_kind claim_kind, u64 *local_claim)
{
    (void)out_pages;
    (void)count;
    (void)claim_kind;
    (void)local_claim;
    return 0;
}
static inline void nv_rs_pat_pool_trim_to(u64 target_total_pages, bool preserve_claims)
{
    (void)target_total_pages;
    (void)preserve_claims;
}
static inline void nv_rs_pat_pool_init(void) {}
static inline void nv_rs_pat_pool_exit(void) {}
#endif

static u32 nv_rs_sysmem_pool_pop_pages(struct page **pages, u32 limit,
                                       enum nv_rs_pool_kind claim_kind, u64 *local_claim)
{
    u32 count, i;

    if (!limit || nv_rs_sysmem_pool_len() == 0)
        return 0;
    /* The pool and the claim an in-flight reservation holds on it move in one critical section:
     * only consume claims belonging to `NV_RS_POOL_WB` so another pool's in-flight claim is
     * never wiped. */
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    mutex_lock(&nv_rs_sysmem_pool_lock);
    count = nv_rs_sysmem_pool_pop_batch(pages, limit);
    mutex_unlock(&nv_rs_sysmem_pool_lock);
    if (count) {
        u64 wb_after = nv_rs_sysmem_pool_len();
        u64 my_used = (claim_kind == NV_RS_POOL_WB) ? min_t(u64, count, *local_claim) : 0;

        if (my_used) {
            u64 drop = min_t(u64, my_used, nv_rs_pool_claims[NV_RS_POOL_WB]);
            *local_claim -= my_used;
            nv_rs_pool_claims[NV_RS_POOL_WB] -= drop;
        }
        nv_rs_pool_sync_credit_locked(NV_RS_POOL_WB, wb_after);
    }
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    for (i = 0; i < count; i++)
        clear_highpage(pages[i]);
    return count;
}

static void nv_rs_rmapi_free_page_array(struct page **pages, u64 count);

static void nv_rs_sysmem_pool_push_pages(struct page **pages, u64 count, int retain_mb)
{
    u64 index = 0;
    u64 cap_pages = retain_mb > 0 ? (((u64)(unsigned int)retain_mb << 20) >> PAGE_SHIFT)
                                    : (retain_mb < 0 ? U64_MAX : 0ULL);

    mutex_lock(&nv_rs_sysmem_pool_lock);
    /* Push in reverse so LIFO pop_hot_batch returns contiguous order-9 runs in forward order,
     * and stop immediately once a positive retention cap is reached so large frees never bloat. */
    while (index < count && nv_rs_sysmem_pool_len() < cap_pages) {
        if (!nv_rs_sysmem_pool_push(pages[count - 1 - index]))
            break;
        index++;
    }
    mutex_unlock(&nv_rs_sysmem_pool_lock);
    if (index < count)
        nv_rs_rmapi_free_page_array(pages, count - index);
}

/*
 * Trim pooled system memory pages down to at most retain_pages order-0 pages.
 * When `preserve_claims` is true, never trims below `nv_rs_pool_claims[NV_RS_POOL_WB]`
 * so in-flight WB reservations stay intact while idle PAT pages are reclaimed first.
 * Runs outside nv_rs_rmapi_lock in a sleepable context; pool ordering lives in
 * Rust (`SysmemPagePool` in `src/nvidia/src/rmapi/alloc_registry.rs`).
 */
static void nv_rs_rmapi_trim_page_pools_impl(unsigned long retain_pages, bool preserve_claims)
{
    for (;;) {
        struct page *page;
        u64 eff_retain;

        /* Same critical section as nv_rs_sysmem_pool_pop_pages(): the page and the claim on it move together. */
        mutex_lock(&nv_rs_rmapi_alloc_lock);
        eff_retain = (u64)retain_pages;
        if (preserve_claims && nv_rs_pool_claims[NV_RS_POOL_WB] > eff_retain)
            eff_retain = nv_rs_pool_claims[NV_RS_POOL_WB];
        mutex_lock(&nv_rs_sysmem_pool_lock);
        page = (struct page *)nv_rs_sysmem_pool_pop_for_trim(eff_retain);
        mutex_unlock(&nv_rs_sysmem_pool_lock);
        if (page)
            nv_rs_pool_sync_credit_locked(NV_RS_POOL_WB, nv_rs_sysmem_pool_len());
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        if (!page)
            break;
        __free_page(page);
    }
}

static void nv_rs_rmapi_trim_page_pools(unsigned long retain_pages)
{
    nv_rs_rmapi_trim_page_pools_impl(retain_pages, false);
}

/*
 * Called on both control-fd and per-GPU device-fd close after nv_rs_rmapi_lock
 * is dropped, returning pooled system pages to the OS per
 * system_memory_pool_retain_mb.
 */
static void nv_rs_rmapi_trim_page_pools_on_client_close(void)
{
    int retain_mb = READ_ONCE(system_memory_pool_retain_mb);
    u64 retain_pages;

    if (retain_mb < 0)
        return;

    retain_pages = ((u64)(unsigned int)retain_mb << 20) >> PAGE_SHIFT;
    nv_rs_rmapi_trim_page_pools((unsigned long)retain_pages);
}

/* Trims idle/unclaimed WB pages first, then idle/unclaimed PAT pages, down to at most
 * `target` combined pages without disturbing in-flight WB reservations. If `total_pool > target`
 * still holds after pass 1, pass 2 reclaims indivisible multi-order PAT chunks (which may back
 * partial claims while holding unclaimed headroom) and, when `!preserve_claims`, trims WB.
 * Runs outside `nv_rs_rmapi_alloc_lock` in a sleepable context. Returns true iff the combined
 * pool count actually decreased below `before_total`. */
static bool nv_rs_rmapi_trim_pools_to(u64 target, u64 before_total, bool preserve_claims)
{
    if (nv_rs_sysmem_pool_len() > 0) {
        u64 pat_pages = nv_rs_pat_pool_total_pages();
        u64 wb_target = target > pat_pages ? target - pat_pages : 0;
        if (nv_rs_sysmem_pool_len() > wb_target)
            nv_rs_rmapi_trim_page_pools_impl((unsigned long)wb_target, true);
    }
    if (nv_rs_rmapi_total_pool_pages() > target)
        nv_rs_pat_pool_trim_to(target, true);
    if (nv_rs_rmapi_total_pool_pages() > target)
        nv_rs_pat_pool_trim_to(target, false);
    if (!preserve_claims && nv_rs_rmapi_total_pool_pages() > target && nv_rs_sysmem_pool_len() > 0) {
        u64 pat_pages = nv_rs_pat_pool_total_pages();
        u64 wb_target = target > pat_pages ? target - pat_pages : 0;
        if (nv_rs_sysmem_pool_len() > wb_target)
            nv_rs_rmapi_trim_page_pools_impl((unsigned long)wb_target, false);
    }
    return nv_rs_rmapi_total_pool_pages() < before_total;
}

/* Trims idle WB/PAT pool pages so a fresh charge of `need` pages (which cannot
 * reuse pooled pages) can fit `total_max` and (for `!user_pinned`) `memory_max`.
 * Returns true iff the caller should run its bounded retry (either because
 * concurrent reclaim already made the charge fit, or because trimming freed
 * headroom); returns false when the charge cannot fit even with an empty pool.
 * Runs outside `nv_rs_rmapi_alloc_lock`. */
static noinline bool nv_rs_rmapi_pool_fit_fresh(u64 need, bool user_pinned)
{
    u64 target, total_pool;
    bool ok;

    if (!need)
        return false;
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    total_pool = nv_rs_rmapi_total_pool_pages();
    ok = nv_rs_alloc_reg_pool_trim_target_fresh(need, user_pinned, total_pool,
                                                nv_rs_rmapi_total_max_pages(),
                                                nv_rs_rmapi_memory_max_pages(),
                                                &target);
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    if (!ok)
        return false;
    if (total_pool <= target)
        return true;
    if (nv_rs_rmapi_trim_pools_to(target, total_pool, true))
        return true;
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    total_pool = nv_rs_rmapi_total_pool_pages();
    ok = nv_rs_alloc_reg_pool_trim_target_fresh(need, user_pinned, total_pool,
                                                nv_rs_rmapi_total_max_pages(),
                                                nv_rs_rmapi_memory_max_pages(),
                                                &target) &&
         total_pool <= target;
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    return ok;
}

/* Protected by `nv_rs_rmapi_alloc_lock`: records the last required extra-charge
 * shortfall (from PFN-index admission in `nv_rs_rmapi_alloc_ensure_sorted_pfns` or
 * `nv_rs_rmapi_dma_map_ensure_sorted_pfns`) so outer sleepable DMA-map entry points
 * can drop the lock, trim idle WB/PAT pool pages to fit, and retry with a bound. */
static u64 nv_rs_rmapi_extra_charge_need;
static bool nv_rs_rmapi_extra_charge_user_pinned;

static bool nv_rs_rmapi_charge_extra_locked(u64 charge, bool user_pinned)
{
    if (nv_rs_alloc_reg_charge_extra(charge, user_pinned, nv_rs_rmapi_total_pool_pages(),
                                     nv_rs_rmapi_total_max_pages(),
                                     nv_rs_rmapi_memory_max_pages()))
        return true;
    nv_rs_rmapi_extra_charge_need = charge;
    nv_rs_rmapi_extra_charge_user_pinned = user_pinned;
    return false;
}

/* Attempts a bounded WB/PAT pool trim when a required PFN-index charge failed with
 * NO_MEMORY. Caller must have already dropped `nv_rs_rmapi_alloc_lock` and unwound any
 * unpublished DMA mapping (passing `fresh_map = dm->charge - dm->reserved` refunded by
 * that unwind so the trim frees headroom for both the map and the index together). */
static bool nv_rs_rmapi_extra_charge_try_reclaim(u32 status, int *attempt,
                                                 u64 fresh_map, bool dm_user_pinned,
                                                 u64 extra_need, bool extra_pinned)
{
    u64 trim_need;
    bool trim_pinned;

    if (status != NV_RS_STATUS_NO_MEMORY || *attempt >= 2 || !extra_need)
        return false;
    trim_need = (U64_MAX - fresh_map < extra_need) ? U64_MAX : fresh_map + extra_need;
    trim_pinned = extra_pinned && (!fresh_map || dm_user_pinned);
    if (!nv_rs_rmapi_pool_fit_fresh(trim_need, trim_pinned))
        return false;
    (*attempt)++;
    return true;
}

/* A pool that fills the driver's own cap leaves no room for the fresh pages an admission also needs - a record's DMA
 * map - and nothing else reclaims it: retained pages are a cache, and -1 retention never trims them on client close, so
 * every such admission would be refused until the module unloads. The pool is therefore trimmed to the target the
 * ledger computes (`AllocLedger::pool_trim_target`), which leaves room for the request's map pages AND the driver
 * charges already live - a fixed `mem_max - map_pages` target is too high once those charges are counted - and which
 * refuses to trim when even an empty pool cannot admit the request (the charged driver pages alone leave no room, so
 * evicting the pool would only lose reuse). Returns whether it trimmed, so a caller knows a retry can differ from
 * the attempt that failed. */
static noinline bool nv_rs_rmapi_pool_fit_memory_max(u64 count, u64 map_pages, bool can_reuse)
{
    u64 target, total_pool;
    bool ok;

    if (!can_reuse) {
        u64 need = count + map_pages;
        if (need < count)
            return false;
        return nv_rs_rmapi_pool_fit_fresh(need, false);
    }

    mutex_lock(&nv_rs_rmapi_alloc_lock);
    total_pool = nv_rs_rmapi_total_pool_pages();
    ok = nv_rs_alloc_reg_pool_trim_target(count, map_pages, total_pool,
                                          nv_rs_rmapi_total_max_pages(),
                                          nv_rs_rmapi_memory_max_pages(), &target);
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    if (!ok || total_pool <= target)
        return false;
    return nv_rs_rmapi_trim_pools_to(target, total_pool, false);
}

/* The page-attribute changes of the original's nv_set_pages_array_type (580.178.04 nv-vm.c:106-128), which it has
 * on x86 only (conftest-guarded set_pages_array_*). nv_rs_sysmem_make_uncached and nv_rs_sysmem_may_release
 * (src/nvidia/kernel/rmapi_memory.rs) call them and decide what a failure means. set_pages_array_* take an int count:
 * a larger allocation is never changed, so it has nothing to restore. */
int nv_rs_sysmem_make_uncached(struct page **pages, u64 count);
bool nv_rs_sysmem_may_release(struct page **pages, u64 count, bool kernel_uc);
bool nv_rs_rmapi_os_pages_uc(struct page **pages, u64 count);
bool nv_rs_rmapi_os_pages_wb(struct page **pages, u64 count);
bool nv_rs_rmapi_os_pages_uc(struct page **pages, u64 count)
{
#ifdef CONFIG_X86
    return count <= INT_MAX && set_pages_array_uc(pages, (int)count) == 0;
#else
    return false;
#endif
}
bool nv_rs_rmapi_os_pages_wb(struct page **pages, u64 count)
{
#ifdef CONFIG_X86
    return count > INT_MAX || set_pages_array_wb(pages, (int)count) == 0;
#else
    return true;
#endif
}

void *nv_rs_rmapi_kvzalloc(size_t size);
void nv_rs_rmapi_kvfree(void *ptr);

void *nv_rs_rmapi_kvzalloc(size_t size)
{
    void *ptr = kvzalloc(size, GFP_KERNEL_ACCOUNT);
    if (ptr)
        atomic64_inc(&nv_rs_rmapi_kvalloc_live);
    return ptr;
}

void nv_rs_rmapi_kvfree(void *ptr)
{
    if (!ptr)
        return;
    atomic64_dec(&nv_rs_rmapi_kvalloc_live);
    kvfree(ptr);
}

u32 nv_rs_rmapi_os_alloc_pages(u64 count, u64 page, bool contiguous, u32 cache, u64 *token);
void nv_rs_rmapi_os_free_pages(u64 token);
u32 nv_rs_rmapi_os_alloc_rusd(u32 gpu_id, u64 count, u64 *token_out, u64 *dma_out);
u32 nv_rs_rmapi_os_retain_pages(u64 token);
void nv_rs_rmapi_os_release_retained(u64 token);
void nv_rs_rmapi_os_abandon_pages(u64 token);
u32 nv_rs_rmapi_os_lock_user_pages(u64 address, u64 count, bool writable, u64 *token);
void nv_rs_rmapi_os_unlock_user_pages(u64 token);
u32 nv_rs_rmapi_os_kernel_map(u64 token, u64 size);
void nv_rs_rmapi_os_kernel_unmap(u64 token);
u32 nv_rs_rmapi_os_user_map(u64 token, u64 page_index, u32 page_offset, u64 *address);
u32 nv_rs_rmapi_os_match_offset(u64 token, u64 address, u64 *page_index);
u32 nv_rs_rmapi_os_map_pascal_userd(u32 gpu_id, u64 offset, u64 length, s32 descriptor,
                                   u64 owner, u32 block, u64 *address, u64 *cookie);
void nv_rs_rmapi_os_unmap_pascal_userd(u64 cookie);
bool nv_rs_rmapi_userd_block_available(u32 gpu_id, u32 block, u64 owner);
u32 nv_rs_rmapi_os_add_context(s32 descriptor, u32 protection, u64 token, u64 page_index,
                               u32 caching);
u32 nv_rs_rmapi_os_map_register(u32 gpu_id, u64 offset, u64 length, bool write_only,
                                s32 descriptor, u64 *address);
u32 nv_rs_rmapi_os_map_doorbell(u32 gpu_id, u64 offset, u64 length, s32 descriptor, u64 *address);
u32 nv_rs_rmapi_os_map_video(u32 gpu_id, u64 offset, u64 length, s32 descriptor,
                             u64 *address, u64 *owner);
u32 nv_rs_rmapi_os_map_video_scatter(u32 gpu_id, u64 bar1_base,
                                     const struct nv_rs_extent *extents, size_t count,
                                     s32 descriptor, u64 *address, u64 *owner);
u32 nv_rs_rmapi_os_map_video_dyn(u32 gpu_id, const struct nv_rs_extent *extents, size_t count,
                                 bool read_only, u64 bar1_cookie, s32 descriptor, u64 *address);
void nv_rs_rmapi_os_revoke_bar1_cookie(u32 gpu_id, u64 bar1_cookie);
void nv_rs_rmapi_dyn_bar1_ready(u32 gpu_id);
bool nv_rs_rmapi_dyn_bar1_is_live(u32 gpu_id);
void nv_rs_modeset_register_bar1_revoke(void (*fn)(u32 gpu_id));
static void nv_rs_rmapi_revoke_dyn_bar1_runtime(u32 gpu_id, bool pm_lost);
static void nv_rs_rmapi_revoke_gpu_dyn_bar1(int minor, unsigned int generation, u32 gpu_id);
static void nv_rs_rmapi_dyn_bar1_release_file(struct nv_rs_rmapi_file *context);
static bool nv_rs_dyn_bar1_file_busy(struct nv_rs_rmapi_file *context);
static void nv_rs_rmapi_dyn_bar1_exit_drain(void);
u32 nv_rs_rmapi_os_kernel_map_va(u64 token, u64 offset, u64 length, u64 *address);
u32 nv_rs_rmapi_os_kernel_map_register(u32 gpu_id, u64 offset, u64 length, u64 *address);
u32 nv_rs_rmapi_os_kernel_map_video(u32 gpu_id, u64 offset, u64 length, u64 *address);
u32 nv_rs_rmapi_os_kernel_video_phys(u32 gpu_id, u64 offset, u64 length, u64 *phys_out);
u32 nv_rs_rmapi_os_kernel_read_u64(u64 token, u64 offset, u64 *val_out);
u32 nv_rs_rmapi_os_kernel_read_u64_status(u32 gpu_id, u64 token, u64 offset, u64 *val_out);
u32 nv_rs_rmapi_os_kernel_read_u32_status(u32 gpu_id, u64 token, u64 offset, u32 *val_out);
void nv_rs_rmapi_os_kernel_unmap_io(u64 address);
void nv_rs_rmapi_os_kernel_unmap_video(u64 address);
void *nv_rs_rmapi_os_kernel_address(u64 token);
u32 nv_rs_rmapi_os_kernel_write(u32 gpu_id, u64 token, u64 offset, const u8 *bytes, size_t length);
void nv_rs_rmapi_os_sleep_us(u32 us);
u32 nv_rs_rmapi_os_kernel_read(u32 gpu_id, u64 token, u64 offset, u8 *bytes, size_t length);
u32 nv_rs_rmapi_os_kernel_cmpxchg_u64(u32 gpu_id, u64 token, u64 offset,
                                      u64 expected, u64 desired, u64 *prev_out);
u32 nv_rs_rmapi_os_kernel_cmpxchg_u32(u32 gpu_id, u64 token, u64 offset,
                                      u32 expected, u32 desired, u32 *prev_out);
u32 nv_rs_rmapi_os_mem_check_atomic(u32 gpu_id, u64 token, u64 offset, u64 length);
u32 nv_rs_rmapi_os_mem_pin_atomic(u32 gpu_id, u64 token, u64 offset, u64 length);
void nv_rs_rmapi_os_mem_unpin_atomic(u64 token);
u32 nv_rs_rmapi_os_page_phys(u64 token, u64 page_index, u64 *phys);
u32 nv_rs_rmapi_os_page_dma(u32 gpu_id, u64 token, u64 page_index, u64 *dma_out);
u32 nv_rs_rmapi_os_pages_dma(u32 gpu_id, u64 token, u64 start_page, u64 count, u64 *dma_out);
u32 nv_rs_rmapi_os_page_dma_batch(u32 gpu_id, u64 token, u64 start_page, u64 count, u64 *dmas_out);
u32 nv_rs_rmapi_os_page_dma_peek_batch(u32 gpu_id, u64 token, u64 start_page, u64 count, u64 *dmas_out);
void nv_rs_rmapi_os_flush_gpu_cache(void);

struct device *nv_rs_rmapi_gpu_device_get(u32 gpu_id)
{
    unsigned long flags;
    struct device *dev = NULL;
    int i;

    spin_lock_irqsave(&nv_rs_rmapi_gpu_dev_lock, flags);
    for (i = 0; i < NV_RS_RMAPI_MAX_GPUS; i++) {
        if (nv_rs_rmapi_gpu_nodes[i].live &&
            nv_rs_rmapi_gpu_nodes[i].gpu_id == gpu_id &&
            nv_rs_rmapi_gpu_nodes[i].dev) {
            dev = get_device(nv_rs_rmapi_gpu_nodes[i].dev);
            break;
        }
    }
    spin_unlock_irqrestore(&nv_rs_rmapi_gpu_dev_lock, flags);
    return dev;
}

static bool nv_rs_rmapi_gpu_device_live(u32 gpu_id, struct device *dev)
{
    unsigned long flags;
    bool live = false;
    int i;

    spin_lock_irqsave(&nv_rs_rmapi_gpu_dev_lock, flags);
    for (i = 0; i < NV_RS_RMAPI_MAX_GPUS; i++) {
        if (nv_rs_rmapi_gpu_nodes[i].live &&
            nv_rs_rmapi_gpu_nodes[i].gpu_id == gpu_id &&
            nv_rs_rmapi_gpu_nodes[i].dev == dev) {
            live = true;
            break;
        }
    }
    spin_unlock_irqrestore(&nv_rs_rmapi_gpu_dev_lock, flags);
    return live;
}

unsigned int nv_rs_rmapi_gpu_dma_bits(u32 gpu_id)
{
    unsigned long flags;
    unsigned int bits = 47;
    int i;

    spin_lock_irqsave(&nv_rs_rmapi_gpu_dev_lock, flags);
    for (i = 0; i < NV_RS_RMAPI_MAX_GPUS; i++) {
        if (nv_rs_rmapi_gpu_nodes[i].live && nv_rs_rmapi_gpu_nodes[i].gpu_id == gpu_id) {
            if (nv_rs_rmapi_gpu_nodes[i].dma_bits)
                bits = nv_rs_rmapi_gpu_nodes[i].dma_bits;
            break;
        }
    }
    spin_unlock_irqrestore(&nv_rs_rmapi_gpu_dev_lock, flags);
    return bits;
}

static void nv_rs_rmapi_gpu_negotiate_dma_width(u32 gpu_id, unsigned int bits, bool use_default)
{
    unsigned long flags;
    struct nv_rs_pci *pci = NULL;
    struct device *dev = NULL;
    unsigned int max_bits = 0;
    int i;

    spin_lock_irqsave(&nv_rs_rmapi_gpu_dev_lock, flags);
    for (i = 0; i < NV_RS_RMAPI_MAX_GPUS; i++) {
        if (nv_rs_rmapi_gpu_nodes[i].live &&
            nv_rs_rmapi_gpu_nodes[i].gpu_id == gpu_id) {
            max_bits = nv_rs_rmapi_gpu_nodes[i].dma_bits;
            dev = nv_rs_rmapi_gpu_nodes[i].dev;
            if (use_default)
                bits = max_bits ? max_bits : 47;
            else if (max_bits && bits > max_bits)
                bits = max_bits;
            if (bits >= 32 && bits <= 64 && dev &&
                dma_get_mask(dev) >= DMA_BIT_MASK(bits)) {
                spin_unlock_irqrestore(&nv_rs_rmapi_gpu_dev_lock, flags);
                return;
            }
            if (nv_rs_rmapi_gpu_nodes[i].owner)
                pci = nv_rs_gpu_owner_pci_get(nv_rs_rmapi_gpu_nodes[i].owner);
            break;
        }
    }
    spin_unlock_irqrestore(&nv_rs_rmapi_gpu_dev_lock, flags);
    if (pci) {
        (void)nv_rs_pci_widen_dma(pci, bits);
        nv_rs_pci_put(pci);
    }
}

/* Raise the device's streaming DMA mask through the PCI adapter's access lock;
 * the leases, their width (`dma_bits`) and the coherent mask stay as they are.
 * The GPU's probe holds a 32-bit lease for its lifetime, so a plain
 * renegotiation fails, and every page above 4 GiB that the DMA API then maps for
 * the GPU is bounced through swiotlb (the GPU's writes never reach the page the
 * CPU reads: libcuda waits forever at context creation). */
void nv_rs_rmapi_gpu_negotiate_dma(u32 gpu_id, unsigned int bits)
{
    nv_rs_rmapi_gpu_negotiate_dma_width(gpu_id, bits, false);
}

static void nv_rs_rmapi_gpu_ensure_default_dma(u32 gpu_id)
{
    nv_rs_rmapi_gpu_negotiate_dma_width(gpu_id, 0, true);
}

bool nv_rs_rmapi_gpu_is_suspend_dma_revoked(u32 gpu_id)
{
    unsigned long flags;
    struct nv_rs_pci *pci = NULL;
    bool revoked = false;
    int i;

    spin_lock_irqsave(&nv_rs_rmapi_gpu_dev_lock, flags);
    for (i = 0; i < NV_RS_RMAPI_MAX_GPUS; i++) {
        if (nv_rs_rmapi_gpu_nodes[i].live &&
            nv_rs_rmapi_gpu_nodes[i].gpu_id == gpu_id) {
            if (nv_rs_rmapi_gpu_nodes[i].owner)
                pci = nv_rs_gpu_owner_pci_get(nv_rs_rmapi_gpu_nodes[i].owner);
            break;
        }
    }
    spin_unlock_irqrestore(&nv_rs_rmapi_gpu_dev_lock, flags);
    if (pci) {
        revoked = nv_rs_pci_is_suspend_dma_revoked(pci);
        nv_rs_pci_put(pci);
    }
    return revoked;
}

/* The pages the encoded addresses of a per-device DMA map occupy: one 8-byte address per page, so one page of the
 * budget per 512 pages of range, plus the fixed `struct nv_rs_rmapi_dma_map` header every map carries - the charge
 * must cover what `struct_size(dm, encoded, count)` actually allocates, or a map whose encoded array sits just under
 * a page boundary passes with one page of headroom and allocates more than one. This is what every mapping needs,
 * per-page and whole-allocation alike; the record is admitted with it (nv_rs_alloc_reg_reserve_map), so an admitted
 * record can always be mapped on its first GPU, and a map on a further GPU goes through nv_rs_alloc_reg_charge_map.
 *
 * The one exception is a lookup of a record admitted before its first map was charged: charge_map takes the
 * record's reservation over, so the charge is one per record and one per further GPU, never per lookup. */
static u64 nv_rs_rmapi_dma_array_pages(u64 count)
{
    size_t bytes = struct_size((struct nv_rs_rmapi_dma_map *)NULL, encoded, count);

    return bytes / PAGE_SIZE + (bytes % PAGE_SIZE ? 1 : 0);
}

/* The pages the scatterlist of a whole-allocation map occupies: one entry per page (sizeof(struct scatterlist) = 32 B
 * on x86_64, so one budget page per 128 pages of range). A map of more than one page builds one, so its cost is
 * reserved with the record (nv_rs_rmapi_dma_map_pages). */
static u64 nv_rs_rmapi_dma_sg_pages(u64 count)
{
    const u64 pages_per_sg_page = PAGE_SIZE / sizeof(struct scatterlist);

    return count / pages_per_sg_page + (count % pages_per_sg_page ? 1 : 0);
}

/* What a record's first map costs: the encoded addresses every mapping needs, plus the scatterlist the
 * whole-allocation path allocates for a range of more than one page. Both are admitted with the record
 * (nv_rs_alloc_reg_reserve_map) and taken over by its first map (nv_rs_alloc_reg_charge_map), so an admitted record can
 * still map the original's way - one scatterlist over the whole range. Charging the scatterlist opportunistically
 * would let a budget near its ceiling fall back to per-page mappings, and those lose the DMA adjacency a display span
 * requires (sysmem_contiguous_dma in src/nvidia/kernel/gsp_route.rs checks consecutive addresses): on an IOMMU only a
 * scatterlist mapping of the whole range is placed contiguously. The allocation is therefore refused at admission, not
 * degraded at mapping time. */
static u64 nv_rs_rmapi_dma_map_pages(u64 count)
{
    return nv_rs_rmapi_dma_array_pages(count) + (count < 2 ? 0 : nv_rs_rmapi_dma_sg_pages(count));
}

/* Gives a record back the part of a map charge it had reserved for that map, with the lock the ledger is
 * serialised by, which the destroy paths do not hold. The record is named by its token, so a record that is gone
 * cannot pass its reservation on to a new record that inherited its address. */
static void nv_rs_rmapi_return_map_charge(u64 token, u64 pages, bool user_pinned)
{
    if (!pages || !token)
        return;
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    nv_rs_alloc_reg_return_map_charge(token, pages, user_pinned);
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
}

/* Frees an empty map and returns its charge, all with the ledger's lock held, storage first and charge after it: the
 * order nv_rs_rmapi_alloc_destroy() keeps for a record's pages. A refund issued while the encoded-address array is
 * still allocated would let a concurrent admission - or the same record's next map - spend headroom the array still
 * occupies, and the registry removal that made the map unfindable must not be observable apart from the refund either.
 * Nothing was mapped, so the array is all that is freed and the caller drops the device reference. The map is not
 * usable afterwards. */
static void nv_rs_rmapi_dma_map_free_locked(struct nv_rs_rmapi_dma_map *dm)
{
    u64 charge = dm->charge;
    u64 reserved = dm->reserved;
    u64 index_charge = dm->sorted_mapped_charge + dm->mapped_pfn_charge;
    u64 alloc_token = dm->alloc_token;
    bool user_pinned = dm->user_pinned;

    WARN_ON_ONCE(dm->sg_mapped || dm->contiguous);
    kvfree(dm->mapped_pfn_ranks ? dm->mapped_pfn_ranks : dm->mapped_pfn_bits);
    kvfree(dm->sorted_mapped_pfns);
    dm->sorted_mapped_pfns = NULL;
    dm->sorted_mapped_count = 0;
    dm->sorted_mapped_charge = 0;
    kvfree(dm);
    nv_rs_alloc_reg_uncharge_extra((charge - reserved) + index_charge, user_pinned);
    nv_rs_alloc_reg_return_map_charge(alloc_token, reserved, user_pinned);
}

/* Drops the charge a removed record handed back, with the lock the destroy paths do not hold, once its pages are
 * pooled or freed (nv_rs_rmapi_alloc_destroy). */
static void nv_rs_rmapi_release_charge(u64 charge, bool user_pinned)
{
    if (!charge)
        return;
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    nv_rs_alloc_reg_release_charge(charge, user_pinned);
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
}

/* Returns a detached charge (nv_rs_alloc_reg_charge_extra) with the lock the ledger is serialised by, which the
 * destroy paths below do not hold. */
static void nv_rs_rmapi_uncharge_extra(u64 pages, bool user_pinned)
{
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    nv_rs_alloc_reg_uncharge_extra(pages, user_pinned);
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
}

static void nv_rs_rmapi_alloc_destroy(struct nv_rs_rmapi_alloc *alloc, u64 charge);

static enum dma_data_direction nv_rs_rmapi_alloc_dma_dir(const struct nv_rs_rmapi_alloc *alloc)
{
    if (alloc->user_pinned && !alloc->writable)
        return DMA_TO_DEVICE;
    return DMA_BIDIRECTIONAL;
}

/* Returns true iff `dm` holds at least one streaming DMA mapping that `dma_unmap_*` will tear down. */
static bool nv_rs_rmapi_dma_map_has_mappings(const struct nv_rs_rmapi_dma_map *dm)
{
    if (!dm || dm->coherent)
        return false;
    if (dm->sg_mapped)
        return true;
    if (dm->map_bytes || dm->contiguous)
        return dm->count > 0 && dm->encoded[0] != 0;
    return dm->mapped_pages_count > 0;
}

/* Tears down the hardware/IOMMU streaming DMA mappings of `dm` without freeing `dm->sgt`,
 * `dm->sorted_mapped_pfns`, or `dm` itself so concurrent overlap checks under
 * `nv_rs_rmapi_alloc_lock` can safely inspect `dm` while it is published on
 * `nv_rs_rmapi_pending_unmap_list`. */
static void nv_rs_rmapi_dma_map_unmap_hw(struct nv_rs_rmapi_dma_map *dm,
                                         unsigned long unmap_attrs)
{
    if (!dm || dm->coherent)
        return;
    if (dm->sg_mapped) {
        dma_unmap_sgtable(dm->dev, &dm->sgt, dm->dir, unmap_attrs);
    } else if (dm->map_bytes) {
        if (dm->count && dm->encoded[0]) {
            dma_unmap_page_attrs(dm->dev, (dma_addr_t)(dm->encoded[0] - 1),
                                 (size_t)dm->map_bytes, dm->dir,
                                 unmap_attrs);
        }
    } else if (dm->contiguous) {
        if (dm->count > 0 && dm->encoded[0]) {
            dma_unmap_page_attrs(dm->dev, (dma_addr_t)(dm->encoded[0] - 1),
                                 dm->count << PAGE_SHIFT, dm->dir,
                                 unmap_attrs);
        }
    } else {
        u64 i;
        for (i = 0; i < dm->count; i++) {
            if (dm->encoded[i]) {
                dma_unmap_page_attrs(dm->dev, (dma_addr_t)(dm->encoded[i] - 1),
                                     PAGE_SIZE, dm->dir, unmap_attrs);
            }
        }
    }
}

/* Releases storage, device reference, and budget charge of an already-unmapped `dm` that is
 * neither in `DmaMapLedger` nor on `nv_rs_rmapi_pending_unmap_list`. Called unlocked. */
static void nv_rs_rmapi_dma_map_free_unmapped(struct nv_rs_rmapi_dma_map *dm)
{
    u64 charge, reserved, index_charge, alloc_token;
    bool user_pinned;

    if (!dm->coherent && dm->sg_mapped)
        sg_free_table(&dm->sgt);
    charge = dm->charge;
    reserved = dm->reserved;
    index_charge = dm->sorted_mapped_charge + dm->mapped_pfn_charge;
    user_pinned = dm->user_pinned;
    alloc_token = dm->alloc_token;
    put_device(dm->dev);
    kvfree(dm->mapped_pfn_ranks ? dm->mapped_pfn_ranks : dm->mapped_pfn_bits);
    kvfree(dm->sorted_mapped_pfns);
    dm->sorted_mapped_pfns = NULL;
    dm->sorted_mapped_count = 0;
    dm->sorted_mapped_charge = 0;
    kvfree(dm);
    /* The refund comes after the storage is gone: releasing the lock first (nv_rs_rmapi_uncharge_extra takes it) lets
     * a lookup on another GPU spend that headroom while the array that occupies it is still allocated. What the record
     * had reserved for this map goes back to the record instead of the budget, so a record that outlives the map does
     * not have to find that headroom again for its next attempt. */
    nv_rs_rmapi_uncharge_extra((charge - reserved) + index_charge, user_pinned);
    nv_rs_rmapi_return_map_charge(alloc_token, reserved, user_pinned);
}

/* Wakes waiters blocked on `nv_rs_rmapi_pending_unmap_wq` and, when any concurrent caller
 * observed `NV_RS_STATUS_BUSY_RETRY` from an in-flight pending DMA unmap, kicks the deferred
 * RM event worker to retry Xid notifications, semaphore waiters and mem-mapper ops. */
static void nv_rs_rmapi_pending_unmap_wake(bool kick_events)
{
    wake_up_all(&nv_rs_rmapi_pending_unmap_wq);
#ifndef NV_RS_PCI_TEST_EDU
    if (kick_events && !smp_load_acquire(&nv_rs_rmapi_events_stopping) && nv_rs_rmapi_state)
        nv_rs_rmapi_engine_events_later();
#else
    (void)kick_events;
#endif
}

/* Unmaps and frees a detached `dm` belonging to live `alloc`, publishing `dm` on
 * `nv_rs_rmapi_pending_unmap_list` across the unlocked `dma_unmap_*` so aliasing CPU accesses
 * and DMA admissions observe the in-flight unmap only for the pages actually mapped by `dm`.
 * Called with `nv_rs_rmapi_alloc_lock` held; always returns with `nv_rs_rmapi_alloc_lock`
 * released and `dm`'s `dev` reference dropped. */
static void nv_rs_rmapi_dma_map_unmap_pending_unlock(struct nv_rs_rmapi_alloc *alloc,
                                                     struct nv_rs_rmapi_dma_map *dm,
                                                     unsigned long unmap_attrs)
{
    bool has_map = nv_rs_rmapi_dma_map_has_mappings(dm);
    bool retained;

    if (!has_map) {
        struct device *dev = dm->dev;

        nv_rs_rmapi_dma_map_free_locked(dm);
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        put_device(dev);
        return;
    }
    retained = alloc && nv_rs_alloc_reg_retain_ptr(alloc);
    if (retained) {
        u64 charge = 0;
        bool destroy;
        bool kick_events = false;

        dm->pending_owner_alloc = alloc;
        list_add(&dm->pending_unmap_node, &nv_rs_rmapi_pending_unmap_list);
        nv_rs_rmapi_total_pending_dma_unmaps++;
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        nv_rs_rmapi_dma_map_unmap_hw(dm, unmap_attrs);
        mutex_lock(&nv_rs_rmapi_alloc_lock);
        list_del_init(&dm->pending_unmap_node);
        dm->pending_owner_alloc = NULL;
        if (nv_rs_rmapi_total_pending_dma_unmaps > 0)
            nv_rs_rmapi_total_pending_dma_unmaps--;
        if (nv_rs_rmapi_pending_unmap_had_busy) {
            nv_rs_rmapi_pending_unmap_had_busy = false;
            kick_events = true;
        }
        destroy = nv_rs_alloc_reg_put_ptr(alloc, &charge);
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        nv_rs_rmapi_pending_unmap_wake(kick_events);
        nv_rs_rmapi_dma_map_free_unmapped(dm);
        if (destroy)
            nv_rs_rmapi_alloc_destroy(alloc, charge);
    } else {
        /* Refcount saturated: keep `nv_rs_rmapi_alloc_lock` held during unmap so `alloc->pages`
         * cannot be freed and no concurrent alias access can race the unmap. */
        nv_rs_rmapi_dma_map_unmap_hw(dm, unmap_attrs);
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        nv_rs_rmapi_dma_map_free_unmapped(dm);
    }
}

/* NV_DMA_MAX_SEGMENT_SIZE (620.73.04 nv-linux.h:1059) */
#define NV_RS_DMA_MAX_SEGMENT_SIZE 0x80000000u

/* nv_dma_map_scatterlist (620.73.04 nv-dma.c:356-399): every page of the allocation in one scatterlist
 * (NV_ALLOC_DMA_SUBMAP_SCATTERLIST, nv-linux.h:1060-1068), mapped with one dma_map_sg, and each page's DMA address
 * read back from the DMA segments, which the mapping may have merged (nv_load_dma_map_scatterlist, nv-dma.c:327-354).
 * Behind an IOMMU the allocation gets one IOVA range instead of one per page. False leaves nothing mapped and the
 * caller maps page by page. Called with nv_rs_rmapi_alloc_lock held, on a record nobody else can see yet. */
static bool nv_rs_rmapi_dma_map_whole(struct nv_rs_rmapi_dma_map *dm, struct page **pages)
{
    struct scatterlist *sg;
    unsigned int i;
    u64 off, page = 0;

    /* nv_dma_map_pages (nv-dma.c:486-559) maps a single page without a scatterlist */
    if (dm->count < 2 || dm->count > UINT_MAX)
        return false;
    if (sg_alloc_table_from_pages_segment(&dm->sgt, pages, (unsigned int)dm->count, 0,
                                          (unsigned long)dm->count << PAGE_SHIFT,
                                          NV_RS_DMA_MAX_SEGMENT_SIZE, GFP_KERNEL))
        return false;
    if (dma_map_sgtable(dm->dev, &dm->sgt, dm->dir, 0)) {
        sg_free_table(&dm->sgt);
        return false;
    }
    if (dm->sgt.nents == 1 && (u64)sg_dma_len(dm->sgt.sgl) >= (dm->count << PAGE_SHIFT)) {
        dm->sg_mapped = true;
        pr_debug("nvidia_rs: DMA map of %llu pages: %u CPU segments, 1 DMA segment\n",
                 dm->count, dm->sgt.orig_nents);
        return true;
    }
    for_each_sgtable_dma_sg(&dm->sgt, sg, i) {
        for (off = 0; off < sg_dma_len(sg) && page < dm->count; off += PAGE_SIZE)
            dm->encoded[page++] = (u64)sg_dma_address(sg) + off + 1;
    }
    if (page != dm->count) {
        /* page-aligned segments cover every page; a table that does not is never used */
        dma_unmap_sgtable(dm->dev, &dm->sgt, dm->dir, DMA_ATTR_SKIP_CPU_SYNC);
        sg_free_table(&dm->sgt);
        memset(dm->encoded, 0, dm->count * sizeof(dm->encoded[0]));
        return false;
    }
    dm->sg_mapped = true;
    pr_debug("nvidia_rs: DMA map of %llu pages: %u CPU segments, %u DMA segments\n",
             dm->count, dm->sgt.orig_nents, dm->sgt.nents);
    return true;
}

static inline bool nv_rs_rmapi_dma_single_sg_base(const struct nv_rs_rmapi_dma_map *dm, u64 *base_out)
{
    if (!dm->sg_mapped || dm->sgt.nents != 1)
        return false;
    *base_out = (u64)sg_dma_address(dm->sgt.sgl);
    return true;
}

static struct nv_rs_rmapi_dma_map *nv_rs_rmapi_dma_map_alloc(u64 count)
{
    struct nv_rs_rmapi_dma_map *dm = kvmalloc(struct_size(dm, encoded, count), GFP_KERNEL_ACCOUNT);

    if (dm)
        memset(dm, 0, sizeof(*dm));
    return dm;
}

/* Discards an unpublished whole-allocation scatterlist mapping without CPU sync so a
 * non-contiguous allocation can fall back to mapping only the requested page(s).
 * Called under `nv_rs_rmapi_alloc_lock` before `dm` is inserted into `DmaMapLedger`. */
static void nv_rs_rmapi_dma_unmap_whole_discard(struct nv_rs_rmapi_dma_map *dm)
{
    if (!dm->sg_mapped)
        return;
    dma_unmap_sgtable(dm->dev, &dm->sgt, dm->dir, DMA_ATTR_SKIP_CPU_SYNC);
    sg_free_table(&dm->sgt);
    memset(&dm->sgt, 0, sizeof(dm->sgt));
    memset(dm->encoded, 0, dm->count * sizeof(dm->encoded[0]));
    dm->sg_mapped = false;
    dm->needs_sync = false;
}

/* Unmaps all DMA maps belonging to `alloc` during final release (`nv_rs_rmapi_alloc_destroy`).
 * Each popped DMA map that holds streaming mappings is published on `nv_rs_rmapi_pending_unmap_list`
 * across its unlocked `dma_unmap_*` call so live physical-page aliases observe the in-flight
 * unmap ONLY for pages actually mapped by that DMA map (pages without DMA entries do not block).
 * `alloc->pages` and `dm->encoded[]` remain valid until after `dm` is unlinked here. */
static void nv_rs_rmapi_alloc_unmap_dma(struct nv_rs_rmapi_alloc *alloc)
{
    struct nv_rs_rmapi_dma_map *dm;

    mutex_lock(&nv_rs_rmapi_alloc_lock);
    for (;;) {
        bool publish;

        dm = nv_rs_dma_reg_pop_for_alloc(alloc);
        if (!dm)
            break;
        publish = nv_rs_rmapi_dma_map_has_mappings(dm);
        if (publish) {
            dm->pending_owner_alloc = alloc;
            list_add(&dm->pending_unmap_node, &nv_rs_rmapi_pending_unmap_list);
            nv_rs_rmapi_total_pending_dma_unmaps++;
        }
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        if (publish) {
            bool kick_events = false;

            nv_rs_rmapi_dma_map_unmap_hw(dm, 0);
            mutex_lock(&nv_rs_rmapi_alloc_lock);
            list_del_init(&dm->pending_unmap_node);
            dm->pending_owner_alloc = NULL;
            if (nv_rs_rmapi_total_pending_dma_unmaps > 0)
                nv_rs_rmapi_total_pending_dma_unmaps--;
            if (nv_rs_rmapi_pending_unmap_had_busy) {
                nv_rs_rmapi_pending_unmap_had_busy = false;
                kick_events = true;
            }
            mutex_unlock(&nv_rs_rmapi_alloc_lock);
            nv_rs_rmapi_pending_unmap_wake(kick_events);
        }
        nv_rs_rmapi_dma_map_free_unmapped(dm);
        mutex_lock(&nv_rs_rmapi_alloc_lock);
    }
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
}

static bool nv_rs_rmapi_has_pending_unmap_for_dev_locked(struct device *dev)
{
    struct nv_rs_rmapi_dma_map *dm;

    list_for_each_entry(dm, &nv_rs_rmapi_pending_unmap_list, pending_unmap_node) {
        if (dm->dev == dev)
            return true;
    }
    return false;
}

/* Unmap all retained per-GPU DMA records for `dev` before its PCI driver
 * tears down the device's DMA context on removal. Retains the allocation by
 * token whether or not its RM object has already marked it `freed` so final
 * teardown (`nv_rs_rmapi_alloc_destroy`) cannot free/pool pages while an
 * unlocked SWIOTLB-bounced `dma_unmap_*` copies back into them, publishes
 * each active `dm` on `nv_rs_rmapi_pending_unmap_list` so bare CPU atomic CAS,
 * kernel reads/writes, and DMA admission wait only on pages actually mapped by `dm`,
 * and waits until no detached `dm` belonging to `dev` remains in flight on
 * `nv_rs_rmapi_pending_unmap_list` before returning. */
static void nv_rs_rmapi_allocs_unmap_dev(struct device *dev)
{
    struct nv_rs_rmapi_dma_map *dm;
    if (!dev)
        return;
    for (;;) {
        struct nv_rs_rmapi_alloc *alloc = NULL;
        bool has_map = false;
        bool publish = false;

        mutex_lock(&nv_rs_rmapi_alloc_lock);
        dm = nv_rs_dma_reg_pop_for_dev(dev);
        if (dm) {
            has_map = nv_rs_rmapi_dma_map_has_mappings(dm);
            alloc = nv_rs_alloc_reg_retain_any(dm->alloc_token);
            publish = alloc && has_map;
            if (publish) {
                dm->pending_owner_alloc = alloc;
                list_add(&dm->pending_unmap_node, &nv_rs_rmapi_pending_unmap_list);
                nv_rs_rmapi_total_pending_dma_unmaps++;
            }
            /* When retention fails (final release already removed the allocation slot and
             * `nv_rs_rmapi_alloc_destroy` is about to drain), keep `nv_rs_rmapi_alloc_lock`
             * held through `nv_rs_rmapi_dma_map_unmap_hw` so teardown cannot free/pool pages
             * and concurrent DMA admissions cannot race the streaming unmap. */
            if (!has_map || alloc)
                mutex_unlock(&nv_rs_rmapi_alloc_lock);
        } else if (nv_rs_rmapi_has_pending_unmap_for_dev_locked(dev)) {
            DEFINE_WAIT(wait);

            prepare_to_wait(&nv_rs_rmapi_pending_unmap_wq, &wait, TASK_UNINTERRUPTIBLE);
            mutex_unlock(&nv_rs_rmapi_alloc_lock);
            schedule();
            finish_wait(&nv_rs_rmapi_pending_unmap_wq, &wait);
            continue;
        } else {
            mutex_unlock(&nv_rs_rmapi_alloc_lock);
            break;
        }
        if (has_map)
            nv_rs_rmapi_dma_map_unmap_hw(dm, 0);
        if (has_map && !alloc)
            mutex_unlock(&nv_rs_rmapi_alloc_lock);
        if (publish || alloc) {
            u64 charge = 0;
            bool destroy = false;
            bool kick_events = false;

            mutex_lock(&nv_rs_rmapi_alloc_lock);
            if (publish) {
                list_del_init(&dm->pending_unmap_node);
                dm->pending_owner_alloc = NULL;
                if (nv_rs_rmapi_total_pending_dma_unmaps > 0)
                    nv_rs_rmapi_total_pending_dma_unmaps--;
                if (nv_rs_rmapi_pending_unmap_had_busy) {
                    nv_rs_rmapi_pending_unmap_had_busy = false;
                    kick_events = true;
                }
            }
            if (alloc)
                destroy = nv_rs_alloc_reg_put_ptr(alloc, &charge);
            mutex_unlock(&nv_rs_rmapi_alloc_lock);
            if (publish)
                nv_rs_rmapi_pending_unmap_wake(kick_events);
            nv_rs_rmapi_dma_map_free_unmapped(dm);
            if (destroy)
                nv_rs_rmapi_alloc_destroy(alloc, charge);
        } else {
            nv_rs_rmapi_dma_map_free_unmapped(dm);
        }
    }
}

static struct nv_rs_rmapi_alloc *nv_rs_rmapi_alloc_find(u64 token)
{
    return nv_rs_alloc_reg_find(token);
}

/* The kernel mapping of an allocation of this node is the page's own linear address for one page, as
 * nv_alloc_kernel_mapping returns at->page_table[pageIndex].virt_addr for it (580.178.04 nv.c:3730-3737), and a vmap
 * otherwise. Pinned user pages are always vmapped, as the original vmaps user memory of any size (isUserAllocatedMem,
 * nv.c:3722-3732): their kernel mapping carries the record's cache type, not the linear map's attribute. */
static bool nv_rs_rmapi_kernel_is_vmap(const struct nv_rs_rmapi_alloc *alloc)
{
    return alloc->count > 1 || alloc->user_pinned;
}

static void nv_rs_rmapi_alloc_unmap(struct nv_rs_rmapi_alloc *alloc)
{
    if (!alloc->coherent_cpu && alloc->kernel && nv_rs_rmapi_kernel_is_vmap(alloc))
        vunmap(alloc->kernel);
    if (!alloc->coherent_cpu)
        alloc->kernel = NULL;
}

static void nv_rs_rmapi_put_sources(struct nv_rs_rmapi_alloc **sources, u64 count);

/* Releases DMA maps, kernel mapping, OS page references, and the record itself
 * after Rust's AllocLedger has dropped its final reference. */
/* Drops one use of a shared-file extent's charge (nv_rs_rmapi_pin_charge). */
static void nv_rs_rmapi_shared_release(int extent);

/* Releases `count` split order-0 pages in batches via `release_pages()`, avoiding `count`
 * individual `__free_page()` pcp-list round-trips while keeping order-0 `split_page` layout. */
static void nv_rs_rmapi_free_page_array(struct page **pages, u64 count)
{
    u64 index = 0;

    while (index < count) {
        int chunk = (int)min_t(u64, count - index, 4096ULL);

        release_pages(&pages[index], chunk);
        index += (u64)chunk;
    }
}

/* `charge` is what the record held of the budget (nv_rs_alloc_reg_put_ptr, nv_rs_alloc_reg_mark_freed_and_put,
 * nv_rs_alloc_reg_pop_any). It is released last, after the pages it paid for are pooled or freed: the record leaves
 * the registry before its pages are back, and a page that is in neither the budget nor the pool would let an
 * admission pass the ceiling (AllocLedger::release_charge). */
static void nv_rs_rmapi_alloc_destroy(struct nv_rs_rmapi_alloc *alloc, u64 charge)
{
    u64 sorted_charge = 0;
    bool user_pinned = alloc->user_pinned;

    if (alloc->atomic_pin_count > 0) {
        mutex_lock(&nv_rs_rmapi_alloc_lock);
        if (alloc->atomic_pin_count > 0) {
            if (nv_rs_rmapi_total_atomic_pins >= alloc->atomic_pin_count)
                nv_rs_rmapi_total_atomic_pins -= alloc->atomic_pin_count;
            else
                nv_rs_rmapi_total_atomic_pins = 0;
            alloc->atomic_pin_count = 0;
        }
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
    }

    if (alloc->external_dma) {
        struct nv_rs_ext_release_work *rel = alloc->external_rel_work;

        sorted_charge = alloc->sorted_pfns_charge;
        alloc->external_rel_work = NULL;
        kvfree(alloc->external_dma_addrs);
        alloc->external_dma_addrs = NULL;
        kvfree(alloc->sorted_pfns);
        alloc->sorted_pfns = NULL;
        alloc->sorted_pfn_count = 0;
        alloc->sorted_pfns_charge = 0;
        kvfree(alloc);
        /* No pages of its own: the charge the imported mapping represents is the last thing to go. */
        nv_rs_rmapi_release_charge(charge, user_pinned);
        if (sorted_charge)
            nv_rs_rmapi_uncharge_extra(sorted_charge, user_pinned);
        if (rel) {
            if (nv_rs_ext_release_wq)
                queue_work(nv_rs_ext_release_wq, &rel->work);
            else
                nv_rs_ext_release_work_fn(&rel->work);
        }
        return;
    }
    nv_rs_rmapi_alloc_unmap_dma(alloc);
    /* Read the PFN-index charge only after all DMA maps are unpublished so a concurrent
     * DMA overlap check can no longer lazily build `sorted_pfns` and charge the budget. */
    sorted_charge = alloc->sorted_pfns_charge;
    nv_rs_rmapi_alloc_unmap(alloc);
    if (alloc->coherent_cpu) {
        dma_free_coherent(alloc->coherent_dev, alloc->coherent_bytes,
                          alloc->coherent_cpu, alloc->coherent_dma);
        put_device(alloc->coherent_dev);
        alloc->coherent_cpu = NULL;
        alloc->coherent_dev = NULL;
        alloc->kernel = NULL;
    } else if (alloc->kms_pages) {
        u64 index;
        for (index = 0; index < alloc->count; index++) {
            if (alloc->pages[index])
                put_page(alloc->pages[index]);
        }
    } else if (user_pinned) {
        unpin_user_pages_dirty_lock(alloc->pages, alloc->count, alloc->writable);
        /* Only now may the allocations the range was pinned through restore write-back, pool or free their pages.
         * They are never pinned records themselves, so this does not recurse further. */
        nv_rs_rmapi_put_sources(alloc->sources, alloc->source_count);
        nv_rs_rmapi_shared_release(alloc->extent);
    } else if (alloc->kernel_uc && !alloc->contiguous &&
               alloc->count >= (1ULL << NV_RS_PAT_MIN_ORDER) && nv_rs_pat_pool_enabled()) {
        u64 leftover = nv_rs_pat_pool_push_pages(alloc->pages, alloc->count);
        if (leftover > 0) {
            if (!nv_rs_sysmem_may_release(alloc->pages, leftover, true)) {
                pr_warn_ratelimited("nvidia_rs: leaking %llu pages whose cached attribute could not be restored\n",
                                    leftover);
            } else {
                int retain_mb = READ_ONCE(system_memory_pool_retain_mb);
                if (retain_mb != 0)
                    nv_rs_sysmem_pool_push_pages(alloc->pages, leftover, retain_mb);
                else
                    nv_rs_rmapi_free_page_array(alloc->pages, leftover);
            }
        }
    } else if (!nv_rs_sysmem_may_release(alloc->pages, alloc->count, alloc->kernel_uc)) {
        /* nv_free_system_pages restores write-back first (580.178.04 nv-vm.c:619-620). Pages that may still be
         * uncached are leaked: never pooled, never handed back to the page allocator. */
        pr_warn_ratelimited("nvidia_rs: leaking %llu pages whose cached attribute could not be restored\n",
                            alloc->count);
    } else {
        int retain_mb = READ_ONCE(system_memory_pool_retain_mb);
        if (retain_mb != 0) {
            nv_rs_sysmem_pool_push_pages(alloc->pages, alloc->count, retain_mb);
        } else {
            nv_rs_rmapi_free_page_array(alloc->pages, alloc->count);
        }
    }
    kvfree(alloc->sorted_pfns);
    alloc->sorted_pfns = NULL;
    alloc->sorted_pfn_count = 0;
    alloc->sorted_pfns_charge = 0;
    kvfree(alloc);
    /* The charge goes last: while the pages above were being pooled or freed it was still counted, so a teardown
     * beside an admission cannot leave a page in neither the budget nor the pool. */
    nv_rs_rmapi_release_charge(charge, user_pinned);
    if (sorted_charge)
        nv_rs_rmapi_uncharge_extra(sorted_charge, user_pinned);
}

static void nv_rs_rmapi_alloc_put(struct nv_rs_rmapi_alloc *alloc)
{
    u64 charge = 0;
    bool destroy;
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    destroy = nv_rs_alloc_reg_put_ptr(alloc, &charge);
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    if (destroy)
        nv_rs_rmapi_alloc_destroy(alloc, charge);
}

/* NV_PIN_USER_PAGES (580.178.04 nv-mm.h:53-59): pin_user_pages lost its vmas argument in 6.5. */
#if defined(NV_RS_PIN_USER_PAGES_HAS_VMAS)
#define nv_rs_pin_user_pages(start, nr_pages, gup_flags, pages) \
    pin_user_pages(start, nr_pages, gup_flags, pages, NULL)
#else
#define nv_rs_pin_user_pages pin_user_pages
#endif

/* Drops the uses a pinned record holds of the allocations its range was pinned through (nv_rs_rmapi_pin_retain) and
 * frees the list. */
static void nv_rs_rmapi_put_sources(struct nv_rs_rmapi_alloc **sources, u64 count)
{
    while (count)
        nv_rs_rmapi_alloc_put(sources[--count]);
    kvfree(sources);
}

/* The allocation of this node a user area maps: nv_rs_rmapi_mmap sets vm_private_data, as the original sets
 * NV_VMA_PRIVATE(vma) = at (580.178.04 nv-mmap.c:706). NULL for any other area. */
static struct nv_rs_rmapi_alloc *nv_rs_rmapi_area_alloc(const struct vm_area_struct *vma)
{
    return vma->vm_ops == &nv_rs_rmapi_vm_operations ? vma->vm_private_data : NULL;
}

/* The NV_MEMORY_* type nv_rs_rmapi_mmap gives the user mappings of `alloc`: its cache type, write-combined (2) or
 * uncached (1), when the kernel mapping of its pages was made uncached; cached (0) otherwise. */
static u32 nv_rs_rmapi_user_cache(const struct nv_rs_rmapi_alloc *alloc)
{
    if (!alloc->kernel_uc)
        return 0;
    return alloc->cache == 2 ? 2 : 1;
}

/* The areas of [start, end) of `mm`, under the mmap lock the range was pinned under: they are the areas the pages were
 * pinned through, and each area this node mapped holds its file, whose mapping context holds the allocation.
 * `uncached` / `write_combined`: the bytes of the range inside uncached / write-combined user mappings of this node
 * (nv_rs_rmapi_user_cache), summed over every area. `set`: NULL when no area maps an allocation of this node; else room
 * for 2 * NV_RS_PINNED_SOURCES_MAX entries whose first `source_count` are the allocations a record pinned through these
 * areas holds, each once (nv_rs_pinned_sources_add; the second half keeps the allocations seen). An allocation counts
 * once however many of its areas the range covers (a mapping split by mprotect, a second mmap next to it), and a
 * mapping of pinned user pages counts for the allocations that record holds, so a record never holds another record
 * and teardown never recurses past one level. Returns 0, NV_RS_STATUS_INSUFFICIENT_RESOURCES when the range lies in
 * mappings of more than NV_RS_PINNED_SOURCES_MAX allocations or would hold more, or NV_RS_STATUS_NO_MEMORY. */
static u32 nv_rs_rmapi_pin_scan(struct mm_struct *mm, unsigned long start, unsigned long end, u64 *uncached,
                                u64 *write_combined, void ***set, u64 *source_count)
{
    struct vm_area_struct *vma;
    u64 owner_count = 0;
    u32 status = 0;

    *uncached = 0;
    *write_combined = 0;
    *set = NULL;
    *source_count = 0;
    vma = find_vma(mm, start);
    if (vma && vma->vm_start <= start && vma->vm_end >= end && !nv_rs_rmapi_area_alloc(vma))
        return 0;
    for (; vma && vma->vm_start < end; vma = find_vma(mm, vma->vm_end)) {
        struct nv_rs_rmapi_alloc *owner = nv_rs_rmapi_area_alloc(vma);
        u32 type;
        if (!owner)
            continue;
        /* the areas do not overlap, so neither sum exceeds the length of the range */
        type = nv_rs_rmapi_user_cache(owner);
        if (type == 2)
            *write_combined += nv_rs_pinned_area_bytes(start, end, vma->vm_start, vma->vm_end);
        else if (type == 1)
            *uncached += nv_rs_pinned_area_bytes(start, end, vma->vm_start, vma->vm_end);
        if (status)
            continue;
        if (!*set) {
            *set = kvcalloc(2 * NV_RS_PINNED_SOURCES_MAX, sizeof(**set), GFP_KERNEL);
            if (!*set) {
                status = NV_RS_STATUS_NO_MEMORY;
                continue;
            }
        }
        if (!nv_rs_pinned_sources_add(*set + NV_RS_PINNED_SOURCES_MAX, &owner_count, *set, source_count,
                                      NV_RS_PINNED_SOURCES_MAX, owner,
                                      owner->user_pinned ? (void *const *)owner->sources : (void *const *)&owner,
                                      owner->user_pinned ? owner->source_count : 1))
            status = NV_RS_STATUS_INSUFFICIENT_RESOURCES;
    }
    return status;
}

/* Takes one use of each of the `count` allocations nv_rs_rmapi_pin_scan gathered in `set`, into `sources` (room for
 * `count`), under the same mmap lock, whose areas keep them alive until then. Returns how many it took; fewer than
 * `count` only if a use count is saturated. */
static u64 nv_rs_rmapi_pin_retain(void *const *set, struct nv_rs_rmapi_alloc **sources, u64 count)
{
    u64 taken;

    mutex_lock(&nv_rs_rmapi_alloc_lock);
    for (taken = 0; taken < count && nv_rs_alloc_reg_retain_ptr(set[taken]); taken++)
        sources[taken] = set[taken];
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    return taken;
}

/* Charged shared-file extents: one charge per (inode, page range), held until the last registration covering it
 * is released.
 *
 * Several processes pinning one shared file map the same physical pages: vLLM's Host KV opens its /dev/shm pool in
 * every TP worker and registers the whole mapping in each of them. The first registration of an extent is charged
 * against the host-pin budget through the ordinary admission check; later registrations of the same extent ride on
 * that charge, because they pin pages that are already pinned and paid for, and are charged only the page array each
 * of them allocates (nv_rs_rmapi_page_array_pages), so the budget bounds the memory they hold as well. The extent's
 * charge stays live until the last record covering it is destroyed; each riding record's own charge returns with the
 * record, so no record returns budget it did not consume.
 *
 * Only an exact (inode, pgoff_start, pgoff_end) match rides on an existing charge. Overlapping but different ranges
 * of one file are charged separately: over-charging is safe, under-charging is not.
 *
 * A range that needs a new extent while the table is full is refused with NV_ERR_INSUFFICIENT_RESOURCES rather than
 * charged in full and left without a slot: charged in full, the same range would be charged a second time later,
 * when a slot has freed and a registration of it takes that slot, while its first charge is still live. The table is
 * bounded so that no client can make the driver hold unbounded state; NV_RS_RMAPI_SHARED_MAX live extents is far
 * beyond the few dozen shared mappings a client such as vLLM registers. The cap can be lowered through the
 * shared_extent_max parameter, which is how the refusal above is exercised on a test host. */
#define NV_RS_RMAPI_SHARED_INITIAL 64
#define NV_RS_RMAPI_SHARED_MAX 4096
/* The cap in force, as a parameter rather than a constant so that a test host can reach it: writing 8 to
 * /sys/module/nvidia_rs/parameters/shared_extent_max (or insmod nvidia_rs.ko shared_extent_max=8) refuses every new
 * extent once eight are live. It only ever lowers the cap, never raises it, and extents that are already live are
 * left alone - shrinking the table under them would strand their charges. */
static int nv_rs_rmapi_shared_max = NV_RS_RMAPI_SHARED_MAX;

/* The parameter is written under nv_rs_rmapi_alloc_lock, the lock that covers the cap check and the publication of a
 * new extent (nv_rs_rmapi_pin_charge). Serialised against both, a lowered cap cannot be overtaken by a registration
 * that was admitted under the old one: the admission and the publication are one critical section, so no extent is
 * published above a cap that a write has already returned from setting. The table itself is never shrunk, so live
 * extents above the new cap are left alone. */
static int nv_rs_rmapi_shared_max_set(const char *val, const struct kernel_param *kp)
{
    int max = 0;
    int rc = kstrtoint(val, 0, &max);

    if (rc)
        return rc;
    /* Clamped rather than refused, as the module parameter always was for an out-of-range value. */
    if (max < 1)
        max = 1;
    if (max > NV_RS_RMAPI_SHARED_MAX)
        max = NV_RS_RMAPI_SHARED_MAX;
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    WRITE_ONCE(*(int *)kp->arg, max);
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    return 0;
}

static const struct kernel_param_ops nv_rs_rmapi_shared_max_ops = {
    .set = nv_rs_rmapi_shared_max_set,
    .get = param_get_int,
};

module_param_cb(shared_extent_max, &nv_rs_rmapi_shared_max_ops, &nv_rs_rmapi_shared_max, 0644);
MODULE_PARM_DESC(shared_extent_max, "Maximum number of charged shared-file extents, 1..4096 (default 4096)");
static struct nv_rs_rmapi_shared_extent {
    struct inode *inode;
    u64 start; /* first file page of the range, inclusive */
    u64 end;   /* last file page of the range, exclusive */
    u64 pages; /* pages charged when the extent was created */
    u64 users; /* live records covering this extent */
} *nv_rs_rmapi_shared_extents;
static int nv_rs_rmapi_shared_cap;

/* The cap the table is grown to and checked against, read every time so that a lowered parameter takes effect at
 * once. Called with nv_rs_rmapi_alloc_lock held, as its callers are, and written under the same lock
 * (nv_rs_rmapi_shared_max_set): a write is serialised with the check and the publication that follow it. */
static int nv_rs_rmapi_shared_cap_max(void)
{
    int cap = READ_ONCE(nv_rs_rmapi_shared_max);

    if (cap < 1)
        return 1;
    if (cap > NV_RS_RMAPI_SHARED_MAX)
        return NV_RS_RMAPI_SHARED_MAX;
    return cap;
}

/* Doubles the table, up to the cap, when it has no free slot. A client can hold dozens of small shared mappings
 * besides the one large pool that matters (vLLM opens many before it registers its KV pool), so a fixed table runs
 * out exactly when the pool needs its charge. Called with nv_rs_rmapi_alloc_lock held; `false` at the cap or when the
 * allocation fails, and nv_rs_rmapi_pin_charge() then refuses the range instead of charging it. */
static bool nv_rs_rmapi_shared_grow(void)
{
    struct nv_rs_rmapi_shared_extent *grown;
    int max = nv_rs_rmapi_shared_cap_max();
    int cap;

    if (nv_rs_rmapi_shared_cap >= max)
        return false;
    cap = nv_rs_rmapi_shared_cap ? nv_rs_rmapi_shared_cap * 2 : NV_RS_RMAPI_SHARED_INITIAL;
    if (cap > max)
        cap = max;
    grown = kvzalloc(array_size((size_t)cap, sizeof(*grown)), GFP_KERNEL_ACCOUNT);
    if (!grown)
        return false;
    if (nv_rs_rmapi_shared_extents) {
        memcpy(grown, nv_rs_rmapi_shared_extents,
               array_size((size_t)nv_rs_rmapi_shared_cap, sizeof(*grown)));
        kvfree(nv_rs_rmapi_shared_extents);
    }
    nv_rs_rmapi_shared_extents = grown;
    nv_rs_rmapi_shared_cap = cap;
    return true;
}

/* Frees the table with the rest of the driver's storage. */
static void nv_rs_rmapi_shared_release_storage(void)
{
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    kvfree(nv_rs_rmapi_shared_extents);
    nv_rs_rmapi_shared_extents = NULL;
    nv_rs_rmapi_shared_cap = 0;
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
}

/* Describes [start, end) as one shared file range. Called with mmap_read_lock held, which also keeps the VMAs and
 * their files alive, so the answer cannot go stale before the pin that follows it. `false` when any page is outside a
 * MAP_SHARED mapping of a regular file, when an area is one this node mapped, or when the areas do not all belong to
 * one inode. */
static bool nv_rs_rmapi_shared_range(struct mm_struct *mm, unsigned long start, unsigned long end,
                                     struct inode **inode, u64 *pgoff_start, u64 *pgoff_end)
{
    struct vm_area_struct *vma;
    struct inode *first = NULL;
    unsigned long cursor = start;
    u64 pages = 0;

    for (vma = find_vma(mm, start); vma && cursor < end; vma = find_vma(mm, vma->vm_end)) {
        /* VM_MAYSHARE rather than VM_SHARED: the kernel clears VM_SHARED on a MAP_SHARED mapping of a read-only file
         * (VmFlags "ms" without "sh", measured on 7.0.0-44), though such a mapping shares the file's pages as a
         * writable one does. A MAP_PRIVATE mapping has neither flag. */
        if (vma->vm_start > cursor || !(vma->vm_flags & VM_MAYSHARE) || !vma->vm_file)
            return false;
        /* An area of this node's system memory (nv_rs_rmapi_mmap, recognised as nv_rs_rmapi_area_alloc does), and any
         * other mapping of a device node, is not a file extent: its pages depend on the open, not on the inode. Two
         * opens of the control node can map different allocations at the same page offset (tests/vm/rmapi_user_test.c
         * maps two of them at 0 and at 4096), so an (inode, pgoff range) key would let the second registration ride on
         * the charge of the first while pinning unrelated pages. Such ranges are charged in full. */
        if (vma->vm_ops == &nv_rs_rmapi_vm_operations ||
            !S_ISREG(file_inode(vma->vm_file)->i_mode))
            return false;
        if (!first) {
            first = file_inode(vma->vm_file);
            *pgoff_start = vma->vm_pgoff + (u64)((cursor - vma->vm_start) >> PAGE_SHIFT);
        } else if (file_inode(vma->vm_file) != first) {
            return false;
        }
        pages += (u64)((min(vma->vm_end, end) - cursor) >> PAGE_SHIFT);
        cursor = min(vma->vm_end, end);
        if (cursor >= end)
            break;
    }
    if (!first || cursor < end)
        return false;
    *inode = first;
    *pgoff_end = *pgoff_start + pages;
    return true;
}

/* The pages the page array of a registration of `count` pages occupies: one pointer per page, so one page of the
 * budget per 512 pages of range with 4 KiB pages and 64-bit pointers (PAGE_SIZE / sizeof(struct page *)).
 *
 * A registration that rides on a shared extent's charge is charged this, so the host-pin budget also bounds the
 * kernel memory such records hold: charge and array are one page of budget per page of array, so the arrays of all
 * riding records can take at most the whole budget in array bytes (216 GiB on a 247 GiB host), shared with the
 * pinned pages. Charging every registration its full page range instead - what a range that rides replaces -
 * bounded them 512 times tighter, at one array page per 512 pages of budget (432 MiB there), but that is exactly
 * what refused the second registration of a pool that fits, which is the bug this fixes.
 *
 * A registration that charged nothing would allocate an array (196 MiB for a 98 GiB range) for every process that
 * maps and registers the same file, with nothing counted against any ceiling at all. Every registration covering a
 * shared extent is charged its own array, the first one included: the extent's charge pays for the pages, the array
 * is memory that exists per record. */
static u64 nv_rs_rmapi_page_array_pages(u64 count)
{
    const u64 pages_per_array_page = PAGE_SIZE / sizeof(struct page *);

    return count / pages_per_array_page + (count % pages_per_array_page ? 1 : 0);
}

/* Charges a pin of `count` pages covering [start, end). Called with mmap_read_lock held, before the pages are pinned.
 * Sets `*charge` to what the record itself must carry (the full count for a private range, the pages of its own page
 * array for a registration of a shared extent, whose pages the extent's charge holds) and `*extent` to the extent
 * slot or -1. Returns a status: NO_MEMORY when the admission check
 * refuses the charge or the table cannot grow, INSUFFICIENT_RESOURCES when the range needs a new extent and the
 * table is full.
 *
 * The admission reserves the charge (nv_rs_alloc_reg_reserve), it does not only check it: the pages are pinned after
 * this returns, with nv_rs_rmapi_alloc_lock released, and the record takes the reservation over when it is inserted.
 * The caller returns the reservation on every path that does not insert a record. */
static inline u64 nv_rs_u64_sum2(u64 a, u64 b)
{
    return a <= U64_MAX - b ? a + b : 0;
}

static inline u64 nv_rs_u64_sum3(u64 a, u64 b, u64 c)
{
    u64 ab = nv_rs_u64_sum2(a, b);
    return ab && ab <= U64_MAX - c ? ab + c : 0;
}

static u32 nv_rs_rmapi_pin_charge(struct mm_struct *mm, unsigned long start, unsigned long end, u64 count,
                                  u64 *charge, int *extent, u64 *trim_need)
{
    struct inode *inode = NULL;
    u64 pgoff_start = 0, pgoff_end = 0;
    u64 array, map_array;
    int slot, i, live;
    bool ok, shared;

    *extent = -1;
    *charge = count;
    if (trim_need)
        *trim_need = 0;
    /* What the record's first DMA map costs is admitted with the record, so an admitted record can always be mapped
     * the original's way (nv_rs_rmapi_dma_map_pages). */
    map_array = nv_rs_rmapi_dma_map_pages(count);
    shared = nv_rs_rmapi_shared_range(mm, start, end, &inode, &pgoff_start, &pgoff_end);

    mutex_lock(&nv_rs_rmapi_alloc_lock);
    if (shared) {
        for (;;) {
            slot = -1;
            live = 0;
            for (i = 0; i < nv_rs_rmapi_shared_cap; i++) {
                if (!nv_rs_rmapi_shared_extents[i].users) {
                    if (slot < 0)
                        slot = i;
                    continue;
                }
                live++;
                if (nv_rs_rmapi_shared_extents[i].inode == inode &&
                    nv_rs_rmapi_shared_extents[i].start == pgoff_start &&
                    nv_rs_rmapi_shared_extents[i].end == pgoff_end) {
                    /* The pages are pinned and charged already; the record is charged the page array it is about to
                     * allocate (nv_rs_rmapi_page_array_pages), the one thing this registration does consume. The
                     * charge rides on the record, not on the extent: it returns when the record is destroyed,
                     * whoever else is left. */
                    array = nv_rs_rmapi_page_array_pages(count);
                    if (!nv_rs_alloc_reg_reserve(array, true, false, nv_rs_rmapi_total_pool_pages(),
                                                 nv_rs_rmapi_total_max_pages(),
                                                 nv_rs_rmapi_memory_max_pages())) {
                        mutex_unlock(&nv_rs_rmapi_alloc_lock);
                        if (trim_need)
                            *trim_need = nv_rs_u64_sum2(array, map_array);
                        return NV_RS_STATUS_NO_MEMORY;
                    }
                    if (!nv_rs_alloc_reg_reserve_map(map_array, true, nv_rs_rmapi_total_pool_pages(),
                                                     nv_rs_rmapi_total_max_pages(),
                                                     nv_rs_rmapi_memory_max_pages())) {
                        nv_rs_alloc_reg_unreserve(array, true);
                        mutex_unlock(&nv_rs_rmapi_alloc_lock);
                        if (trim_need)
                            *trim_need = nv_rs_u64_sum2(array, map_array);
                        return NV_RS_STATUS_NO_MEMORY;
                    }
                    nv_rs_rmapi_shared_extents[i].users++;
                    *charge = array;
                    *extent = i;
                    mutex_unlock(&nv_rs_rmapi_alloc_lock);
                    return 0;
                }
            }
            /* At the cap: refuse (nv_rs_rmapi_shared_extents' comment). Counted on the live extents, not
             * on the allocated table, so that lowering shared_extent_max applies at once (the table is
             * never shrunk) and an existing extent still rides however full the table is. */
            if (live >= nv_rs_rmapi_shared_cap_max()) {
                mutex_unlock(&nv_rs_rmapi_alloc_lock);
                return NV_RS_STATUS_INSUFFICIENT_RESOURCES;
            }
            if (slot >= 0)
                break;
            if (!nv_rs_rmapi_shared_grow()) {
                mutex_unlock(&nv_rs_rmapi_alloc_lock);
                return NV_RS_STATUS_NO_MEMORY;
            }
        }
        /* The record is charged the page array it is about to allocate, exactly as a rider is: the extent's charge
         * covers the pages, so a range admitted up to the ceiling would otherwise add its array above it. */
        array = nv_rs_rmapi_page_array_pages(count);
        if (!nv_rs_alloc_reg_reserve(array, true, false, nv_rs_rmapi_total_pool_pages(),
                                     nv_rs_rmapi_total_max_pages(),
                                     nv_rs_rmapi_memory_max_pages())) {
            mutex_unlock(&nv_rs_rmapi_alloc_lock);
            if (trim_need)
                *trim_need = nv_rs_u64_sum3(array, map_array, count);
            return NV_RS_STATUS_NO_MEMORY;
        }
        if (!nv_rs_alloc_reg_reserve_map(map_array, true, nv_rs_rmapi_total_pool_pages(),
                                         nv_rs_rmapi_total_max_pages(),
                                         nv_rs_rmapi_memory_max_pages())) {
            nv_rs_alloc_reg_unreserve(array, true);
            mutex_unlock(&nv_rs_rmapi_alloc_lock);
            if (trim_need)
                *trim_need = nv_rs_u64_sum3(array, map_array, count);
            return NV_RS_STATUS_NO_MEMORY;
        }
        ok = nv_rs_alloc_reg_charge_shared(count, nv_rs_rmapi_total_pool_pages(),
                                           nv_rs_rmapi_total_max_pages(),
                                           nv_rs_rmapi_memory_max_pages());
        if (!ok) {
            nv_rs_alloc_reg_unreserve(array, true);
            nv_rs_alloc_reg_unreserve_map(map_array, true);
            mutex_unlock(&nv_rs_rmapi_alloc_lock);
            if (trim_need)
                *trim_need = nv_rs_u64_sum3(array, map_array, count);
            return NV_RS_STATUS_NO_MEMORY;
        }
        nv_rs_rmapi_shared_extents[slot].inode = inode;
        nv_rs_rmapi_shared_extents[slot].start = pgoff_start;
        nv_rs_rmapi_shared_extents[slot].end = pgoff_end;
        nv_rs_rmapi_shared_extents[slot].pages = count;
        nv_rs_rmapi_shared_extents[slot].users = 1;
        *charge = array;
        *extent = slot;
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        return 0;
    }
    ok = nv_rs_alloc_reg_reserve(count, true, false, nv_rs_rmapi_total_pool_pages(),
                                 nv_rs_rmapi_total_max_pages(),
                                 nv_rs_rmapi_memory_max_pages());
    if (ok && !nv_rs_alloc_reg_reserve_map(map_array, true, nv_rs_rmapi_total_pool_pages(),
                                           nv_rs_rmapi_total_max_pages(),
                                           nv_rs_rmapi_memory_max_pages())) {
        /* The pages were admitted, their map array was not: give the pages back and take neither. */
        nv_rs_alloc_reg_unreserve(count, true);
        ok = false;
    }
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    if (!ok && trim_need)
        *trim_need = nv_rs_u64_sum2(count, map_array);
    return ok ? 0 : NV_RS_STATUS_NO_MEMORY;
}

/* Returns a reservation its attempt did not use (nv_rs_alloc_reg_reserve): the ledger is serialised by
 * nv_rs_rmapi_alloc_lock, which the failing paths below no longer hold. */
static void nv_rs_rmapi_unreserve(u64 count, bool user_pinned)
{
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    nv_rs_alloc_reg_unreserve(count, user_pinned);
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
}

/* The same for a record's admission, which also reserved the encoded addresses of its first DMA map. */
static void nv_rs_rmapi_unreserve_record(u64 count, u64 charge, bool user_pinned)
{
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    nv_rs_alloc_reg_unreserve(charge, user_pinned);
    nv_rs_alloc_reg_unreserve_map(nv_rs_rmapi_dma_map_pages(count), user_pinned);
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
}

/* Drops one use of a shared extent and releases its charge with the last one. */
static void nv_rs_rmapi_shared_release(int extent)
{
    u64 pages;

    if (extent < 0 || extent >= nv_rs_rmapi_shared_cap)
        return;
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    if (nv_rs_rmapi_shared_extents[extent].users && !--nv_rs_rmapi_shared_extents[extent].users) {
        pages = nv_rs_rmapi_shared_extents[extent].pages;
        nv_rs_rmapi_shared_extents[extent].inode = NULL;
        nv_rs_rmapi_shared_extents[extent].start = 0;
        nv_rs_rmapi_shared_extents[extent].end = 0;
        nv_rs_rmapi_shared_extents[extent].pages = 0;
        nv_rs_alloc_reg_uncharge_shared(pages);
    }
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
}

/* Pins `count` user-space 4 KiB pages starting at `address` for class 0x71
 * (NV01_MEMORY_SYSTEM_OS_DESCRIPTOR) so UVM/GPU page tables can reference their physical
 * addresses directly.
 *
 * As os_lock_user_pages (580.178.04 os-mlock.c:216-309) the pages are pinned under the mmap lock, and a range that
 * cannot be pinned is refused with NV_ERR_INVALID_ADDRESS. The original looks at nothing else and maps every pinned
 * range uncached (nv_register_user_pages, nv.c:3390): write-back pages get uncached mappings, and once the
 * allocation a range was pinned through is freed (nv_free_system_pages restores write-back, nv-vm.c:619-620;
 * 620.73.04 hands freed pages to its pool, nv-vm.c:962-963) the pinned record maps pages that are write-back again
 * or belong to another allocation. Here:
 * - a range that lies wholly in uncached user mappings of this node's allocations whose kernel mapping was made
 *   uncached gets uncached kernel and user mappings; one that lies wholly in write-combined user mappings of them gets
 *   write-combined kernel (vmap) and user mappings, the type of the user mappings it was pinned through; any other
 *   range cached ones (PinnedRangeCache). The pages' attribute in the linear map stays their allocation's (UC- for
 *   both types, as the original's nv_set_memory_type makes it, nv-vm.c:583-584);
 * - a range that lies partly in such mappings and partly in other memory, or in both uncached and write-combined
 *   ones, is refused with NV_ERR_INVALID_ADDRESS: no one mapping type fits all its pages;
 * - the record holds every allocation of this node it was pinned through until it is destroyed, so none restores
 *   write-back, pools or frees its pages first. It holds each of them once, however many areas of the range map it
 *   and through however many mappings of pinned records, and takes one use of each; a range that lies in user
 *   mappings of more than NV_RS_PINNED_SOURCES_MAX allocations, or would hold more, is refused with
 *   NV_ERR_INSUFFICIENT_RESOURCES (0x1a; the original has no such list, so no such refusal). A range of a MAP_SHARED
 *   file that needs a new charge extent while the extent table is full is refused with the same status (see
 *   nv_rs_rmapi_shared_extents). A registration of a shared extent, riding or not, is charged the page array it
 *   allocates and refused with NV_ERR_NO_MEMORY when that charge does not fit the host-pin budget, so the arrays of
 *   those records cannot grow past the budget either. A record's per-device DMA map is charged the same way when it
 *   is created: what it costs was admitted with the record (nv_rs_rmapi_dma_map_pages), so an admitted
 *   record can always be mapped, and a map on a further GPU is charged on its own (nv_rs_alloc_reg_charge_map). */
u32 nv_rs_rmapi_os_lock_user_pages(u64 address, u64 count, bool writable, u64 *token)
{
    struct nv_rs_rmapi_alloc *alloc;
    struct nv_rs_rmapi_alloc **sources = NULL;
    void **set = NULL;
    struct mm_struct *mm = current->mm;
    unsigned long start = (unsigned long)address, end;
    u64 pinned = 0, uncached = 0, write_combined = 0, source_count = 0, taken = 0;
    u64 charge = 0;
    int extent = -1;
    u64 tok = 0;
    u32 cache = NV_RS_PINNED_RANGE_REFUSED, status = NV_RS_STATUS_INVALID_ADDRESS;
    bool ok;
    unsigned int gup_flags = writable ? FOLL_WRITE : 0;

#ifdef lockdep_assert_not_held
    lockdep_assert_not_held(&nv_rs_rmapi_lock);
#endif
#ifdef FOLL_LONGTERM
    /* Match stock 580.178.04 os-mlock.c: long-term GPU DMA pins must migrate out of CMA/movable zones. */
    gup_flags |= FOLL_LONGTERM;
#endif

    if (!count || !token || !mm || (address & (PAGE_SIZE - 1)))
        return NV_RS_STATUS_INVALID_ARGUMENT;
    end = start + (unsigned long)(count << PAGE_SHIFT);

    /* One mmap read lock covers the classification, the charge and the pin, so another thread cannot replace the
     * mapping between them (a private remap must not inherit a sharedFile exemption). The charge comes first: the
     * page array is 8 bytes per page (196 MiB for a 98 GiB range), and a range the host-pin budget refuses must not
     * allocate and zero it first - a riding registration is charged that array for the same reason
     * (nv_rs_rmapi_pin_charge). On a budget refusal with idle pool pages, drop mmap_read_lock, reclaim once, and
     * re-acquire mmap_read_lock so the VMA range and shared extent table are revalidated atomically with the retry. */
    {
        int attempt;

        for (attempt = 0;; attempt++) {
            u64 trim_need = 0;

            mmap_read_lock(mm);
            status = nv_rs_rmapi_pin_charge(mm, start, end, count, &charge, &extent, &trim_need);
            if (!status)
                break;
            mmap_read_unlock(mm);
            if (attempt || status != NV_RS_STATUS_NO_MEMORY || !trim_need ||
                !nv_rs_rmapi_pool_fit_fresh(trim_need, true))
                return status;
        }
    }
    alloc = kvmalloc(struct_size(alloc, pages, count), GFP_KERNEL_ACCOUNT);
    if (!alloc) {
        mmap_read_unlock(mm);
        nv_rs_rmapi_shared_release(extent);
        nv_rs_rmapi_unreserve_record(count, charge, true);
        return NV_RS_STATUS_NO_MEMORY;
    }
    memset(alloc, 0, sizeof(*alloc));
    alloc->extent = -1;
    /* The admission above answered with its own status; from here the range is only usable once every page is
     * pinned, so back to the "cannot pin" status the cleanup below returns: a pin that stops early must neither
     * register the pages it did pin nor the NULL entries after them. */
    status = NV_RS_STATUS_INVALID_ADDRESS;
    {
        unsigned long chunk_cap = 0x80000UL;
        while (pinned < count) {
            u64 remain = count - pinned;
            unsigned long chunk = remain > chunk_cap ? chunk_cap : (unsigned long)remain;
            long got = nv_rs_pin_user_pages((unsigned long)(address + (pinned << PAGE_SHIFT)),
                                            chunk, gup_flags, &alloc->pages[pinned]);
            if (got == -ENOMEM && chunk > 1024) {
                chunk_cap = chunk >> 1;
                continue;
            }
            if (got <= 0)
                break;
            pinned += (u64)got;
        }
    }
    if (pinned == count) {
        /* every page is mapped, so [start, end) is a valid user range */
        status = nv_rs_rmapi_pin_scan(mm, start, end, &uncached, &write_combined, &set, &source_count);
        cache = nv_rs_pinned_range_cache(count << PAGE_SHIFT, uncached, write_combined);
        if (cache == NV_RS_PINNED_RANGE_REFUSED)
            status = NV_RS_STATUS_INVALID_ADDRESS;
        if (!status && source_count) {
            sources = kvmalloc_array(source_count, sizeof(*sources), GFP_KERNEL_ACCOUNT);
            if (!sources)
                status = NV_RS_STATUS_NO_MEMORY;
            else if ((taken = nv_rs_rmapi_pin_retain(set, sources, source_count)) != source_count)
                status = NV_RS_STATUS_INVALID_ADDRESS;
        }
    }
    mmap_read_unlock(mm);
    kvfree(set);
    if (status) {
        if (pinned > 0)
            unpin_user_pages(alloc->pages, pinned);
        nv_rs_rmapi_put_sources(sources, taken);
        nv_rs_rmapi_shared_release(extent);
        /* Free the array before the reservation returns: the headroom it refunds must not be spendable while the
         * array still occupies it (CodeRabbit on #566, round 11). */
        kvfree(alloc);
        nv_rs_rmapi_unreserve_record(count, charge, true);
        return status;
    }

    alloc->count = count;
    alloc->cache = cache;
    /* uncached or write-combined: every page lies in user mappings of that type (nv_rs_rmapi_user_cache) */
    alloc->kernel_uc = cache != 0;
    alloc->user_pinned = true;
    alloc->writable = writable;
    alloc->sources = sources;
    alloc->source_count = source_count;
    alloc->extent = extent;
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    ok = nv_rs_alloc_reg_insert(alloc, count, charge, nv_rs_rmapi_dma_map_pages(count), true, &tok);
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    if (!ok) {
        unpin_user_pages(alloc->pages, count);
        nv_rs_rmapi_put_sources(sources, source_count);
        nv_rs_rmapi_shared_release(extent);
        /* Free the array before the reservation returns, as in the pin-failure path above. */
        kvfree(alloc);
        nv_rs_rmapi_unreserve_record(count, charge, true);
        return NV_RS_STATUS_NO_MEMORY;
    }
    alloc->token = tok;
    *token = tok;
    return 0;
}

void nv_rs_rmapi_os_unlock_user_pages(u64 token)
{
    void *ptr = NULL;
    u64 charge = 0;
    bool destroy;
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    destroy = nv_rs_alloc_reg_mark_freed_and_put(token, &ptr, &charge);
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    if (destroy && ptr)
        nv_rs_rmapi_alloc_destroy(ptr, charge);
}

#ifndef NV_RS_PCI_TEST_EDU
extern u32 nv_rs_rmapi_reg_ext_user_pages(u32 client, u32 device, u32 handle,
                                          u32 gpu_id, u64 token, u64 bytes);

/*
 * Wraps an already-DMA-mapped scatterlist (e.g. an imported PRIME DMA-BUF from
 * `nvidia_rs_drm.ko`) in an RM `0x0071` (`NV01_MEMORY_SYSTEM_OS_DESCRIPTOR`)
 * `UserPages` handle so `0x00003d05` / `0x00003d06` (`EXPORT_OBJECT_TO_FD` /
 * `IMPORT_OBJECT_FROM_FD`) share its backing and pin its lifetime until the
 * export FD and all imported RM handles are released.
 *
 * Ownership contract:
 *  - Returns 0: ownership of `(release_fn, release_priv, release_owner)` has
 *    transferred to the RM memory object; `release_fn(release_priv)` followed
 *    by `module_put(release_owner)` will run on `nv_rs_ext_release_wq` when
 *    the last RM reference drops.
 *  - Returns negative errno: caller retains ownership and must release them.
 */
int nv_rs_rmapi_register_external_sgt(u32 client, u32 device, u32 handle,
                                      u32 gpu_id, const struct sg_table *sgt,
                                      u64 size, void (*release_fn)(void *),
                                      void *release_priv,
                                      struct module *release_owner);
int nv_rs_rmapi_register_external_sgt(u32 client, u32 device, u32 handle,
                                      u32 gpu_id, const struct sg_table *sgt,
                                      u64 size, void (*release_fn)(void *),
                                      void *release_priv,
                                      struct module *release_owner)
{
    struct nv_rs_rmapi_alloc *alloc;
    struct nv_rs_ext_release_work *rel_work = NULL;
    struct scatterlist *sg;
    u64 *dma_addrs;
    u64 count, page = 0, pool, tok = 0, dma_limit;
    unsigned int i;
    u32 rm_st;
    bool ok;

    if (!sgt || !sgt->sgl || size == 0 || (size & (PAGE_SIZE - 1)))
        return -EINVAL;
    /* The addresses go into GPU PTEs verbatim: anything past the GPU's DMA
     * width (40 bits on GV11B) would be truncated by the MMU. */
    dma_limit = DMA_BIT_MASK(nv_rs_rmapi_gpu_dma_bits(gpu_id));
    count = size >> PAGE_SHIFT;
    if (count == 0 || count > (u64)UINT_MAX)
        return -EINVAL;

    {
        int attempt;

        for (attempt = 0;; attempt++) {
            mutex_lock(&nv_rs_rmapi_alloc_lock);
            /* Reserved, not only checked: the arrays below are allocated and the record inserted with the lock released.
             * The pool is read here, under this lock: the claim a driver reservation takes on pooled pages and the pop that
             * spends them move in one critical section, so a snapshot taken outside it counts the page in flight neither as
             * pooled nor as the reservation's (AllocLedger::unclaimed_pool). */
            pool = nv_rs_rmapi_total_pool_pages();
            ok = nv_rs_alloc_reg_reserve(count, true, false, pool,
                                         nv_rs_rmapi_total_max_pages(),
                                         nv_rs_rmapi_memory_max_pages());
            mutex_unlock(&nv_rs_rmapi_alloc_lock);
            if (ok)
                break;
            if (attempt || !nv_rs_rmapi_pool_fit_fresh(count, true))
                return -ENOMEM;
        }
    }

    dma_addrs = kvmalloc_array(count, sizeof(*dma_addrs), GFP_KERNEL_ACCOUNT);
    if (!dma_addrs) {
        nv_rs_rmapi_unreserve(count, true);
        return -ENOMEM;
    }

    for_each_sgtable_dma_sg(sgt, sg, i) {
        dma_addr_t addr = sg_dma_address(sg);
        unsigned int len = sg_dma_len(sg);
        u64 off;

        if ((addr & (PAGE_SIZE - 1)) || (len & (PAGE_SIZE - 1)) ||
            (len && ((u64)addr > dma_limit ||
                     (u64)len - 1 > dma_limit - (u64)addr))) {
            kvfree(dma_addrs);
            nv_rs_rmapi_unreserve(count, true);
            return -EINVAL;
        }
        for (off = 0; off < (u64)len; off += PAGE_SIZE) {
            if (page >= count) {
                kvfree(dma_addrs);
                nv_rs_rmapi_unreserve(count, true);
                return -EINVAL;
            }
            dma_addrs[page++] = (u64)addr + off;
        }
    }
    if (page != count) {
        kvfree(dma_addrs);
        nv_rs_rmapi_unreserve(count, true);
        return -EINVAL;
    }

    if (release_fn || release_owner) {
        rel_work = kzalloc(sizeof(*rel_work), GFP_KERNEL);
        if (!rel_work) {
            kvfree(dma_addrs);
            nv_rs_rmapi_unreserve(count, true);
            return -ENOMEM;
        }
        INIT_WORK(&rel_work->work, nv_rs_ext_release_work_fn);
        rel_work->release_fn = release_fn;
        rel_work->release_priv = release_priv;
        rel_work->release_owner = release_owner;
    }

    alloc = kvzalloc(sizeof(*alloc), GFP_KERNEL_ACCOUNT);
    if (!alloc) {
        kfree(rel_work);
        kvfree(dma_addrs);
        nv_rs_rmapi_unreserve(count, true);
        return -ENOMEM;
    }
    alloc->count = count;
    alloc->user_pinned = true;
    alloc->writable = true;
    alloc->external_dma = true;
    alloc->external_gpu_id = gpu_id;
    alloc->external_dma_addrs = dma_addrs;
    alloc->external_rel_work = rel_work;

    mutex_lock(&nv_rs_rmapi_alloc_lock);
    /* Not shared-file backed, so the record carries the full charge the admission check above
     * measured (nv_rs_alloc_reg_insert). */
    /* External DMA: every lookup reads external_dma_addrs[] and no map is ever created for it, so no map charge is
     * reserved with the record. */
    ok = nv_rs_alloc_reg_insert(alloc, count, count, 0, true, &tok);
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    if (!ok) {
        kfree(rel_work);
        kvfree(dma_addrs);
        kvfree(alloc);
        nv_rs_rmapi_unreserve(count, true);
        return -ENOMEM;
    }
    alloc->token = tok;

    nv_rs_rmapi_lock_acquire();
    rm_st = nv_rs_rmapi_reg_ext_user_pages(client, device, handle, gpu_id,
                                           tok, size);
    mutex_unlock(&nv_rs_rmapi_lock);
    if (rm_st != 0) {
        /* Detach release work before destroying so caller retains ownership. */
        mutex_lock(&nv_rs_rmapi_alloc_lock);
        alloc->external_rel_work = NULL;
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        kfree(rel_work);
        nv_rs_rmapi_os_unlock_user_pages(tok);
        return (rm_st == NV_RS_STATUS_NO_MEMORY) ? -ENOMEM : -EINVAL;
    }
    return 0;
}
EXPORT_SYMBOL(nv_rs_rmapi_register_external_sgt);
#endif

/* High-order zeroed page helper: allocates `order` contiguous pages with `__GFP_ZERO`
 * (`clear_huge_page`/`clear_page_erms` fast path) and splits them cleanly without `__GFP_COMP`
 * so `vm_insert_pages` avoids per-page compound folio refcount RMWs. */
static struct page *nv_rs_alloc_zeroed_order(unsigned int order, gfp_t base_gfp)
{
    struct page *head = alloc_pages(base_gfp | __GFP_ZERO, order);

    if (head && order > 0)
        split_page(head, order);
    return head;
}

static void nv_rs_rmapi_unreserve_alloc_parts(u64 page_res, u64 map_pages,
                                              enum nv_rs_pool_kind claim_kind,
                                              u64 *local_claim)
{
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    nv_rs_pool_claim_release_locked(claim_kind, local_claim);
    if (page_res)
        nv_rs_alloc_reg_unreserve(page_res, false);
    if (map_pages)
        nv_rs_alloc_reg_unreserve_map(map_pages, false);
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
}

static void nv_rs_rmapi_unreserve_alloc(u64 count, enum nv_rs_pool_kind claim_kind, u64 *local_claim)
{
    nv_rs_rmapi_unreserve_alloc_parts(count, nv_rs_rmapi_dma_map_pages(count),
                                      claim_kind, local_claim);
}

/* nv_alloc_pages: `count` zeroed 4 KiB pages. Granules other than 4 KiB and contiguous
 * runs of more than one page are not provided. */
u32 nv_rs_rmapi_os_alloc_pages(u64 count, u64 page, bool contiguous, u32 cache, u64 *token)
{
    struct nv_rs_rmapi_alloc *alloc;
    enum nv_rs_pool_kind claim_kind = NV_RS_POOL_NONE;
    u64 local_claim = 0;
    u64 index, pat_pooled = 0;
    u64 pool, map_pages;
    u64 tok = 0;
    bool ok;
    bool trimmed_reuse = false;
    bool trimmed_fresh = false;
    if (!count || cache > 2)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    if (page != PAGE_SIZE)
        return NV_RS_STATUS_NOT_SUPPORTED;
    map_pages = nv_rs_rmapi_dma_map_pages(count);
    for (;;) {
        bool can_reuse = false;
        enum nv_rs_pool_kind match_kind = NV_RS_POOL_NONE;

        mutex_lock(&nv_rs_rmapi_alloc_lock);
        /* Reserved, not only checked: the pages below are allocated with the lock released. The pool is read here,
         * under this lock, for the same reason as the pop and the claim: a snapshot taken outside it can count a page
         * twice or not at all (AllocLedger::unclaimed_pool). */
        pool = nv_rs_rmapi_total_pool_pages();
        /* Only claim pool reuse when this allocation's matching pool (WB vs UC- PAT) has enough
         * unclaimed poppable pages to cover `count`, preventing cross-pool over-admission. */
        if (!(contiguous && count > 1)) {
            if (cache == 0) {
                u64 avail = nv_rs_sysmem_pool_len();
                u64 unclaimed = avail > nv_rs_pool_claims[NV_RS_POOL_WB]
                                    ? avail - nv_rs_pool_claims[NV_RS_POOL_WB]
                                    : 0;
                match_kind = NV_RS_POOL_WB;
                can_reuse = unclaimed >= count;
            } else {
                match_kind = NV_RS_POOL_PAT;
                can_reuse = nv_rs_pat_pool_can_reuse(count, nv_rs_pool_claims[NV_RS_POOL_PAT]);
            }
        }
        {
            u64 claim_before = nv_rs_alloc_reg_pool_claim();
            u64 claim_added = 0;

            ok = nv_rs_alloc_reg_reserve(count, false, can_reuse, pool,
                                         nv_rs_rmapi_total_max_pages(),
                                         nv_rs_rmapi_memory_max_pages());
            if (ok) {
                u64 claim_after = nv_rs_alloc_reg_pool_claim();
                claim_added = claim_after > claim_before ? claim_after - claim_before : 0;
            }
            if (ok && !nv_rs_alloc_reg_reserve_map(map_pages, false, pool,
                                                  nv_rs_rmapi_total_max_pages(),
                                                  nv_rs_rmapi_memory_max_pages())) {
                /* The pages were admitted, their map was not: give the pages back and take neither. */
                nv_rs_alloc_reg_unreserve(count, false);
                if (claim_added)
                    nv_rs_alloc_reg_pool_popped(claim_added);
                ok = false;
            }
            if (ok && can_reuse) {
                claim_kind = match_kind;
                local_claim = count;
                nv_rs_pool_claims[match_kind] += count;
                nv_rs_pool_credit[match_kind] += claim_added;
            }
        }
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        if (ok)
            break;
        /* Nothing else can be over the cap here except the retained pool (a GPU removed from under it, or -1
         * retention that never trims): bring it down far enough to leave the map its room as well, and take the
         * admission once more. When a reuse trim evicts the chunks that enabled reuse and the retry falls back to
         * fresh admission, allow one bounded fresh-allocation trim pass before returning NO_MEMORY. */
        if (can_reuse && !trimmed_reuse && !trimmed_fresh) {
            trimmed_reuse = true;
            if (nv_rs_rmapi_pool_fit_memory_max(count, map_pages, true))
                continue;
        }
        if (trimmed_fresh || !nv_rs_rmapi_pool_fit_memory_max(count, map_pages, false))
            return NV_RS_STATUS_NO_MEMORY;
        trimmed_fresh = true;
    }
    alloc = kvmalloc(struct_size(alloc, pages, count), GFP_KERNEL_ACCOUNT);
    if (!alloc) {
        nv_rs_rmapi_unreserve_alloc(count, claim_kind, &local_claim);
        return NV_RS_STATUS_NO_MEMORY;
    }
    memset(alloc, 0, sizeof(*alloc));
    if (contiguous && count > 1) {
        unsigned int order = get_order(count << PAGE_SHIFT);
        struct page *head;
        u64 total_order_pages;

#if defined(MAX_PAGE_ORDER)
        if (order > MAX_PAGE_ORDER) {
#else
        if (order >= MAX_ORDER) {
#endif
            kvfree(alloc);
            nv_rs_rmapi_unreserve_alloc(count, claim_kind, &local_claim);
            return NV_RS_STATUS_NO_MEMORY;
        }
        head = nv_rs_alloc_zeroed_order(order, GFP_KERNEL);
        if (!head) {
            kvfree(alloc);
            nv_rs_rmapi_unreserve_alloc(count, claim_kind, &local_claim);
            return NV_RS_STATUS_NO_MEMORY;
        }
        total_order_pages = 1ULL << order;
        for (index = 0; index < count; index++)
            alloc->pages[index] = head + index;
        for (; index < total_order_pages; index++)
            __free_page(head + index);
    } else {
        static const unsigned int orders[] = { 9, 8, 7, 6, 5, 4 };
        bool allow_order[ARRAY_SIZE(orders)] = { true, true, true, true, true, true };
        index = 0;
        if (cache == 0 && nv_rs_sysmem_pool_len() > 0) {
            u32 limit = (u32)min_t(u64, count, UINT_MAX);
            index = nv_rs_sysmem_pool_pop_pages(&alloc->pages[0], limit,
                                                claim_kind, &local_claim);
        } else if (cache != 0) {
            pat_pooled = nv_rs_pat_pool_pop_pages(&alloc->pages[0], count,
                                                  claim_kind, &local_claim);
            index = pat_pooled;
        }
        if (local_claim > 0) {
            /* Admission counted pooled pages as reuse, but pop returned fewer pages (e.g.,
             * background scrub took a dirty chunk, clean-first pop left an oversized dirty
             * chunk, or concurrent pop/trim drained the pool). Convert the unpopped shortfall
             * from a pool-reuse claim to a fresh reservation against the current pool total
             * before allocating any fresh pages so `memory_max` can never be exceeded. */
            u64 shortfall = local_claim;
            bool short_ok;

            mutex_lock(&nv_rs_rmapi_alloc_lock);
            nv_rs_pool_claim_release_locked(claim_kind, &local_claim);
            nv_rs_alloc_reg_unreserve(shortfall, false);
            short_ok = nv_rs_alloc_reg_reserve(shortfall, false, false,
                                               nv_rs_rmapi_total_pool_pages(),
                                               nv_rs_rmapi_total_max_pages(),
                                               nv_rs_rmapi_memory_max_pages());
            mutex_unlock(&nv_rs_rmapi_alloc_lock);
            if (!short_ok && nv_rs_rmapi_pool_fit_fresh(shortfall, false)) {
                mutex_lock(&nv_rs_rmapi_alloc_lock);
                short_ok = nv_rs_alloc_reg_reserve(shortfall, false, false,
                                                   nv_rs_rmapi_total_pool_pages(),
                                                   nv_rs_rmapi_total_max_pages(),
                                                   nv_rs_rmapi_memory_max_pages());
                mutex_unlock(&nv_rs_rmapi_alloc_lock);
            }
            if (!short_ok) {
                if (cache == 0) {
                    if (index > 0)
                        nv_rs_rmapi_free_page_array(alloc->pages, index);
                } else if (pat_pooled > 0 &&
                           nv_rs_sysmem_may_release(alloc->pages, pat_pooled, true)) {
                    nv_rs_rmapi_free_page_array(alloc->pages, pat_pooled);
                }
                kvfree(alloc);
                nv_rs_rmapi_unreserve_alloc_parts(count - shortfall, map_pages,
                                                  claim_kind, &local_claim);
                return NV_RS_STATUS_NO_MEMORY;
            }
        }
        while (index < count) {
            u64 remain = count - index;
            bool allocated = false;
            unsigned int oi;
            for (oi = 0; oi < ARRAY_SIZE(orders); oi++) {
                unsigned int ord = orders[oi];
                u64 span = 1ULL << ord;
                if (allow_order[oi] && remain >= span) {
                    struct page *head = nv_rs_alloc_zeroed_order(
                        ord, GFP_KERNEL | __GFP_NORETRY | __GFP_NOWARN);
                    if (head) {
                        u64 k;
                        for (k = 0; k < span; k++)
                            alloc->pages[index + k] = head + k;
                        index += span;
                        allocated = true;
                        break;
                    }
                    allow_order[oi] = false;
                }
            }
            if (allocated)
                continue;
            alloc->pages[index] = alloc_page(GFP_KERNEL | __GFP_ZERO);
            if (!alloc->pages[index]) {
                if (index > pat_pooled)
                    nv_rs_rmapi_free_page_array(&alloc->pages[pat_pooled], index - pat_pooled);
                if (pat_pooled > 0 && nv_rs_sysmem_may_release(alloc->pages, pat_pooled, true))
                    nv_rs_rmapi_free_page_array(alloc->pages, pat_pooled);
                kvfree(alloc);
                nv_rs_rmapi_unreserve_alloc(count, claim_kind, &local_claim);
                return NV_RS_STATUS_NO_MEMORY;
            }
            index++;
        }
    }
    alloc->count = count;
    alloc->cache = cache;
    alloc->writable = true;
    alloc->contiguous = contiguous && count > 1;
    /* Set direct-map UC- attribute on freshly allocated pages only: `pages[0..pat_pooled]`
     * already hold `_PAGE_CACHE_MODE_UC_MINUS` from the PAT pool (matching Stock nv-vm.c:121,1058). */
    if (cache != 0) {
        u64 fresh = count - pat_pooled;
        int pat_rc = fresh > 0 ? nv_rs_sysmem_make_uncached(&alloc->pages[pat_pooled], fresh) : 0;

        if (pat_rc < 0) {
            if (pat_pooled > 0 && nv_rs_sysmem_may_release(alloc->pages, pat_pooled, true))
                nv_rs_rmapi_free_page_array(alloc->pages, pat_pooled);
            pr_warn_ratelimited("nvidia_rs: leaking %llu pages whose cached attribute could not be restored\n",
                                fresh);
            kvfree(alloc);
            nv_rs_rmapi_unreserve_alloc(count, claim_kind, &local_claim);
            return NV_RS_STATUS_NO_MEMORY;
        }
        if (pat_rc == 0) {
            alloc->kernel_uc = true;
        } else {
            /* Fresh tail fell back to WB: restore WB on any PAT-pooled prefix so all pages match. */
            if (pat_pooled > 0 && !nv_rs_sysmem_may_release(alloc->pages, pat_pooled, true)) {
                nv_rs_rmapi_free_page_array(&alloc->pages[pat_pooled], fresh);
                pr_warn_ratelimited("nvidia_rs: leaking %llu PAT-pooled pages whose WB attribute could not be restored\n",
                                    pat_pooled);
                kvfree(alloc);
                nv_rs_rmapi_unreserve_alloc(count, claim_kind, &local_claim);
                return NV_RS_STATUS_NO_MEMORY;
            }
            alloc->kernel_uc = false;
        }
    }
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    ok = nv_rs_alloc_reg_insert(alloc, count, count, nv_rs_rmapi_dma_map_pages(count), false, &tok);
    if (ok)
        nv_rs_pool_claim_release_locked(claim_kind, &local_claim);
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    if (!ok) {
        /* as on free: pages that may still be uncached are leaked */
        if (nv_rs_sysmem_may_release(alloc->pages, count, alloc->kernel_uc))
            nv_rs_rmapi_free_page_array(alloc->pages, count);
        kvfree(alloc);
        nv_rs_rmapi_unreserve_alloc(count, claim_kind, &local_claim);
        return NV_RS_STATUS_NO_MEMORY;
    }
    alloc->token = tok;
    *token = tok;
    return 0;
}

/* nv_free_pages: the RM object is gone; the token names nothing from here on,
 * while remaining in the Rust registry until users == 0 so hot-unplug DMA
 * teardown never misses a record still held by a file mapping context. */
void nv_rs_rmapi_os_free_pages(u64 token)
{
    void *ptr = NULL;
    u64 charge = 0;
    bool destroy;
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    destroy = nv_rs_alloc_reg_mark_freed_and_put(token, &ptr, &charge);
    if (ptr && !destroy)
        nv_rs_rmapi_alloc_unmap(ptr);
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    if (!ptr)
        return;
    if (destroy)
        nv_rs_rmapi_alloc_destroy(ptr, charge);
}

/* The RM User Shared Data buffer of `count` pages (gpuCreateRusdMemory_IMPL), one DMA-coherent range GSP-RM writes
 * and userspace reads through mmap (dma_mmap_coherent), so neither needs a sync. */
u32 nv_rs_rmapi_os_alloc_rusd(u32 gpu_id, u64 count, u64 *token_out, u64 *dma_out)
{
    size_t bytes;
    struct nv_rs_rmapi_alloc *alloc;
    struct nv_rs_rmapi_dma_map *dm;
    struct device *dev;
    void *cpu;
    dma_addr_t dma;
    u64 index, tok = 0, pool, charge = 0;
    bool ok;
    int attempt;

    if (!token_out || !dma_out || !count || count > 16)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    bytes = count << PAGE_SHIFT;
    *token_out = 0;
    *dma_out = 0;
    dev = nv_rs_rmapi_gpu_device_get(gpu_id);
    if (!dev)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    nv_rs_rmapi_gpu_negotiate_dma(gpu_id, 47);

    for (attempt = 0;; attempt++) {
        mutex_lock(&nv_rs_rmapi_alloc_lock);
        pool = nv_rs_rmapi_total_pool_pages();
        ok = nv_rs_alloc_reg_reserve(count, false, false, pool,
                                     nv_rs_rmapi_total_max_pages(),
                                     nv_rs_rmapi_memory_max_pages());
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        if (ok)
            break;
        if (attempt || !nv_rs_rmapi_pool_fit_fresh(count, false)) {
            put_device(dev);
            return NV_RS_STATUS_NO_MEMORY;
        }
    }

    /* Allocate coherent DMA memory so live GSP telemetry writes are immediately
     * visible to userspace mmap readers even when SWIOTLB is active. */
    cpu = dma_alloc_coherent(dev, bytes, &dma, GFP_KERNEL | __GFP_ZERO);
    if (!cpu) {
        nv_rs_rmapi_unreserve(count, false);
        put_device(dev);
        return NV_RS_STATUS_NO_MEMORY;
    }

    alloc = kvzalloc(struct_size(alloc, pages, count), GFP_KERNEL_ACCOUNT);
    if (!alloc) {
        dma_free_coherent(dev, bytes, cpu, dma);
        nv_rs_rmapi_unreserve(count, false);
        put_device(dev);
        return NV_RS_STATUS_NO_MEMORY;
    }
    for (index = 0; index < count; index++) {
        void *pg_va = (u8 *)cpu + (index << PAGE_SHIFT);
        alloc->pages[index] = is_vmalloc_addr(pg_va) ? vmalloc_to_page(pg_va)
                                                     : virt_to_page(pg_va);
    }
    alloc->count = count;
    alloc->cache = 0;
    alloc->kernel = cpu;
    alloc->writable = true;
    alloc->coherent_cpu = cpu;
    alloc->coherent_dma = dma;
    alloc->coherent_dev = get_device(dev);
    alloc->coherent_bytes = bytes;

    dm = kvzalloc(struct_size(dm, encoded, 1), GFP_KERNEL_ACCOUNT);
    if (!dm) {
        dma_free_coherent(dev, bytes, cpu, dma);
        put_device(alloc->coherent_dev);
        kvfree(alloc);
        nv_rs_rmapi_unreserve(count, false);
        put_device(dev);
        return NV_RS_STATUS_NO_MEMORY;
    }

    INIT_LIST_HEAD(&dm->pending_unmap_node);
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    if (!nv_rs_rmapi_gpu_device_live(gpu_id, dev)) {
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        kvfree(dm);
        dma_free_coherent(dev, bytes, cpu, dma);
        put_device(alloc->coherent_dev);
        kvfree(alloc);
        nv_rs_rmapi_unreserve(count, false);
        put_device(dev);
        return NV_RS_STATUS_INVALID_ARGUMENT;
    }
    ok = nv_rs_alloc_reg_insert(alloc, count, count, 0, false, &tok);
    if (ok) {
        dm->dev = dev;
        dm->dir = nv_rs_rmapi_alloc_dma_dir(alloc);
        dm->alloc_token = tok;
        dm->gpu_id = gpu_id;
        dm->count = 1;
        dm->map_bytes = bytes;
        dm->coherent = true;
        dm->encoded[0] = (u64)dma + 1;
        if (nv_rs_dma_reg_insert(alloc, gpu_id, dev, dm, false) != 0) {
            void *dummy = NULL;
            (void)nv_rs_alloc_reg_mark_freed_and_put(tok, &dummy, &charge);
            ok = false;
        }
    }
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    if (!ok) {
        kvfree(dm);
        dma_free_coherent(dev, bytes, cpu, dma);
        put_device(alloc->coherent_dev);
        kvfree(alloc);
        if (charge)
            nv_rs_rmapi_release_charge(charge, false);
        else
            nv_rs_rmapi_unreserve(count, false);
        put_device(dev);
        return NV_RS_STATUS_NO_MEMORY;
    }
    alloc->token = tok;
    *token_out = tok;
    *dma_out = (u64)dma;
    return 0;
}

u32 nv_rs_rmapi_os_retain_pages(u64 token)
{
    void *ptr;

    mutex_lock(&nv_rs_rmapi_alloc_lock);
    ptr = nv_rs_alloc_reg_retain(token);
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    return ptr ? 0 : NV_RS_STATUS_INVALID_ARGUMENT;
}

static void nv_rs_rmapi_abandon_pages_locked(u64 token)
{
    void *alloc = nv_rs_alloc_reg_abandon(token);
    u64 maps = 0;

    /* The allocation's DMA maps leave the registry with it and are kept as they are, device reference included:
     * neither the device's teardown (nv_rs_rmapi_allocs_unmap_dev) nor module exit may unmap them or free their bounce
     * buffers while the GPU may still write through them. */
    while (alloc && nv_rs_dma_reg_pop_for_alloc(alloc))
        maps++;
    if (alloc)
        pr_warn("nvidia_rs: pages a GPU may still write are left allocated and mapped until reboot (token %llx, %llu DMA maps)\n",
                token, maps);
}

void nv_rs_rmapi_os_abandon_pages(u64 token)
{
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    nv_rs_rmapi_abandon_pages_locked(token);
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
}

void nv_rs_rmapi_os_release_retained(u64 token)
{
    void *ptr = NULL;
    u64 charge = 0;
    bool destroy;

    mutex_lock(&nv_rs_rmapi_alloc_lock);
    destroy = nv_rs_alloc_reg_put_token(token, &ptr, &charge);
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    if (destroy && ptr)
        nv_rs_rmapi_alloc_destroy(ptr, charge);
}

/* nv_vmap (580.178.04 nv-vm.c:634-656), which nv_alloc_kernel_mapping asks for a cached mapping only for
 * NV_MEMORY_CACHED (nv.c:3762-3763): PAGE_KERNEL_NOCACHE for pages whose kernel mapping was made uncached, the
 * write-combined allocation's own vmap included (nv_vmap has no write-combined protection). Pinned user pages whose
 * range lies wholly in write-combined user mappings are mapped write-combined instead, the type of those mappings;
 * the original maps every pinned range PAGE_KERNEL_NOCACHE (nv_register_user_pages, nv.c:3390). */
static pgprot_t nv_rs_rmapi_kernel_prot(const struct nv_rs_rmapi_alloc *alloc)
{
#ifdef CONFIG_X86
    if (alloc->kernel_uc)
        return alloc->user_pinned && alloc->cache == 2 ? pgprot_writecombine(PAGE_KERNEL) : PAGE_KERNEL_NOCACHE;
#endif
    return PAGE_KERNEL;
}

/* The kernel mapping nv_alloc_kernel_mapping makes of the whole allocation (nv_rs_rmapi_kernel_is_vmap). Called with
 * nv_rs_rmapi_alloc_lock held. */
static void *nv_rs_rmapi_kernel_map_pages(struct nv_rs_rmapi_alloc *alloc)
{
    if (!nv_rs_rmapi_kernel_is_vmap(alloc))
        return page_address(alloc->pages[0]);
    return vmap(alloc->pages, alloc->count, VM_MAP, nv_rs_rmapi_kernel_prot(alloc));
}

/* nv_alloc_kernel_mapping of the whole allocation: the page's own address for one page,
 * vmap for more and for pinned user pages. */
u32 nv_rs_rmapi_os_kernel_map(u64 token, u64 size)
{
    struct nv_rs_rmapi_alloc *alloc;
    u32 rc = 0;

    mutex_lock(&nv_rs_rmapi_alloc_lock);
    alloc = nv_rs_rmapi_alloc_find(token);
    if (!alloc || alloc->external_dma || size > alloc->count << PAGE_SHIFT) {
        rc = NV_RS_STATUS_INVALID_ARGUMENT;
    } else if (!alloc->kernel) {
        alloc->kernel = nv_rs_rmapi_kernel_map_pages(alloc);
        if (!alloc->kernel)
            rc = NV_RS_STATUS_NO_MEMORY;
    }
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    return rc;
}

/* The kernel mapping of an allocation, NULL before one is made (nv_alloc_kernel_mapping). */
void *nv_rs_rmapi_os_kernel_address(u64 token);
void *nv_rs_rmapi_os_kernel_address(u64 token)
{
    struct nv_rs_rmapi_alloc *alloc;
    void *kernel = NULL;

    mutex_lock(&nv_rs_rmapi_alloc_lock);
    alloc = nv_rs_rmapi_alloc_find(token);
    if (alloc)
        kernel = alloc->kernel;
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    return kernel;
}

#ifdef NV_RS_PCI_TEST_EDU
/* EDU guest test only: how many entries the list of allocations the pinned record `token` holds has (`sources`,
 * nv_rs_rmapi_pin_scan), and in `*of_source` how many of them are the allocation `source`. U64_MAX for a token that
 * is no pinned record. */
u64 nv_rs_rmapi_os_pinned_sources(u64 token, u64 source, u64 *of_source);
u64 nv_rs_rmapi_os_pinned_sources(u64 token, u64 source, u64 *of_source)
{
    struct nv_rs_rmapi_alloc *alloc, *held;
    u64 count = U64_MAX, index;

    *of_source = 0;
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    alloc = nv_rs_rmapi_alloc_find(token);
    held = nv_rs_rmapi_alloc_find(source);
    if (alloc && alloc->user_pinned) {
        count = alloc->source_count;
        for (index = 0; index < count; index++)
            if (held && alloc->sources[index] == held)
                (*of_source)++;
    }
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    return count;
}
#endif

void nv_rs_rmapi_os_kernel_unmap(u64 token)
{
    struct nv_rs_rmapi_alloc *alloc;

    mutex_lock(&nv_rs_rmapi_alloc_lock);
    alloc = nv_rs_rmapi_alloc_find(token);
    if (alloc)
        nv_rs_rmapi_alloc_unmap(alloc);
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
}

struct nv_rs_dma_sync_ctx {
    u64 offset;
    u64 length;
    u32 gpu_id;
    bool filter_gpu;
    enum dma_data_direction dir;
};

static void nv_rs_dma_sync_range(struct nv_rs_rmapi_dma_map *dm,
                                 const struct nv_rs_dma_sync_ctx *ctx,
                                 bool for_device)
{
    u64 req_start = ctx->offset;
    u64 req_end;

    if (dm->coherent || !ctx->length)
        return;
    if (ctx->filter_gpu && dm->gpu_id != ctx->gpu_id)
        return;
    if (ctx->length > U64_MAX - req_start)
        return;
    req_end = req_start + ctx->length;

    if (dm->sg_mapped) {
        struct scatterlist *sg;
        unsigned int i;
        u64 seg_off = 0;

        for_each_sgtable_dma_sg(&dm->sgt, sg, i) {
            u64 seg_len = sg_dma_len(sg);
            u64 seg_end = seg_off + seg_len;

            if (seg_off >= req_end)
                break;
            if (seg_end > req_start) {
                u64 ov_start = seg_off > req_start ? seg_off : req_start;
                u64 ov_end = seg_end < req_end ? seg_end : req_end;
                u64 seg_rel_off = ov_start - seg_off;
                size_t chunk_len = (size_t)(ov_end - ov_start);
                dma_addr_t addr = sg_dma_address(sg) + (dma_addr_t)seg_rel_off;

                while (chunk_len) {
                    size_t room = PAGE_SIZE - (size_t)(ov_start & ~PAGE_MASK);
                    size_t piece = chunk_len < room ? chunk_len : room;

                    if (for_device)
                        dma_sync_single_for_device(dm->dev, addr, piece, dm->dir);
                    else
                        dma_sync_single_for_cpu(dm->dev, addr, piece, dm->dir);
                    addr += piece;
                    ov_start += piece;
                    chunk_len -= piece;
                }
            }
            seg_off = seg_end;
        }
        return;
    }
    if (dm->map_bytes) {
        if (dm->count && dm->encoded[0] && req_start < dm->map_bytes) {
            u64 ov_end = req_end < dm->map_bytes ? req_end : dm->map_bytes;
            dma_addr_t addr = (dma_addr_t)(dm->encoded[0] - 1) + (dma_addr_t)req_start;
            size_t chunk_len = (size_t)(ov_end - req_start);

            if (for_device)
                dma_sync_single_for_device(dm->dev, addr, chunk_len, dm->dir);
            else
                dma_sync_single_for_cpu(dm->dev, addr, chunk_len, dm->dir);
        }
        return;
    }
    if (dm->contiguous) {
        u64 total_bytes = dm->count << PAGE_SHIFT;

        if (dm->count && dm->encoded[0] && req_start < total_bytes) {
            u64 ov_end = req_end < total_bytes ? req_end : total_bytes;
            dma_addr_t addr = (dma_addr_t)(dm->encoded[0] - 1) + (dma_addr_t)req_start;
            size_t chunk_len = (size_t)(ov_end - req_start);

            if (for_device)
                dma_sync_single_for_device(dm->dev, addr, chunk_len, dm->dir);
            else
                dma_sync_single_for_cpu(dm->dev, addr, chunk_len, dm->dir);
        }
        return;
    }
    if (!dm->count)
        return;
    {
        u64 start_pg = req_start >> PAGE_SHIFT;
        u64 end_pg = (req_end - 1) >> PAGE_SHIFT;
        u64 p;

        if (start_pg >= dm->count)
            return;
        if (end_pg >= dm->count)
            end_pg = dm->count - 1;
        for (p = start_pg; p <= end_pg; p++) {
            if (dm->encoded[p]) {
                u64 page_base = p << PAGE_SHIFT;
                u64 ov_start = req_start > page_base ? req_start : page_base;
                u64 page_end = page_base + PAGE_SIZE;
                u64 ov_end = req_end < page_end ? req_end : page_end;
                u64 in_page_off = ov_start - page_base;
                size_t chunk_len = (size_t)(ov_end - ov_start);
                dma_addr_t addr = (dma_addr_t)(dm->encoded[p] - 1) + (dma_addr_t)in_page_off;

                if (for_device)
                    dma_sync_single_for_device(dm->dev, addr, chunk_len, dm->dir);
                else
                    dma_sync_single_for_cpu(dm->dev, addr, chunk_len, dm->dir);
            }
        }
    }
}

static void nv_rs_dma_sync_range_cpu(void *dm_ptr, void *ctx_ptr)
{
    nv_rs_dma_sync_range(dm_ptr, ctx_ptr, false);
}

static void nv_rs_dma_sync_range_dev(void *dm_ptr, void *ctx_ptr)
{
    nv_rs_dma_sync_range(dm_ptr, ctx_ptr, true);
}

static int nv_rs_rmapi_has_pending_dma_unmap_locked(struct nv_rs_rmapi_alloc *alloc,
                                                    u64 start_pg, u64 pg_count);

static void nv_rs_rmapi_sync_bounced_range_locked(struct nv_rs_rmapi_alloc *alloc,
                                                  const struct nv_rs_dma_sync_ctx *direct,
                                                  bool for_device);

/* Kernel write into a system-memory allocation (e.g. 0xc36f0108 notifier update). */
/* Validates a kernel-accessible range and makes sure the kernel mapping
 * exists. Caller holds `nv_rs_rmapi_alloc_lock` and has checked `external_dma`
 * and the total-size bounds. */
static u32 nv_rs_rmapi_kernel_range_locked(struct nv_rs_rmapi_alloc *alloc,
                                           u64 offset, size_t length)
{
    u32 rc = 0;

    if (length > 0) {
        u64 start_pg = offset >> PAGE_SHIFT;
        u64 end_pg = (offset + (u64)length - 1) >> PAGE_SHIFT;
        int pend = nv_rs_rmapi_has_pending_dma_unmap_locked(alloc, start_pg,
                                                            end_pg - start_pg + 1);

        if (pend < 0)
            rc = NV_RS_STATUS_NO_MEMORY;
        else if (pend > 0)
            rc = NV_RS_STATUS_BUSY_RETRY;
    }
    if (!rc && !alloc->kernel) {
        alloc->kernel = nv_rs_rmapi_kernel_map_pages(alloc);
        if (!alloc->kernel)
            rc = NV_RS_STATUS_NO_MEMORY;
    }
    return rc;
}

u32 nv_rs_rmapi_os_kernel_write(u32 gpu_id, u64 token, u64 offset, const u8 *bytes, size_t length)
{
    struct nv_rs_rmapi_alloc *alloc;
    u64 total;
    u32 rc = 0;

    if (!bytes)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    alloc = nv_rs_rmapi_alloc_find(token);
    /* The kernel must not store into a read-only user pin (a page-cache page the caller may only read). */
    if (!alloc || alloc->external_dma || !alloc->writable) {
        rc = NV_RS_STATUS_INVALID_ARGUMENT;
    } else {
        total = alloc->count << PAGE_SHIFT;
        if (offset > total || length > total - offset) {
            rc = NV_RS_STATUS_INVALID_ARGUMENT;
        } else {
            rc = nv_rs_rmapi_kernel_range_locked(alloc, offset, length);
            if (!rc && length > 0) {
                struct nv_rs_dma_sync_ctx sync_ctx = {
                    .offset = offset,
                    .length = (u64)length,
                    .gpu_id = gpu_id,
                    .filter_gpu = true,
                    .dir = DMA_BIDIRECTIONAL,
                };
                nv_rs_dma_reg_for_each_alloc(alloc, nv_rs_dma_sync_range_cpu, &sync_ctx);
                nv_rs_rmapi_sync_bounced_range_locked(alloc, &sync_ctx, false);
                if (length == 4 && (offset & 3) == 0) {
                    u32 v;
                    memcpy(&v, bytes, sizeof(v));
                    smp_wmb();
                    WRITE_ONCE(*(u32 *)((u8 *)alloc->kernel + offset), v);
                } else if (length == 8 && (offset & 7) == 0) {
                    u64 v;
                    memcpy(&v, bytes, sizeof(v));
                    smp_wmb();
                    WRITE_ONCE(*(u64 *)((u8 *)alloc->kernel + offset), v);
                } else if (length == 2 && (offset & 1) == 0) {
                    u16 v;
                    memcpy(&v, bytes, sizeof(v));
                    smp_wmb();
                    WRITE_ONCE(*(u16 *)((u8 *)alloc->kernel + offset), v);
                } else {
                    smp_wmb();
                    memcpy((u8 *)alloc->kernel + offset, bytes, length);
                }
                nv_rs_dma_reg_for_each_alloc(alloc, nv_rs_dma_sync_range_dev, &sync_ctx);
                nv_rs_rmapi_sync_bounced_range_locked(alloc, &sync_ctx, true);
            }
        }
    }
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    return rc;
}

/* Process-context microsecond sleep for bounded BUSY_RETRY backoff in `KernelOs::kernel_write`. */
void nv_rs_rmapi_os_sleep_us(u32 us)
{
    if (us < 10)
        udelay(us);
    else if (us <= 20000)
        usleep_range(us, us + us / 4);
    else
        msleep(DIV_ROUND_UP(us, 1000));
}

/* Kernel read from a system-memory allocation (e.g. 0x00da semaphore surface). */
u32 nv_rs_rmapi_os_kernel_read(u32 gpu_id, u64 token, u64 offset, u8 *bytes, size_t length)
{
    struct nv_rs_rmapi_alloc *alloc;
    u64 total;
    u32 rc = 0;

    if (!bytes)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    alloc = nv_rs_rmapi_alloc_find(token);
    if (!alloc || alloc->external_dma) {
        rc = NV_RS_STATUS_INVALID_ARGUMENT;
    } else {
        total = alloc->count << PAGE_SHIFT;
        if (offset > total || length > total - offset) {
            rc = NV_RS_STATUS_INVALID_ARGUMENT;
        } else {
            rc = nv_rs_rmapi_kernel_range_locked(alloc, offset, length);
            if (!rc && length > 0) {
                struct nv_rs_dma_sync_ctx sync_ctx = {
                    .offset = offset,
                    .length = (u64)length,
                    .gpu_id = gpu_id,
                    .filter_gpu = true,
                    .dir = DMA_BIDIRECTIONAL,
                };
                /* CPU only reads the range; do not run a trailing device-direction sync
                 * because on bounced (SWIOTLB) bidirectional mappings that copies the
                 * CPU shadow buffer back over the bounce buffer and can revert concurrent
                 * GPU writes in the read range. */
                nv_rs_dma_reg_for_each_alloc(alloc, nv_rs_dma_sync_range_cpu, &sync_ctx);
                nv_rs_rmapi_sync_bounced_range_locked(alloc, &sync_ctx, false);
                memcpy(bytes, (const u8 *)alloc->kernel + offset, length);
            }
        }
    }
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    return rc;
}

struct nv_rs_dma_check_ctx {
    const struct nv_rs_rmapi_alloc *alloc;
    u64 offset;
    u64 length;
    bool needs_sync;
};

/* Distinguishes DMA mappings that actually require bounce-buffer or non-coherent cache
 * synchronization from coherent, direct IOMMU/direct-DMA mappings where bare CPU `cmpxchg`
 * operates directly on the shared physical RAM page.
 *
 * On Linux 5.15, `dma_need_sync()` returns true for coherent, trusted IOMMU devices simply
 * because `iommu_dma_ops` installs sync callbacks, even though those callbacks are no-ops
 * when `dev_is_dma_coherent(dev)` and the IOVA resolves directly to `page_to_phys(page)`. */
static bool nv_rs_dma_addr_needs_sync(struct device *dev, dma_addr_t dma_addr,
                                      struct page *page, u64 in_page_off)
{
    phys_addr_t expected_page_phys;

    if (!dev || !page)
        return true;
    if (!dev_is_dma_coherent(dev))
        return true;
    if ((u64)(dma_addr & ~PAGE_MASK) != (in_page_off & ~PAGE_MASK))
        return true;

    expected_page_phys = page_to_phys(page);
#ifdef CONFIG_IOMMU_API
    {
        struct iommu_domain *domain = iommu_get_domain_for_dev(dev);

        if (domain) {
            if (domain->type == IOMMU_DOMAIN_IDENTITY)
                return dma_need_sync(dev, dma_addr);
            {
                phys_addr_t mapped_phys = iommu_iova_to_phys(domain, dma_addr & PAGE_MASK);

                return mapped_phys == 0 || mapped_phys != expected_page_phys;
            }
        }
    }
#endif
    return dma_need_sync(dev, dma_addr);
}

bool nv_rs_rmapi_sgt_needs_sync(struct pci_dev *pdev, const struct sg_table *sgt,
                                struct page *const *pages, u32 page_count);
bool nv_rs_rmapi_sgt_needs_sync(struct pci_dev *pdev, const struct sg_table *sgt,
                                struct page *const *pages, u32 page_count)
{
    struct scatterlist *sg;
    u32 pg = 0;
    unsigned int i;

    if (!pdev || !sgt || !sgt->sgl || !pages || page_count == 0)
        return true;
    for_each_sgtable_dma_sg(sgt, sg, i) {
        dma_addr_t addr = sg_dma_address(sg);
        unsigned int len = sg_dma_len(sg);
        u64 off;

        if ((addr & ~PAGE_MASK) || (len & ~PAGE_MASK))
            return true;
        for (off = 0; off < (u64)len; off += PAGE_SIZE) {
            if (pg >= page_count || !pages[pg])
                return true;
            if (nv_rs_dma_addr_needs_sync(&pdev->dev, addr + (dma_addr_t)off,
                                          pages[pg], 0))
                return true;
            pg++;
        }
    }
    return pg != page_count;
}
EXPORT_SYMBOL(nv_rs_rmapi_sgt_needs_sync);

#ifndef NV_RS_PCI_TEST_EDU
u32 nv_rs_uvm_pin_system_root(u32 gpu_id, u64 phys, struct device **dev_out, u64 *dma_out);
u32 nv_rs_uvm_pin_system_root(u32 gpu_id, u64 phys, struct device **dev_out, u64 *dma_out)
{
    struct device *dev;
    struct page *page;
    dma_addr_t dma;
    u32 status = NV_RS_STATUS_NOT_SUPPORTED;

    if (offset_in_page(phys) || !pfn_valid(PHYS_PFN(phys)))
        return NV_RS_STATUS_INVALID_ADDRESS;
    page = pfn_to_page(PHYS_PFN(phys));
    if (PageSlab(page))
        return NV_RS_STATUS_INVALID_ADDRESS;

    dev = nv_rs_rmapi_gpu_device_get(gpu_id);
    if (!dev)
        return NV_RS_STATUS_INVALID_ADDRESS;
    if (!dev_is_dma_coherent(dev))
        goto out_dev;

    get_page(page);
    dma = dma_map_page_attrs(dev, page, 0, PAGE_SIZE, DMA_BIDIRECTIONAL, DMA_ATTR_SKIP_CPU_SYNC);
    if (dma_mapping_error(dev, dma)) {
        status = NV_RS_STATUS_INVALID_ADDRESS;
        goto out_page;
    }
    if (!nv_rs_dma_addr_needs_sync(dev, dma, page, 0)) {
        __module_get(THIS_MODULE);
        *dev_out = dev;
        *dma_out = dma;
        return 0;
    }
    dma_unmap_page_attrs(dev, dma, PAGE_SIZE, DMA_BIDIRECTIONAL, DMA_ATTR_SKIP_CPU_SYNC);
out_page:
    put_page(page);
out_dev:
    put_device(dev);
    return status;
}

void nv_rs_uvm_unpin_system_root(struct device *dev, u64 phys, u64 dma);
void nv_rs_uvm_unpin_system_root(struct device *dev, u64 phys, u64 dma)
{
    dma_unmap_page_attrs(dev, dma, PAGE_SIZE, DMA_BIDIRECTIONAL, DMA_ATTR_SKIP_CPU_SYNC);
    put_page(pfn_to_page(PHYS_PFN(phys)));
    put_device(dev);
    module_put(THIS_MODULE);
}
#endif

/* Checks whether any active non-coherent / bounced (SWIOTLB) streaming DMA mapping
 * of `dm` covering `[ctx->offset, ctx->offset + ctx->length)` requires explicit sync. */
static void nv_rs_dma_check_needs_sync(void *dm_ptr, void *ctx_ptr)
{
    struct nv_rs_rmapi_dma_map *dm = dm_ptr;
    struct nv_rs_dma_check_ctx *ctx = ctx_ptr;
    const struct nv_rs_rmapi_alloc *alloc = ctx->alloc;
    u64 req_start = ctx->offset;
    u64 req_end;

    if (ctx->needs_sync || dm->coherent || !ctx->length)
        return;
    if (!alloc || ctx->length > U64_MAX - req_start) {
        ctx->needs_sync = true;
        return;
    }
    req_end = req_start + ctx->length;

    if (dm->sg_mapped) {
        struct scatterlist *sg;
        unsigned int i;
        u64 seg_off = 0;

        for_each_sgtable_dma_sg(&dm->sgt, sg, i) {
            u64 seg_len = sg_dma_len(sg);
            u64 seg_end = seg_off + seg_len;

            if (seg_off >= req_end)
                break;
            if (seg_end > req_start) {
                u64 ov_start = seg_off > req_start ? seg_off : req_start;
                u64 ov_end = seg_end < req_end ? seg_end : req_end;
                u64 seg_rel_off = ov_start - seg_off;
                size_t chunk_len = (size_t)(ov_end - ov_start);
                dma_addr_t addr = sg_dma_address(sg) + (dma_addr_t)seg_rel_off;

                while (chunk_len) {
                    u64 pg = ov_start >> PAGE_SHIFT;
                    u64 in_page_off = ov_start & ~PAGE_MASK;
                    size_t room = PAGE_SIZE - (size_t)in_page_off;
                    size_t piece = chunk_len < room ? chunk_len : room;

                    if (pg >= alloc->count ||
                        nv_rs_dma_addr_needs_sync(dm->dev, addr, alloc->pages[pg], in_page_off)) {
                        ctx->needs_sync = true;
                        return;
                    }
                    addr += piece;
                    ov_start += piece;
                    chunk_len -= piece;
                }
            }
            seg_off = seg_end;
        }
        return;
    }
    if (dm->map_bytes || dm->contiguous) {
        u64 mapped_bytes = dm->map_bytes ? dm->map_bytes : (dm->count << PAGE_SHIFT);

        if (dm->count && dm->encoded[0] && req_start < mapped_bytes) {
            u64 ov_end = req_end < mapped_bytes ? req_end : mapped_bytes;
            u64 start_pg = req_start >> PAGE_SHIFT;
            u64 end_pg = (ov_end - 1) >> PAGE_SHIFT;
            dma_addr_t base = (dma_addr_t)(dm->encoded[0] - 1);
            u64 p;

            for (p = start_pg; p <= end_pg; p++) {
                u64 page_base = p << PAGE_SHIFT;
                u64 ov_start = req_start > page_base ? req_start : page_base;
                u64 in_page_off = ov_start - page_base;
                dma_addr_t addr = base + (dma_addr_t)ov_start;

                if (p >= alloc->count ||
                    nv_rs_dma_addr_needs_sync(dm->dev, addr, alloc->pages[p], in_page_off)) {
                    ctx->needs_sync = true;
                    return;
                }
            }
        }
        return;
    }
    if (!dm->count)
        return;
    {
        u64 start_pg = req_start >> PAGE_SHIFT;
        u64 end_pg = (req_end - 1) >> PAGE_SHIFT;
        u64 p;

        if (start_pg >= dm->count)
            return;
        if (end_pg >= dm->count)
            end_pg = dm->count - 1;
        for (p = start_pg; p <= end_pg; p++) {
            if (dm->encoded[p]) {
                u64 page_base = p << PAGE_SHIFT;
                u64 ov_start = req_start > page_base ? req_start : page_base;
                u64 in_page_off = ov_start - page_base;
                dma_addr_t addr = (dma_addr_t)(dm->encoded[p] - 1) + (dma_addr_t)in_page_off;

                if (p >= alloc->count ||
                    nv_rs_dma_addr_needs_sync(dm->dev, addr, alloc->pages[p], in_page_off)) {
                    ctx->needs_sync = true;
                    return;
                }
            }
        }
    }
}

static int nv_rs_pfn_cmp(const void *a, const void *b)
{
    unsigned long pa = *(const unsigned long *)a;
    unsigned long pb = *(const unsigned long *)b;

    if (pa < pb)
        return -1;
    if (pa > pb)
        return 1;
    return 0;
}

static u64 nv_rs_pfn_lower_bound(const unsigned long *sorted, u64 count, unsigned long target)
{
    u64 lo = 0, hi = count;

    while (lo < hi) {
        u64 mid = lo + ((hi - lo) >> 1);
        unsigned long v = sorted[mid];

        if (v < target)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

static bool nv_rs_pfn_in_sorted(const unsigned long *sorted, u64 count, unsigned long target)
{
    u64 index = nv_rs_pfn_lower_bound(sorted, count, target);

    return index < count && sorted[index] == target;
}

/* Returns true iff sorted unique PFN arrays `a[0..a_count)` and `b[0..b_count)` intersect.
 * Uses binary search when one array is much smaller (`O(min(N,M) log max(N,M))`) and
 * two-pointer merge (`O(N + M)`) otherwise. */
static bool nv_rs_sorted_pfns_overlap(const unsigned long *a, u64 a_count,
                                      const unsigned long *b, u64 b_count)
{
    u64 i = 0, j = 0, steps = 0;

    if (!a_count || !b_count)
        return false;
    if (a[a_count - 1] < b[0] || b[b_count - 1] < a[0])
        return false;
    if (a_count < (b_count >> 4)) {
        for (i = 0; i < a_count; i++) {
            if (nv_rs_pfn_in_sorted(b, b_count, a[i]))
                return true;
            if ((i & 0xfff) == 0xfff)
                cond_resched();
        }
        return false;
    }
    if (b_count < (a_count >> 4)) {
        for (j = 0; j < b_count; j++) {
            if (nv_rs_pfn_in_sorted(a, a_count, b[j]))
                return true;
            if ((j & 0xfff) == 0xfff)
                cond_resched();
        }
        return false;
    }
    while (i < a_count && j < b_count) {
        if (a[i] == b[j])
            return true;
        if (a[i] < b[j])
            i++;
        else
            j++;
        if ((++steps & 0xfff) == 0)
            cond_resched();
    }
    return false;
}

/* Lazily caches `[min_pfn, max_pfn]` for `alloc->pages[0..alloc->count]` under
 * `nv_rs_rmapi_alloc_lock`. `pages[]` is immutable once registered. */
static void nv_rs_rmapi_alloc_ensure_pfn_bounds(struct nv_rs_rmapi_alloc *alloc)
{
    u64 i;
    unsigned long min_pfn, max_pfn;

    if (!alloc || alloc->pfn_bounds_valid || alloc->external_dma || !alloc->count)
        return;
    min_pfn = page_to_pfn(alloc->pages[0]);
    max_pfn = min_pfn;
    for (i = 1; i < alloc->count; i++) {
        unsigned long pfn = page_to_pfn(alloc->pages[i]);

        if (pfn < min_pfn)
            min_pfn = pfn;
        if (pfn > max_pfn)
            max_pfn = pfn;
    }
    alloc->min_pfn = min_pfn;
    alloc->max_pfn = max_pfn;
    alloc->pfn_bounds_valid = true;
}

/* Pages of memory budget occupied by a retained PFN index array of `count` entries
 * (`count * sizeof(unsigned long)` rounded up to whole pages). */
static u64 nv_rs_rmapi_pfn_array_pages(u64 count)
{
    const u64 pfns_per_page = PAGE_SIZE / sizeof(unsigned long);

    if (!count)
        return 0;
    return count / pfns_per_page + (count % pfns_per_page ? 1 : 0);
}

/* Lazily caches sorted unique PFNs of `alloc->pages[0..alloc->count]` under
 * `nv_rs_rmapi_alloc_lock`. Returns 0 on success or -ENOMEM on budget/allocation failure. */
static int nv_rs_rmapi_alloc_ensure_sorted_pfns(struct nv_rs_rmapi_alloc *alloc)
{
    unsigned long *pfns;
    u64 i, unique, charge;

    if (!alloc || alloc->external_dma || !alloc->count)
        return 0;
    if (alloc->sorted_pfns)
        return 0;
    if (alloc->count > SIZE_MAX / sizeof(*pfns))
        return -ENOMEM;
    charge = nv_rs_rmapi_pfn_array_pages(alloc->count);
    if (!nv_rs_rmapi_charge_extra_locked(charge, alloc->user_pinned))
        return -ENOMEM;
    pfns = kvmalloc_array((size_t)alloc->count, sizeof(*pfns), GFP_KERNEL_ACCOUNT);
    if (!pfns) {
        nv_rs_alloc_reg_uncharge_extra(charge, alloc->user_pinned);
        return -ENOMEM;
    }
    for (i = 0; i < alloc->count; i++)
        pfns[i] = page_to_pfn(alloc->pages[i]);
    if (alloc->count > 1)
        sort(pfns, (size_t)alloc->count, sizeof(*pfns), nv_rs_pfn_cmp, NULL);
    unique = 1;
    for (i = 1; i < alloc->count; i++) {
        if (pfns[i] != pfns[unique - 1])
            pfns[unique++] = pfns[i];
    }
    alloc->sorted_pfns = pfns;
    alloc->sorted_pfn_count = unique;
    alloc->sorted_pfns_charge = charge;
    alloc->min_pfn = pfns[0];
    alloc->max_pfn = pfns[unique - 1];
    alloc->pfn_bounds_valid = true;
    return 0;
}

static u64 nv_rs_rmapi_dma_map_pfn_rank(const struct nv_rs_rmapi_alloc *alloc,
                                         const struct nv_rs_rmapi_dma_map *dm, u64 pg)
{
    if (dm->mapped_pfn_ranks)
        return dm->mapped_pfn_ranks[pg];
    return nv_rs_pfn_lower_bound(alloc->sorted_pfns, alloc->sorted_pfn_count,
                                  page_to_pfn(alloc->pages[pg]));
}

static void nv_rs_rmapi_dma_map_note_pfn(const struct nv_rs_rmapi_alloc *alloc,
                                         struct nv_rs_rmapi_dma_map *dm, u64 pg)
{
    u64 rank = nv_rs_rmapi_dma_map_pfn_rank(alloc, dm, pg);

    if (!__test_and_set_bit(rank, dm->mapped_pfn_bits))
        dm->mapped_pfn_unique++;
}

/* Records a newly populated per-page fallback mapping on `dm` under `nv_rs_rmapi_alloc_lock`. */
static void nv_rs_rmapi_dma_map_note_page_mapped(struct nv_rs_rmapi_dma_map *dm,
                                                 const struct nv_rs_rmapi_alloc *alloc, u64 pg)
{
    unsigned long pfn = page_to_pfn(alloc->pages[pg]);

    if (dm->mapped_pages_count == 0) {
        dm->mapped_min_pfn = pfn;
        dm->mapped_max_pfn = pfn;
    } else {
        if (pfn < dm->mapped_min_pfn)
            dm->mapped_min_pfn = pfn;
        if (pfn > dm->mapped_max_pfn)
            dm->mapped_max_pfn = pfn;
    }
    if (dm->mapped_pfn_bits)
        nv_rs_rmapi_dma_map_note_pfn(alloc, dm, pg);
    dm->mapped_pages_count++;
    dm->mapped_pfn_gen++;
}

/* Lazily builds/refreshes `dm->sorted_mapped_pfns` for a per-page fallback DMA map under
 * `nv_rs_rmapi_alloc_lock`. Returns 0 on success or -ENOMEM on budget/allocation failure. */
static int nv_rs_rmapi_dma_map_ensure_sorted_pfns(struct nv_rs_rmapi_dma_map *dm,
                                                  struct nv_rs_rmapi_alloc *alloc)
{
    unsigned long *pfns;
    u64 limit, i, n = 0, unique, charge;

    if (!dm || !alloc || alloc->external_dma || dm->mapped_pages_count == 0)
        return 0;
    if (dm->sorted_mapped_pfns && dm->sorted_mapped_gen == dm->mapped_pfn_gen)
        return 0;
    /* Any existing cached index is stale (`sorted_mapped_gen != mapped_pfn_gen`); release its
     * storage and refund its budget charge before charging the replacement index. */
    if (dm->sorted_mapped_pfns || dm->sorted_mapped_charge) {
        u64 old_charge = dm->sorted_mapped_charge;

        kvfree(dm->sorted_mapped_pfns);
        dm->sorted_mapped_pfns = NULL;
        dm->sorted_mapped_count = 0;
        dm->sorted_mapped_charge = 0;
        if (old_charge)
            nv_rs_alloc_reg_uncharge_extra(old_charge, dm->user_pinned);
    }
    if (dm->mapped_pages_count > SIZE_MAX / sizeof(*pfns))
        return -ENOMEM;
    charge = nv_rs_rmapi_pfn_array_pages(dm->mapped_pages_count);
    if (!nv_rs_rmapi_charge_extra_locked(charge, dm->user_pinned))
        return -ENOMEM;
    pfns = kvmalloc_array((size_t)dm->mapped_pages_count, sizeof(*pfns), GFP_KERNEL_ACCOUNT);
    if (!pfns) {
        nv_rs_alloc_reg_uncharge_extra(charge, dm->user_pinned);
        return -ENOMEM;
    }
    limit = dm->count < alloc->count ? dm->count : alloc->count;
    for (i = 0; i < limit && n < dm->mapped_pages_count; i++) {
        if (dm->encoded[i])
            pfns[n++] = page_to_pfn(alloc->pages[i]);
    }
    if (n > 1) {
        sort(pfns, (size_t)n, sizeof(*pfns), nv_rs_pfn_cmp, NULL);
        unique = 1;
        for (i = 1; i < n; i++) {
            if (pfns[i] != pfns[unique - 1])
                pfns[unique++] = pfns[i];
        }
    } else {
        unique = n;
    }
    dm->sorted_mapped_pfns = pfns;
    dm->sorted_mapped_count = unique;
    dm->sorted_mapped_charge = charge;
    dm->sorted_mapped_gen = dm->mapped_pfn_gen;
    return 0;
}

/* Checks whether `a->pages[a_start..a_end)` shares any physical PFN with
 * `b->pages[b_start..b_end)` in O(S log S + L log S) time without quadratic scans.
 * Returns 1 on overlap, 0 on disjoint, or -ENOMEM on allocation failure. */
static int nv_rs_rmapi_subranges_overlap(struct nv_rs_rmapi_alloc *a, u64 a_start, u64 a_end,
                                         struct nv_rs_rmapi_alloc *b, u64 b_start, u64 b_end)
{
    struct nv_rs_rmapi_alloc *small = a, *large = b;
    u64 s_start = a_start, s_end = a_end, l_start = b_start, l_end = b_end;
    u64 s_len, i, unique;
    unsigned long *pfns;
    int rc = 0;

    if (b_end - b_start < a_end - a_start) {
        small = b;
        s_start = b_start;
        s_end = b_end;
        large = a;
        l_start = a_start;
        l_end = a_end;
    }
    s_len = s_end - s_start;
    if (!s_len || l_start >= l_end)
        return 0;
    if (s_len == 1) {
        unsigned long pfn = page_to_pfn(small->pages[s_start]);

        for (i = l_start; i < l_end; i++) {
            if (page_to_pfn(large->pages[i]) == pfn)
                return 1;
            if (((i - l_start) & 0xfff) == 0xfff)
                cond_resched();
        }
        return 0;
    }
    if (s_len > SIZE_MAX / sizeof(*pfns))
        return -ENOMEM;
    pfns = kvmalloc_array((size_t)s_len, sizeof(*pfns), GFP_KERNEL_ACCOUNT);
    if (!pfns)
        return -ENOMEM;
    for (i = 0; i < s_len; i++)
        pfns[i] = page_to_pfn(small->pages[s_start + i]);
    sort(pfns, (size_t)s_len, sizeof(*pfns), nv_rs_pfn_cmp, NULL);
    unique = 1;
    for (i = 1; i < s_len; i++) {
        if (pfns[i] != pfns[unique - 1])
            pfns[unique++] = pfns[i];
    }
    for (i = l_start; i < l_end; i++) {
        unsigned long pfn = page_to_pfn(large->pages[i]);

        if (pfn >= pfns[0] && pfn <= pfns[unique - 1] &&
            nv_rs_pfn_in_sorted(pfns, unique, pfn)) {
            rc = 1;
            break;
        }
        if (((i - l_start) & 0xfff) == 0xfff)
            cond_resched();
    }
    kvfree(pfns);
    return rc;
}

/* Returns 1 iff pages `[start_pg, start_pg + pg_count)` of `a` share any physical PFN
 * with `b`, 0 if disjoint, or -ENOMEM if sorting metadata could not be allocated (fail closed).
 * Caller holds `nv_rs_rmapi_alloc_lock` (sleepable mutex). */
static int nv_rs_rmapi_alloc_range_overlaps(struct nv_rs_rmapi_alloc *a, u64 start_pg,
                                            u64 pg_count, struct nv_rs_rmapi_alloc *b)
{
    u64 i, end_pg;
    int rc;

    if (!a || !b || a->external_dma || b->external_dma || !pg_count || !b->count)
        return 0;
    if (start_pg >= a->count)
        return 0;
    end_pg = pg_count > a->count - start_pg ? a->count : start_pg + pg_count;
    if (a == b)
        return 1;

    nv_rs_rmapi_alloc_ensure_pfn_bounds(a);
    nv_rs_rmapi_alloc_ensure_pfn_bounds(b);
    if (a->max_pfn < b->min_pfn || b->max_pfn < a->min_pfn)
        return 0;

    if (b->min_pfn == b->max_pfn) {
        if (start_pg == 0 && end_pg == a->count) {
            if (a->min_pfn == a->max_pfn)
                return a->min_pfn == b->min_pfn ? 1 : 0;
            if (a->sorted_pfns)
                return nv_rs_pfn_in_sorted(a->sorted_pfns, a->sorted_pfn_count,
                                           b->min_pfn) ? 1 : 0;
        }
        for (i = start_pg; i < end_pg; i++) {
            if (page_to_pfn(a->pages[i]) == b->min_pfn)
                return 1;
            if (((i - start_pg) & 0xfff) == 0xfff)
                cond_resched();
        }
        return 0;
    }
    if (end_pg - start_pg == 1) {
        unsigned long pfn = page_to_pfn(a->pages[start_pg]);

        if (pfn < b->min_pfn || pfn > b->max_pfn)
            return 0;
        rc = nv_rs_rmapi_alloc_ensure_sorted_pfns(b);
        if (rc < 0)
            return rc;
        return nv_rs_pfn_in_sorted(b->sorted_pfns, b->sorted_pfn_count, pfn) ? 1 : 0;
    }

    rc = nv_rs_rmapi_alloc_ensure_sorted_pfns(b);
    if (rc < 0)
        return rc;
    if (start_pg == 0 && end_pg == a->count &&
        nv_rs_rmapi_alloc_ensure_sorted_pfns(a) == 0) {
        return nv_rs_sorted_pfns_overlap(a->sorted_pfns, a->sorted_pfn_count,
                                         b->sorted_pfns, b->sorted_pfn_count) ? 1 : 0;
    }
    for (i = start_pg; i < end_pg; i++) {
        unsigned long pfn = page_to_pfn(a->pages[i]);

        if (pfn >= b->min_pfn && pfn <= b->max_pfn &&
            nv_rs_pfn_in_sorted(b->sorted_pfns, b->sorted_pfn_count, pfn))
            return 1;
        if (((i - start_pg) & 0xfff) == 0xfff)
            cond_resched();
    }
    return 0;
}

/* Returns 1 iff pages `[start_pg, start_pg + pg_count)` of `a` share any physical PFN
 * with pages actually mapped by `peer_dm` on `peer_alloc`, 0 if disjoint, or -ENOMEM on OOM.
 * For SG/contiguous maps uses the full mapped span; for per-page fallback maps skips unmapped
 * (`encoded[p] == 0`) entries. Caller holds `nv_rs_rmapi_alloc_lock`. */
static int nv_rs_rmapi_range_overlaps_dma_map(struct nv_rs_rmapi_alloc *a, u64 start_pg,
                                              u64 pg_count,
                                              struct nv_rs_rmapi_alloc *peer_alloc,
                                              struct nv_rs_rmapi_dma_map *peer_dm)
{
    u64 i, end_pg;
    int rc;

    if (!a || !peer_alloc || !peer_dm || a->external_dma || peer_alloc->external_dma ||
        !pg_count || !peer_alloc->count || start_pg >= a->count)
        return 0;
    end_pg = pg_count > a->count - start_pg ? a->count : start_pg + pg_count;

    if (peer_dm->sg_mapped)
        return nv_rs_rmapi_alloc_range_overlaps(a, start_pg, end_pg - start_pg, peer_alloc);

    if (peer_dm->map_bytes) {
        u64 mapped_pages = peer_dm->map_bytes >> PAGE_SHIFT;

        if (!peer_dm->count || !peer_dm->encoded[0] || !mapped_pages)
            return 0;
        if (mapped_pages >= peer_alloc->count)
            return nv_rs_rmapi_alloc_range_overlaps(a, start_pg, end_pg - start_pg, peer_alloc);
        if (start_pg == 0 && end_pg == a->count)
            return nv_rs_rmapi_alloc_range_overlaps(peer_alloc, 0, mapped_pages, a);
        return nv_rs_rmapi_subranges_overlap(a, start_pg, end_pg, peer_alloc, 0, mapped_pages);
    }

    if (peer_dm->contiguous) {
        if (!peer_dm->count || !peer_dm->encoded[0])
            return 0;
        return nv_rs_rmapi_alloc_range_overlaps(a, start_pg, end_pg - start_pg, peer_alloc);
    }

    /* Per-page fallback map: compare only against populated `encoded[p]` pages. */
    if (peer_dm->mapped_pages_count == 0)
        return 0;

    if (end_pg - start_pg == 1) {
        unsigned long pfn = page_to_pfn(a->pages[start_pg]);

        if (pfn < peer_dm->mapped_min_pfn || pfn > peer_dm->mapped_max_pfn)
            return 0;
    }

    nv_rs_rmapi_alloc_ensure_pfn_bounds(a);
    if (a->max_pfn < peer_dm->mapped_min_pfn || peer_dm->mapped_max_pfn < a->min_pfn)
        return 0;

    if (peer_dm->mapped_min_pfn == peer_dm->mapped_max_pfn) {
        if (start_pg == 0 && end_pg == a->count) {
            if (a->min_pfn == a->max_pfn)
                return a->min_pfn == peer_dm->mapped_min_pfn ? 1 : 0;
            if (a->sorted_pfns)
                return nv_rs_pfn_in_sorted(a->sorted_pfns, a->sorted_pfn_count,
                                           peer_dm->mapped_min_pfn) ? 1 : 0;
        }
        for (i = start_pg; i < end_pg; i++) {
            if (page_to_pfn(a->pages[i]) == peer_dm->mapped_min_pfn)
                return 1;
            if (((i - start_pg) & 0xfff) == 0xfff)
                cond_resched();
        }
        return 0;
    }

    rc = nv_rs_rmapi_dma_map_ensure_sorted_pfns(peer_dm, peer_alloc);
    if (rc < 0)
        return rc;
    if (peer_dm->sorted_mapped_count == 0)
        return 0;

    if (start_pg == 0 && end_pg == a->count &&
        nv_rs_rmapi_alloc_ensure_sorted_pfns(a) == 0) {
        return nv_rs_sorted_pfns_overlap(a->sorted_pfns, a->sorted_pfn_count,
                                         peer_dm->sorted_mapped_pfns,
                                         peer_dm->sorted_mapped_count) ? 1 : 0;
    }
    for (i = start_pg; i < end_pg; i++) {
        unsigned long pfn = page_to_pfn(a->pages[i]);

        if (pfn >= peer_dm->mapped_min_pfn && pfn <= peer_dm->mapped_max_pfn &&
            nv_rs_pfn_in_sorted(peer_dm->sorted_mapped_pfns, peer_dm->sorted_mapped_count, pfn))
            return 1;
        if (((i - start_pg) & 0xfff) == 0xfff)
            cond_resched();
    }
    return 0;
}

/* Returns 1 iff pages actually mapped by `dm_a` on `alloc_a` share any physical PFN with
 * pages actually mapped by `dm_b` on `alloc_b`, 0 if disjoint, or -ENOMEM on OOM.
 * Caller holds `nv_rs_rmapi_alloc_lock`. */
static int nv_rs_rmapi_dma_map_overlaps_dma_map(struct nv_rs_rmapi_alloc *alloc_a,
                                                struct nv_rs_rmapi_dma_map *dm_a,
                                                struct nv_rs_rmapi_alloc *alloc_b,
                                                struct nv_rs_rmapi_dma_map *dm_b)
{
    const unsigned long *a_pfns, *b_pfns;
    u64 a_cnt, b_cnt;
    int rc;

    if (!alloc_a || !dm_a || !alloc_b || !dm_b ||
        alloc_a->external_dma || alloc_b->external_dma ||
        !alloc_a->count || !alloc_b->count)
        return 0;
    if (dm_a->sg_mapped || dm_a->contiguous || dm_a->map_bytes) {
        u64 a_pages = alloc_a->count;

        if (!dm_a->sg_mapped) {
            if (!dm_a->count || !dm_a->encoded[0])
                return 0;
            if (dm_a->map_bytes) {
                a_pages = dm_a->map_bytes >> PAGE_SHIFT;
                if (!a_pages)
                    return 0;
                if (a_pages > alloc_a->count)
                    a_pages = alloc_a->count;
            }
        }
        return nv_rs_rmapi_range_overlaps_dma_map(alloc_a, 0, a_pages, alloc_b, dm_b);
    }
    if (dm_b->sg_mapped || dm_b->contiguous || dm_b->map_bytes)
        return nv_rs_rmapi_dma_map_overlaps_dma_map(alloc_b, dm_b, alloc_a, dm_a);

    /* Both maps are per-page fallback maps. */
    if (dm_a->mapped_pages_count == 0 || dm_b->mapped_pages_count == 0)
        return 0;
    if (dm_a->mapped_max_pfn < dm_b->mapped_min_pfn ||
        dm_b->mapped_max_pfn < dm_a->mapped_min_pfn)
        return 0;
    if (dm_a->mapped_min_pfn == dm_a->mapped_max_pfn &&
        dm_b->mapped_min_pfn == dm_b->mapped_max_pfn)
        return dm_a->mapped_min_pfn == dm_b->mapped_min_pfn ? 1 : 0;

    if (dm_a->mapped_min_pfn == dm_a->mapped_max_pfn) {
        a_pfns = &dm_a->mapped_min_pfn;
        a_cnt = 1;
    } else {
        rc = nv_rs_rmapi_dma_map_ensure_sorted_pfns(dm_a, alloc_a);
        if (rc < 0)
            return rc;
        a_pfns = dm_a->sorted_mapped_pfns;
        a_cnt = dm_a->sorted_mapped_count;
    }
    if (dm_b->mapped_min_pfn == dm_b->mapped_max_pfn) {
        b_pfns = &dm_b->mapped_min_pfn;
        b_cnt = 1;
    } else {
        rc = nv_rs_rmapi_dma_map_ensure_sorted_pfns(dm_b, alloc_b);
        if (rc < 0)
            return rc;
        b_pfns = dm_b->sorted_mapped_pfns;
        b_cnt = dm_b->sorted_mapped_count;
    }
    return nv_rs_sorted_pfns_overlap(a_pfns, a_cnt, b_pfns, b_cnt) ? 1 : 0;
}

struct nv_rs_alloc_overlap_ctx {
    struct nv_rs_rmapi_alloc *target;
    struct nv_rs_rmapi_dma_map *target_dm;
    u64 start_pg;
    u64 pg_count;
    bool found;
    int err;
};

static void nv_rs_alloc_check_overlap_cb(void *alloc_ptr, void *ctx_ptr)
{
    struct nv_rs_rmapi_alloc *other = alloc_ptr;
    struct nv_rs_alloc_overlap_ctx *ctx = ctx_ptr;
    int rc;

    if (ctx->found || ctx->err || !other || other == ctx->target || other->external_dma)
        return;
    if (other->atomic_pin_count == 0)
        return;
    if (ctx->target_dm)
        rc = nv_rs_rmapi_range_overlaps_dma_map(other, 0, other->count,
                                                ctx->target, ctx->target_dm);
    else
        rc = nv_rs_rmapi_alloc_range_overlaps(ctx->target, ctx->start_pg,
                                              ctx->pg_count, other);
    if (rc < 0)
        ctx->err = rc;
    else if (rc > 0)
        ctx->found = true;
}

static int nv_rs_rmapi_has_atomic_pin_locked(struct nv_rs_rmapi_alloc *alloc,
                                             u64 start_pg, u64 pg_count)
{
    struct nv_rs_alloc_overlap_ctx ctx;

    if (!alloc)
        return 0;
    if (alloc->atomic_pin_count > 0)
        return 1;
    if (nv_rs_rmapi_total_atomic_pins == 0)
        return 0;
    ctx.target = alloc;
    ctx.target_dm = NULL;
    ctx.start_pg = start_pg;
    ctx.pg_count = pg_count;
    ctx.found = false;
    ctx.err = 0;
    nv_rs_alloc_reg_for_each(nv_rs_alloc_check_overlap_cb, &ctx);
    return ctx.err ? ctx.err : (ctx.found ? 1 : 0);
}

static int nv_rs_rmapi_dma_map_has_atomic_pin_locked(struct nv_rs_rmapi_alloc *alloc,
                                                     struct nv_rs_rmapi_dma_map *dm)
{
    struct nv_rs_alloc_overlap_ctx ctx;

    if (!alloc || !dm)
        return 0;
    if (alloc->atomic_pin_count > 0)
        return 1;
    if (nv_rs_rmapi_total_atomic_pins == 0)
        return 0;
    ctx.target = alloc;
    ctx.target_dm = dm;
    ctx.start_pg = 0;
    ctx.pg_count = 0;
    ctx.found = false;
    ctx.err = 0;
    nv_rs_alloc_reg_for_each(nv_rs_alloc_check_overlap_cb, &ctx);
    return ctx.err ? ctx.err : (ctx.found ? 1 : 0);
}

#define NV_RS_DMA_SCAN_BUDGET 262144

static bool nv_rs_dma_scan_step(size_t *scan_budget)
{
    if (!*scan_budget)
        return false;
    if ((--*scan_budget & 0xfff) == 0)
        cond_resched();
    return true;
}

/* Allocation-free fallback for overlap checks when PFN-index allocation fails (-ENOMEM),
 * used by both pending-unmap checks and coherent DMA admission against unrelated `needs_sync`
 * peers so RMAPI memory-budget exhaustion cannot fail independent coherent mappings with
 * `NO_MEMORY` when disjointness can be proved directly.
 *
 * Returns 0 if proved disjoint, 1 if a physical PFN overlap is confirmed, or -ENOMEM if the
 * bounded scan cap (`scan_budget`) is reached without proving disjointness (fail closed). */
static int nv_rs_rmapi_range_overlaps_dma_map_noalloc(struct nv_rs_rmapi_alloc *a, u64 start_pg,
                                                      u64 pg_count,
                                                      struct nv_rs_rmapi_alloc *peer_alloc,
                                                      struct nv_rs_rmapi_dma_map *peer_dm, size_t *scan_budget)
{
    u64 end_pg, peer_limit, i, j;
    bool per_page = false;
    const unsigned long *peer_sorted = NULL;
    u64 peer_sorted_count = 0;

    if (!a || !peer_alloc || !peer_dm || a->external_dma || peer_alloc->external_dma ||
        !pg_count || !peer_alloc->count || start_pg >= a->count)
        return 0;
    if (!*scan_budget)
        return -ENOMEM;
    end_pg = pg_count > a->count - start_pg ? a->count : start_pg + pg_count;

    if (peer_dm->sg_mapped) {
        if (a == peer_alloc)
            return 1;
        peer_limit = peer_alloc->count;
    } else if (peer_dm->map_bytes) {
        u64 mapped_pages = peer_dm->map_bytes >> PAGE_SHIFT;

        if (!peer_dm->count || !peer_dm->encoded[0] || !mapped_pages)
            return 0;
        if (a == peer_alloc && start_pg < mapped_pages)
            return 1;
        peer_limit = mapped_pages < peer_alloc->count ? mapped_pages : peer_alloc->count;
    } else if (peer_dm->contiguous) {
        if (!peer_dm->count || !peer_dm->encoded[0])
            return 0;
        if (a == peer_alloc)
            return 1;
        peer_limit = peer_alloc->count;
    } else {
        if (peer_dm->mapped_pages_count == 0)
            return 0;
        peer_limit = peer_dm->count < peer_alloc->count ? peer_dm->count : peer_alloc->count;
        if (a == peer_alloc) {
            u64 direct_end = end_pg < peer_limit ? end_pg : peer_limit;

            for (i = start_pg; i < direct_end; i++) {
                if (!nv_rs_dma_scan_step(scan_budget))
                    return -ENOMEM;
                if (peer_dm->encoded[i])
                    return 1;
            }
        }
        per_page = true;
    }

    if (per_page) {
        if (a->pfn_bounds_valid &&
            (a->max_pfn < peer_dm->mapped_min_pfn || peer_dm->mapped_max_pfn < a->min_pfn))
            return 0;
        if (peer_dm->sorted_mapped_pfns &&
            peer_dm->sorted_mapped_gen == peer_dm->mapped_pfn_gen) {
            peer_sorted = peer_dm->sorted_mapped_pfns;
            peer_sorted_count = peer_dm->sorted_mapped_count;
        }
    } else {
        if (a->pfn_bounds_valid && peer_alloc->pfn_bounds_valid &&
            (a->max_pfn < peer_alloc->min_pfn || peer_alloc->max_pfn < a->min_pfn))
            return 0;
        if (peer_limit == peer_alloc->count && peer_alloc->sorted_pfns) {
            peer_sorted = peer_alloc->sorted_pfns;
            peer_sorted_count = peer_alloc->sorted_pfn_count;
        }
    }

    for (i = start_pg; i < end_pg; i++) {
        unsigned long pfn;

        if (!nv_rs_dma_scan_step(scan_budget))
            return -ENOMEM;
        pfn = page_to_pfn(a->pages[i]);

        if (per_page) {
            if (pfn < peer_dm->mapped_min_pfn || pfn > peer_dm->mapped_max_pfn)
                continue;
        } else if (peer_alloc->pfn_bounds_valid &&
                   (pfn < peer_alloc->min_pfn || pfn > peer_alloc->max_pfn)) {
            continue;
        }
        if (peer_sorted) {
            if (nv_rs_pfn_in_sorted(peer_sorted, peer_sorted_count, pfn))
                return 1;
            continue;
        }
        for (j = 0; j < peer_limit; j++) {
            if (!nv_rs_dma_scan_step(scan_budget))
                return -ENOMEM;
            if (per_page && !peer_dm->encoded[j])
                continue;
            if (page_to_pfn(peer_alloc->pages[j]) == pfn)
                return 1;
        }
    }
    return 0;
}

/* Overlap check that prefers cached sorted PFN indices and falls back to the bounded
 * allocation-free PFN scan when building an index hits RMAPI memory budget (-ENOMEM). */
static int nv_rs_rmapi_range_overlaps_dma_map_checked(struct nv_rs_rmapi_alloc *a, u64 start_pg,
                                                      u64 pg_count,
                                                      struct nv_rs_rmapi_alloc *peer_alloc,
                                                      struct nv_rs_rmapi_dma_map *peer_dm, size_t *scan_budget)
{
    int rc = nv_rs_rmapi_range_overlaps_dma_map(a, start_pg, pg_count, peer_alloc, peer_dm);

    if (rc < 0)
        rc = nv_rs_rmapi_range_overlaps_dma_map_noalloc(a, start_pg, pg_count,
                                                        peer_alloc, peer_dm, scan_budget);
    return rc;
}

/* Returns 1 if `[start_pg, start_pg + pg_count)` overlaps (or cannot be proved disjoint from)
 * any in-flight unlocked DMA unmap on `nv_rs_rmapi_pending_unmap_list`, or 0 if disjoint.
 * Never returns -ENOMEM so callers always treat pending DMA teardown as retryable (`BUSY_RETRY`). */
static int nv_rs_rmapi_has_pending_dma_unmap_budget_locked(struct nv_rs_rmapi_alloc *alloc,
                                                    u64 start_pg, u64 pg_count, size_t *scan_budget)
{
    struct nv_rs_rmapi_dma_map *dm;

    if (!alloc || alloc->external_dma || !pg_count || start_pg >= alloc->count)
        return 0;
    if (nv_rs_rmapi_total_pending_dma_unmaps == 0)
        return 0;
    list_for_each_entry(dm, &nv_rs_rmapi_pending_unmap_list, pending_unmap_node) {
        struct nv_rs_rmapi_alloc *owner = dm->pending_owner_alloc;
        int rc;

        if (!owner || owner->external_dma)
            continue;
        rc = nv_rs_rmapi_range_overlaps_dma_map_checked(alloc, start_pg, pg_count, owner, dm, scan_budget);
        if (rc != 0) {
            nv_rs_rmapi_pending_unmap_had_busy = true;
            return 1;
        }
    }
    return 0;
}

static int nv_rs_rmapi_has_pending_dma_unmap_locked(struct nv_rs_rmapi_alloc *alloc,
                                                    u64 start_pg, u64 pg_count)
{
    size_t scan_budget = NV_RS_DMA_SCAN_BUDGET;

    return nv_rs_rmapi_has_pending_dma_unmap_budget_locked(alloc, start_pg, pg_count, &scan_budget);
}

static int nv_rs_rmapi_unmapped_alias_overlaps_locked(struct nv_rs_rmapi_alloc *alloc,
                                                      u64 start, u64 end,
                                                      struct nv_rs_rmapi_dma_map *dm, size_t *scan_budget)
{
    u64 pg;

    if (!alloc->user_pinned || alloc->sorted_pfn_count == alloc->count ||
        dm->sg_mapped || dm->contiguous)
        return 0;
    if (dm->map_bytes) {
        start = max_t(u64, start, dm->map_bytes >> PAGE_SHIFT);
        return start <= end
            ? nv_rs_rmapi_range_overlaps_dma_map_checked(alloc, start, end - start + 1, alloc, dm, scan_budget)
            : 0;
    }
    for (pg = start; pg <= end; pg++) {
        int rc;

        if (((pg - start) & 0xfff) == 0xfff)
            cond_resched();
        if (pg < dm->count && dm->encoded[pg])
            continue;
        rc = nv_rs_rmapi_range_overlaps_dma_map_checked(alloc, pg, 1, alloc, dm, scan_budget);
        if (rc)
            return rc;
    }
    return 0;
}

/* Returns 1 iff `[offset, offset + length)` on `alloc` shares any physical page with an
 * active bounced/non-coherent (`needs_sync`) DMA mapping,
 * 0 if disjoint, or -ENOMEM on allocation failure (fail closed).
 * O(1) fast path when no `needs_sync` mapping is registered anywhere. */
static int nv_rs_rmapi_has_bounced_alias_locked(struct nv_rs_rmapi_alloc *alloc,
                                                u64 offset, u64 length)
{
    size_t idx, len;
    size_t scan_budget = NV_RS_DMA_SCAN_BUDGET;
    u64 start_pg, end_pg;

    if (!alloc || alloc->external_dma || !length || !nv_rs_dma_reg_has_any_needs_sync())
        return 0;
    if (length > U64_MAX - offset)
        return 1;
    start_pg = offset >> PAGE_SHIFT;
    end_pg = (offset + length - 1) >> PAGE_SHIFT;
    if (start_pg >= alloc->count)
        return 0;
    if (end_pg >= alloc->count)
        end_pg = alloc->count - 1;

    len = nv_rs_dma_reg_slot_len();
    for (idx = 0; idx < len; idx++) {
        void *other_alloc_ptr = NULL;
        void *other_dev_ptr = NULL;
        void *other_dm_ptr = NULL;
        bool other_needs_sync = false;
        int rc;

        if (!nv_rs_dma_reg_entry_at(idx, &other_alloc_ptr, &other_dev_ptr,
                                    &other_dm_ptr, &other_needs_sync))
            continue;
        if (!other_needs_sync)
            continue;
        if (other_alloc_ptr == alloc)
            rc = nv_rs_rmapi_unmapped_alias_overlaps_locked(alloc, start_pg, end_pg, other_dm_ptr,
                                                             &scan_budget);
        else
            rc = nv_rs_rmapi_range_overlaps_dma_map_checked(alloc, start_pg, end_pg - start_pg + 1,
                                                            other_alloc_ptr, other_dm_ptr, &scan_budget);
        if (rc != 0)
            return rc;
    }
    return 0;
}

/* Returns 1 iff `[start_pg, start_pg + pg_count)` contains repeated physical PFNs,
 * 0 if all PFNs in the span are distinct, or -ENOMEM on allocation/budget failure.
 * Caller holds `nv_rs_rmapi_alloc_lock`. */
static int nv_rs_rmapi_range_has_duplicate_pfns(struct nv_rs_rmapi_alloc *alloc,
                                                u64 start_pg, u64 pg_count)
{
    u64 end_pg, len, i;
    unsigned long *pfns;
    int rc;

    if (!alloc || alloc->external_dma || pg_count <= 1 || start_pg >= alloc->count)
        return 0;
    end_pg = pg_count > alloc->count - start_pg ? alloc->count : start_pg + pg_count;
    len = end_pg - start_pg;
    if (len <= 1)
        return 0;
    /* Only user-pinned allocations can repeat a physical page across distinct indices. */
    if (!alloc->user_pinned)
        return 0;
    if (alloc->sorted_pfns && alloc->sorted_pfn_count == alloc->count)
        return 0;
    if (len == 2)
        return page_to_pfn(alloc->pages[start_pg]) ==
               page_to_pfn(alloc->pages[start_pg + 1]) ? 1 : 0;
    if (start_pg == 0 && end_pg == alloc->count) {
        nv_rs_rmapi_alloc_ensure_pfn_bounds(alloc);
        if (alloc->max_pfn - alloc->min_pfn < alloc->count - 1)
            return 1;
        rc = nv_rs_rmapi_alloc_ensure_sorted_pfns(alloc);
        if (rc < 0)
            return rc;
        return alloc->sorted_pfn_count < alloc->count ? 1 : 0;
    }
    if (len > SIZE_MAX / sizeof(*pfns))
        return -ENOMEM;
    pfns = kvmalloc_array((size_t)len, sizeof(*pfns), GFP_KERNEL_ACCOUNT);
    if (!pfns)
        return -ENOMEM;
    for (i = 0; i < len; i++) {
        pfns[i] = page_to_pfn(alloc->pages[start_pg + i]);
        if ((i & 0xfff) == 0xfff)
            cond_resched();
    }
    sort(pfns, (size_t)len, sizeof(*pfns), nv_rs_pfn_cmp, NULL);
    rc = 0;
    for (i = 1; i < len; i++) {
        if (pfns[i] == pfns[i - 1]) {
            rc = 1;
            break;
        }
        if ((i & 0xfff) == 0xfff)
            cond_resched();
    }
    kvfree(pfns);
    return rc;
}

static void nv_rs_rmapi_dma_map_drop_pfn_bits(struct nv_rs_rmapi_dma_map *dm)
{
    if (!dm->mapped_pfn_bits)
        return;
    kvfree(dm->mapped_pfn_ranks ? dm->mapped_pfn_ranks : dm->mapped_pfn_bits);
    nv_rs_alloc_reg_uncharge_extra(dm->mapped_pfn_charge, dm->user_pinned);
    dm->mapped_pfn_ranks = NULL;
    dm->mapped_pfn_bits = NULL;
    dm->mapped_pfn_unique = 0;
    dm->mapped_pfn_charge = 0;
}

static unsigned long *nv_rs_rmapi_dma_map_alloc_pfn_index(struct nv_rs_rmapi_dma_map *dm, u64 words)
{
    u64 charge = nv_rs_rmapi_pfn_array_pages(words);
    unsigned long *index;

    if (!nv_rs_alloc_reg_charge_extra(charge, dm->user_pinned, nv_rs_rmapi_total_pool_pages(),
                                      nv_rs_rmapi_total_max_pages(),
                                      nv_rs_rmapi_memory_max_pages()))
        return NULL;
    index = kvcalloc(words, sizeof(*index), GFP_KERNEL);
    if (index)
        dm->mapped_pfn_charge = charge;
    else
        nv_rs_alloc_reg_uncharge_extra(charge, dm->user_pinned);
    return index;
}

static void nv_rs_rmapi_dma_map_build_pfn_bits(struct nv_rs_rmapi_alloc *alloc,
                                                struct nv_rs_rmapi_dma_map *dm)
{
    u64 i, words;

    if (nv_rs_rmapi_alloc_ensure_sorted_pfns(alloc)) {
        nv_rs_rmapi_extra_charge_need = 0;
        return;
    }
    if (alloc->sorted_pfn_count == alloc->count)
        return;
    words = BITS_TO_LONGS(alloc->sorted_pfn_count);
    dm->mapped_pfn_ranks = nv_rs_rmapi_dma_map_alloc_pfn_index(dm, dm->count + words);
    dm->mapped_pfn_bits = dm->mapped_pfn_ranks ? dm->mapped_pfn_ranks + dm->count :
                          nv_rs_rmapi_dma_map_alloc_pfn_index(dm, words);
    if (!dm->mapped_pfn_bits)
        return;
    for (i = 0; i < dm->count; i++) {
        if (dm->mapped_pfn_ranks)
            dm->mapped_pfn_ranks[i] = nv_rs_pfn_lower_bound(alloc->sorted_pfns, alloc->sorted_pfn_count,
                                                           page_to_pfn(alloc->pages[i]));
        if (dm->encoded[i])
            nv_rs_rmapi_dma_map_note_pfn(alloc, dm, i);
        if ((i & 0xfff) == 0xfff)
            cond_resched();
    }
}

static int nv_rs_rmapi_mapped_pfn_scan(struct nv_rs_rmapi_alloc *alloc,
                                       const struct nv_rs_rmapi_dma_map *dm, u64 end,
                                       unsigned long pfn, size_t *scan_budget)
{
    u64 i;

    for (i = 0; i < end; i++) {
        if (!nv_rs_dma_scan_step(scan_budget))
            return -ENOMEM;
        if (dm->encoded[i] && page_to_pfn(alloc->pages[i]) == pfn)
            return 1;
    }
    return 0;
}

static noinline int nv_rs_rmapi_page_has_dup_pfn(struct nv_rs_rmapi_alloc *alloc,
                                                 struct nv_rs_rmapi_dma_map *dm, u64 pg,
                                                 bool check_existing, size_t *scan_budget)
{
    unsigned long pfn = page_to_pfn(alloc->pages[pg]);
    bool in_bounds = pfn >= dm->mapped_min_pfn && pfn <= dm->mapped_max_pfn;
    bool check_mapped = check_existing && dm->mapped_pages_count > 1;
    u64 i;

    if (!dm->mapped_pages_count ||
        (alloc->sorted_pfns && alloc->sorted_pfn_count == alloc->count))
        return 0;
    if (check_mapped && dm->mapped_max_pfn - dm->mapped_min_pfn < dm->mapped_pages_count - 1)
        return 1;
    if (in_bounds && dm->mapped_min_pfn == dm->mapped_max_pfn)
        return 1;
    if (!in_bounds && !check_mapped)
        return 0;
    if (!dm->mapped_pfn_bits)
        nv_rs_rmapi_dma_map_build_pfn_bits(alloc, dm);
    if (alloc->sorted_pfns && alloc->sorted_pfn_count == alloc->count)
        return 0;
    if (dm->mapped_pfn_bits) {
        if (check_mapped && dm->mapped_pfn_unique < dm->mapped_pages_count)
            return 1;
        return in_bounds && test_bit(nv_rs_rmapi_dma_map_pfn_rank(alloc, dm, pg), dm->mapped_pfn_bits);
    }
    if (dm->sorted_mapped_pfns && dm->sorted_mapped_gen == dm->mapped_pfn_gen) {
        if (check_mapped && dm->sorted_mapped_count < dm->mapped_pages_count)
            return 1;
        return in_bounds && nv_rs_pfn_in_sorted(dm->sorted_mapped_pfns, dm->sorted_mapped_count, pfn);
    }
    if (check_mapped) {
        for (i = 0; i < dm->count; i++) {
            int rc;

            if (!nv_rs_dma_scan_step(scan_budget))
                return -ENOMEM;
            if (!dm->encoded[i])
                continue;
            rc = nv_rs_rmapi_mapped_pfn_scan(alloc, dm, i, page_to_pfn(alloc->pages[i]), scan_budget);
            if (rc)
                return rc;
        }
    }
    return in_bounds ? nv_rs_rmapi_mapped_pfn_scan(alloc, dm, dm->count, pfn, scan_budget) : 0;
}

/* Enforces the single-bounce-buffer-per-PFN invariant for a sync-required candidate mapping
 * `[start_pg, start_pg + pg_count)` on `alloc` (and, when `exclude_dm` is non-NULL, against
 * `exclude_dm`'s already-mapped pages as well as internal duplicates in `exclude_dm` on a
 * `!needs_sync -> needs_sync` transition).
 *
 * Returns 0 if no physical page would receive two bounce buffers, 1 if a duplicate PFN would
 * occur, or -ENOMEM on allocation/budget failure (fail closed).
 * Caller holds `nv_rs_rmapi_alloc_lock`. */
static int nv_rs_rmapi_candidate_has_dup_pfns_locked(struct nv_rs_rmapi_alloc *alloc,
                                                     struct nv_rs_rmapi_dma_map *exclude_dm,
                                                     bool check_existing_dm,
                                                     u64 start_pg, u64 pg_count,
                                                     size_t *scan_budget)
{
    int rc;

    if (!alloc || alloc->external_dma || alloc->count <= 1)
        return 0;
    if (!alloc->user_pinned)
        return 0;
    if (alloc->sorted_pfns && alloc->sorted_pfn_count == alloc->count)
        return 0;

    if (pg_count == 1 && start_pg < alloc->count && exclude_dm &&
        !exclude_dm->sg_mapped && !exclude_dm->map_bytes && !exclude_dm->contiguous)
        return nv_rs_rmapi_page_has_dup_pfn(alloc, exclude_dm, start_pg, check_existing_dm,
                                            scan_budget);

    rc = nv_rs_rmapi_range_has_duplicate_pfns(alloc, start_pg, pg_count);
    if (rc != 0)
        return rc;

    if (!exclude_dm)
        return 0;

    if (check_existing_dm && exclude_dm->mapped_pages_count > 1) {
        if (exclude_dm->mapped_max_pfn - exclude_dm->mapped_min_pfn <
            exclude_dm->mapped_pages_count - 1)
            return 1;
        rc = nv_rs_rmapi_dma_map_ensure_sorted_pfns(exclude_dm, alloc);
        if (rc < 0)
            return rc;
        if (exclude_dm->sorted_mapped_count < exclude_dm->mapped_pages_count)
            return 1;
    }

    if (!exclude_dm->sg_mapped && !exclude_dm->map_bytes && !exclude_dm->contiguous) {
        if (exclude_dm->mapped_pages_count == 0)
            return 0;
        if (!alloc->sorted_pfns && exclude_dm->mapped_pages_count >= 16) {
            if (nv_rs_rmapi_alloc_ensure_sorted_pfns(alloc) == 0 &&
                alloc->sorted_pfn_count == alloc->count)
                return 0;
        }
        return nv_rs_rmapi_range_overlaps_dma_map(alloc, start_pg, pg_count,
                                                  alloc, exclude_dm);
    }

    return nv_rs_rmapi_range_overlaps_dma_map(alloc, start_pg, pg_count,
                                              alloc, exclude_dm);
}

/* Enforces non-coherent/bounced DMA exclusivity across both same-allocation maps and
 * physical-page aliases (distinct `struct nv_rs_rmapi_alloc` records sharing any PFN),
 * plus the single-bounce-buffer-per-PFN invariant within any sync-required candidate map.
 * Compares the candidate span `[start_pg, start_pg + pg_count)` only against pages
 * actually mapped by each peer DMA map (full span for SG/contiguous maps; populated
 * `encoded[p]` entries for per-page fallback maps).
 *
 * Fast path: O(1) when `!candidate_needs_sync && !nv_rs_dma_reg_has_any_needs_sync()`,
 * leaving coherent multi-GPU sharing unrestricted and zero-overhead.
 *
 * Returns 0 if admitted, `NV_RS_STATUS_NOT_SUPPORTED` on conflict, or
 * `NV_RS_STATUS_NO_MEMORY` if PFN-index allocation fails (fail closed).
 *
 * Lifetime invariant under `nv_rs_rmapi_alloc_lock`: every `other_alloc_ptr` present in
 * `DMA_MAP_SLOTS` is guaranteed live with valid `pages[]` because `nv_rs_rmapi_alloc_destroy`
 * drains all DMA-map records for an allocation under `nv_rs_rmapi_alloc_lock` before unpinning
 * or freeing its pages or struct. */
struct nv_rs_dma_peer {
    struct nv_rs_rmapi_alloc *alloc;
    struct nv_rs_rmapi_dma_map *dm;
};

/* Per-batch snapshot of relevant DMA ledger peers held under `nv_rs_rmapi_alloc_lock`.
 * Avoids O(pages * ledger_slots) full-ledger walks during per-page fallback batches:
 * collects only `needs_sync` peers once per batch for coherent candidates, and expands
 * once to include coherent peers if the candidate map is promoted to `needs_sync`. */
struct nv_rs_dma_peer_set {
    struct nv_rs_dma_peer inline_peers[4];
    struct nv_rs_dma_peer *peers;
    size_t count;
    size_t cap;
    bool collected;
    bool include_coherent;
    bool walk_ledger;
};

static void nv_rs_dma_peer_set_init(struct nv_rs_dma_peer_set *set)
{
    set->peers = set->inline_peers;
    set->count = 0;
    set->cap = ARRAY_SIZE(set->inline_peers);
    set->collected = false;
    set->include_coherent = false;
    set->walk_ledger = false;
}

static void nv_rs_dma_peer_set_destroy(struct nv_rs_dma_peer_set *set)
{
    if (set->peers && set->peers != set->inline_peers)
        kvfree(set->peers);
    set->peers = NULL;
    set->count = 0;
    set->cap = 0;
}

static bool nv_rs_dma_peer_set_collect_locked(struct nv_rs_dma_peer_set *set,
                                             struct nv_rs_rmapi_dma_map *exclude_dm,
                                             bool include_coherent)
{
    size_t idx, len;

    if (set->collected && (set->include_coherent || !include_coherent))
        return true;

    set->count = 0;
    len = nv_rs_dma_reg_slot_len();
    for (idx = 0; idx < len; idx++) {
        void *other_alloc_ptr = NULL;
        void *other_dev_ptr = NULL;
        void *other_dm_ptr = NULL;
        bool other_needs_sync = false;

        if (!nv_rs_dma_reg_entry_at(idx, &other_alloc_ptr, &other_dev_ptr,
                                    &other_dm_ptr, &other_needs_sync))
            continue;
        if (other_dm_ptr == exclude_dm)
            continue;
        if (!include_coherent && !other_needs_sync)
            continue;
        if (set->count == set->cap) {
            size_t new_cap = set->cap <= SIZE_MAX / 2 ? set->cap * 2 : 0;
            struct nv_rs_dma_peer *next;

            if (!new_cap || new_cap > SIZE_MAX / sizeof(*next)) {
                set->collected = false;
                return false;
            }
            next = kvmalloc_array(new_cap, sizeof(*next), GFP_KERNEL_ACCOUNT);
            if (!next) {
                set->collected = false;
                return false;
            }
            memcpy(next, set->peers, set->count * sizeof(*next));
            if (set->peers != set->inline_peers)
                kvfree(set->peers);
            set->peers = next;
            set->cap = new_cap;
        }
        set->peers[set->count].alloc = other_alloc_ptr;
        set->peers[set->count].dm = other_dm_ptr;
        set->count++;
    }
    set->collected = true;
    set->include_coherent = include_coherent;
    return true;
}

static u32 nv_rs_rmapi_dma_can_admit_range_peers_locked(struct nv_rs_rmapi_alloc *alloc,
                                                        struct nv_rs_rmapi_dma_map *exclude_dm,
                                                        u64 start_pg, u64 pg_count,
                                                        bool candidate_needs_sync,
                                                        struct nv_rs_dma_peer_set *peer_set, size_t *scan_budget)
{
    size_t idx, len;
    bool use_snapshot;
    bool check_existing_dm;
    int ov;

    if (!alloc)
        return NV_RS_STATUS_NOT_SUPPORTED;
    if (exclude_dm && exclude_dm->needs_sync)
        candidate_needs_sync = true;
    /* Re-validate `exclude_dm`'s existing per-page span only on the one-time transition
     * from `!exclude_dm->needs_sync` to `needs_sync = true`. Once `exclude_dm->needs_sync`
     * is already true, its previously mapped pages were already admitted under bounced
     * exclusivity, so growing `exclude_dm` only validates `[start_pg, start_pg + pg_count)`
     * against peers and against `exclude_dm`'s own mapped PFNs (to prevent giving one
     * physical page two bounce buffers). */
    check_existing_dm = candidate_needs_sync && exclude_dm && !exclude_dm->needs_sync &&
                        !exclude_dm->sg_mapped && !exclude_dm->map_bytes &&
                        !exclude_dm->contiguous && exclude_dm->mapped_pages_count > 0;
    if (candidate_needs_sync) {
        ov = nv_rs_rmapi_has_atomic_pin_locked(alloc, start_pg, pg_count);
        if (ov < 0)
            return NV_RS_STATUS_NO_MEMORY;
        if (ov > 0)
            return NV_RS_STATUS_NOT_SUPPORTED;
        if (check_existing_dm) {
            ov = nv_rs_rmapi_dma_map_has_atomic_pin_locked(alloc, exclude_dm);
            if (ov < 0)
                return NV_RS_STATUS_NO_MEMORY;
            if (ov > 0)
                return NV_RS_STATUS_NOT_SUPPORTED;
        }
        ov = nv_rs_rmapi_candidate_has_dup_pfns_locked(alloc, exclude_dm, check_existing_dm,
                                                       start_pg, pg_count, scan_budget);
        if (ov < 0)
            return NV_RS_STATUS_NO_MEMORY;
        if (ov > 0)
            return NV_RS_STATUS_NOT_SUPPORTED;
    }
    if (!candidate_needs_sync && !nv_rs_dma_reg_has_any_needs_sync())
        return 0;
    if (!nv_rs_dma_reg_can_admit(alloc, exclude_dm, candidate_needs_sync))
        return NV_RS_STATUS_NOT_SUPPORTED;

    if (peer_set && !peer_set->walk_ledger)
        peer_set->walk_ledger = !nv_rs_dma_peer_set_collect_locked(peer_set, exclude_dm,
                                                                   candidate_needs_sync);
    use_snapshot = peer_set && !peer_set->walk_ledger;
    len = use_snapshot ? peer_set->count : nv_rs_dma_reg_slot_len();
    for (idx = 0; idx < len; idx++) {
        void *other_alloc;
        void *other_dm;

        if (use_snapshot) {
            other_alloc = peer_set->peers[idx].alloc;
            other_dm = peer_set->peers[idx].dm;
        } else {
            void *other_dev;
            bool other_needs_sync;

            if (peer_set && !nv_rs_dma_scan_step(scan_budget))
                return NV_RS_STATUS_NO_MEMORY;
            if (!nv_rs_dma_reg_entry_at(idx, &other_alloc, &other_dev, &other_dm, &other_needs_sync))
                continue;
            if (other_dm == exclude_dm || (!candidate_needs_sync && !other_needs_sync))
                continue;
        }
        ov = nv_rs_rmapi_range_overlaps_dma_map_checked(alloc, start_pg, pg_count,
                                                        other_alloc, other_dm, scan_budget);
        if (ov < 0)
            return NV_RS_STATUS_NO_MEMORY;
        if (ov > 0)
            return NV_RS_STATUS_NOT_SUPPORTED;
        if (check_existing_dm) {
            ov = nv_rs_rmapi_dma_map_overlaps_dma_map(alloc, exclude_dm,
                                                      other_alloc, other_dm);
            if (ov < 0)
                return NV_RS_STATUS_NO_MEMORY;
            if (ov > 0)
                return NV_RS_STATUS_NOT_SUPPORTED;
        }
    }
    return 0;
}

static u32 nv_rs_rmapi_dma_can_admit_range_budget_locked(struct nv_rs_rmapi_alloc *alloc,
                                                         struct nv_rs_rmapi_dma_map *exclude_dm,
                                                         u64 start_pg, u64 pg_count,
                                                         bool candidate_needs_sync,
                                                         size_t *scan_budget)
{
    return nv_rs_rmapi_dma_can_admit_range_peers_locked(alloc, exclude_dm, start_pg, pg_count,
                                                        candidate_needs_sync, NULL, scan_budget);
}

static u32 nv_rs_rmapi_dma_can_admit_range_locked(struct nv_rs_rmapi_alloc *alloc,
                                                  struct nv_rs_rmapi_dma_map *exclude_dm,
                                                  u64 start_pg, u64 pg_count,
                                                  bool candidate_needs_sync)
{
    size_t scan_budget = NV_RS_DMA_SCAN_BUDGET;

    return nv_rs_rmapi_dma_can_admit_range_budget_locked(alloc, exclude_dm, start_pg, pg_count,
                                                         candidate_needs_sync, &scan_budget);
}

/* Upgrades an already-registered mapping `(alloc, gpu_id, dm->dev)` to `needs_sync = true`
 * only if no other DMA mapping on `alloc` or any physical-page alias (and no atomic pin on
 * `alloc` or any alias) conflicts with bounced exclusivity. */
static u32 nv_rs_rmapi_dma_mark_needs_sync_range_peers_locked(struct nv_rs_rmapi_alloc *alloc,
                                                              u32 gpu_id,
                                                              struct nv_rs_rmapi_dma_map *dm,
                                                              u64 start_pg, u64 pg_count,
                                                              struct nv_rs_dma_peer_set *peer_set, size_t *scan_budget)
{
    u32 rc;

    /* Already marked `needs_sync`: existing pages were admitted at transition time and the
     * caller already validated `[start_pg, start_pg + pg_count)` with `candidate_needs_sync = true`
     * under the same `nv_rs_rmapi_alloc_lock` hold. */
    if (dm->needs_sync)
        return 0;
    rc = nv_rs_rmapi_dma_can_admit_range_peers_locked(alloc, dm, start_pg, pg_count, true,
                                                      peer_set, scan_budget);
    if (rc != 0)
        return rc;
    if (!nv_rs_dma_reg_mark_needs_sync(alloc, gpu_id, dm->dev))
        return NV_RS_STATUS_NOT_SUPPORTED;
    dm->needs_sync = true;
    return 0;
}

static u32 nv_rs_rmapi_dma_mark_needs_sync_range_locked(struct nv_rs_rmapi_alloc *alloc,
                                                        u32 gpu_id,
                                                        struct nv_rs_rmapi_dma_map *dm,
                                                        u64 start_pg, u64 pg_count)
{
    size_t scan_budget = NV_RS_DMA_SCAN_BUDGET;

    return nv_rs_rmapi_dma_mark_needs_sync_range_peers_locked(alloc, gpu_id, dm, start_pg,
                                                              pg_count, NULL, &scan_budget);
}

/* Common atomic-range validation: bounds, pending unmaps, and any bounced or
 * non-coherent streaming DMA that would invalidate a bare CPU atomic. Returns 0
 * when the range is safe. Caller holds `nv_rs_rmapi_alloc_lock` and has already
 * checked `external_dma`/`writable`. */
static u32 nv_rs_rmapi_atomic_range_status_locked(struct nv_rs_rmapi_alloc *alloc,
                                                  u64 offset, u64 length)
{
	u64 total = alloc->count << PAGE_SHIFT;
	u64 start_pg;
	u64 end_pg;
	int pend;
	struct nv_rs_dma_check_ctx check_ctx = {
		.alloc = alloc,
		.offset = offset,
		.length = length,
		.needs_sync = false,
	};
	int alias_rc;

	if (offset > total || length > total - offset)
		return NV_RS_STATUS_INVALID_ARGUMENT;
	start_pg = offset >> PAGE_SHIFT;
	end_pg = (offset + length - 1) >> PAGE_SHIFT;
	pend = nv_rs_rmapi_has_pending_dma_unmap_locked(alloc, start_pg,
	                                                end_pg - start_pg + 1);

	if (pend < 0)
		return NV_RS_STATUS_NO_MEMORY;
	if (pend > 0)
		return NV_RS_STATUS_BUSY_RETRY;
	nv_rs_dma_reg_for_each_alloc(alloc, nv_rs_dma_check_needs_sync, &check_ctx);
	if (!check_ctx.needs_sync) {
		alias_rc = nv_rs_rmapi_has_bounced_alias_locked(alloc, offset, length);

		if (alias_rc < 0)
			return NV_RS_STATUS_NO_MEMORY;
		if (alias_rc > 0)
			check_ctx.needs_sync = true;
	}
	return check_ctx.needs_sync ? NV_RS_STATUS_NOT_SUPPORTED : 0;
}

/* Validates that `[offset, offset + length)` on `token` has no active bounced/non-coherent
 * streaming DMA mappings that would invalidate bare CPU atomic CAS. */
u32 nv_rs_rmapi_os_mem_check_atomic(u32 gpu_id, u64 token, u64 offset, u64 length)
{
	struct nv_rs_rmapi_alloc *alloc;
	u32 rc;

	(void)gpu_id;
	if (length == 0)
		return NV_RS_STATUS_INVALID_ARGUMENT;
	mutex_lock(&nv_rs_rmapi_alloc_lock);
	alloc = nv_rs_rmapi_alloc_find(token);
	if (!alloc || alloc->external_dma || !alloc->writable)
		rc = NV_RS_STATUS_INVALID_ARGUMENT;
	else
		rc = nv_rs_rmapi_atomic_range_status_locked(alloc, offset, length);
	mutex_unlock(&nv_rs_rmapi_alloc_lock);
	return rc;
}

/* Shared locked helper validating that `[offset, offset + length)` on `alloc` has no
 * pending DMA unmaps and no bounced/non-coherent DMA mappings or aliases, then taking
 * one `atomic_pin_count` ref so future DMA mappings on `alloc` also enforce coherence. */
static u32 nv_rs_rmapi_pin_atomic_locked(struct nv_rs_rmapi_alloc *alloc,
                                         u64 offset, u64 length)
{
    u32 rc = nv_rs_rmapi_atomic_range_status_locked(alloc, offset, length);

    if (rc)
        return rc;
    if (alloc->atomic_pin_count == U64_MAX || nv_rs_rmapi_total_atomic_pins == U64_MAX)
        return NV_RS_STATUS_NO_MEMORY;
    alloc->atomic_pin_count++;
    nv_rs_rmapi_total_atomic_pins++;
    return 0;
}

/* Validates atomic CAS support on `[offset, offset + length)` and increments
 * `alloc->atomic_pin_count` under `nv_rs_rmapi_alloc_lock` so later DMA mappings
 * cannot silently introduce a bounced or non-coherent mapping on this allocation. */
u32 nv_rs_rmapi_os_mem_pin_atomic(u32 gpu_id, u64 token, u64 offset, u64 length)
{
	struct nv_rs_rmapi_alloc *alloc;
	u32 rc;

	(void)gpu_id;
	if (length == 0)
		return NV_RS_STATUS_INVALID_ARGUMENT;
	mutex_lock(&nv_rs_rmapi_alloc_lock);
	alloc = nv_rs_rmapi_alloc_find(token);
	if (!alloc || alloc->external_dma || !alloc->writable)
		rc = NV_RS_STATUS_INVALID_ARGUMENT;
	else
		rc = nv_rs_rmapi_pin_atomic_locked(alloc, offset, length);
	mutex_unlock(&nv_rs_rmapi_alloc_lock);
	return rc;
}

/* Releases one atomic CAS pin acquired by `nv_rs_rmapi_os_mem_pin_atomic`.
 * Looks up retained records even after their RM handle was freed (e.g. while a user mmap or
 * semaphore surface still retains the allocation) so `atomic_pin_count` and
 * `nv_rs_rmapi_total_atomic_pins` stay accurate across teardown orderings. */
void nv_rs_rmapi_os_mem_unpin_atomic(u64 token)
{
    struct nv_rs_rmapi_alloc *alloc;
    u64 charge = 0;
    bool destroy = false;

    mutex_lock(&nv_rs_rmapi_alloc_lock);
    alloc = nv_rs_alloc_reg_retain_any(token);
    if (alloc) {
        if (alloc->atomic_pin_count > 0) {
            alloc->atomic_pin_count--;
            if (nv_rs_rmapi_total_atomic_pins > 0)
                nv_rs_rmapi_total_atomic_pins--;
        }
        destroy = nv_rs_alloc_reg_put_ptr(alloc, &charge);
    }
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    if (destroy)
        nv_rs_rmapi_alloc_destroy(alloc, charge);
}

static bool nv_rs_dev_has_translating_iommu(struct device *dev)
{
#ifdef CONFIG_IOMMU_API
    if (dev) {
        struct iommu_domain *domain = iommu_get_domain_for_dev(dev);

        if (domain && domain->type != IOMMU_DOMAIN_IDENTITY)
            return true;
    }
#else
    (void)dev;
#endif
    return false;
}

#ifndef NV_RS_PCI_TEST_EDU
/* Registers CPU-mappable KMS fallback system pages under `(client, device, handle)` as a
 * real page-backed `0x0071` (`Backing::UserPages`) RM allocation.
 *
 * Coherency policy: rejects non-coherent devices, forced SWIOTLB / confidential-computing
 * bounce paths, and direct-DMA pages outside the device's direct DMA limit, and holds an
 * `atomic_pin_count` for the allocation's lifetime so no future GPU mapping can introduce
 * a bounced or non-coherent streaming DMA view that would diverge from GEM CPU mmap writes. */
int nv_rs_rmapi_register_kms_pages(u32 client, u32 device, u32 handle,
                                   u32 gpu_id, struct page *const *pages,
                                   u32 page_count);
int nv_rs_rmapi_register_kms_pages(u32 client, u32 device, u32 handle,
                                   u32 gpu_id, struct page *const *pages,
                                   u32 page_count)
{
    struct nv_rs_rmapi_alloc *alloc;
    struct device *dev;
    u64 count, size, pool, tok = 0, sorted_charge = 0;
    u32 i, rm_st;
    bool ok;
    int alias_rc, err = 0;

    if (!pages || page_count == 0)
        return -EINVAL;
    count = (u64)page_count;
    size = count << PAGE_SHIFT;

    dev = nv_rs_rmapi_gpu_device_get(gpu_id);
    if (!dev)
        return -ENODEV;
    nv_rs_rmapi_gpu_negotiate_dma(gpu_id, nv_rs_rmapi_gpu_dma_bits(gpu_id));
    if (!dev_is_dma_coherent(dev) || is_swiotlb_force_bounce(dev)) {
        put_device(dev);
        return -EOPNOTSUPP;
    }
    {
        bool has_translating_iommu = nv_rs_dev_has_translating_iommu(dev);
        if (!has_translating_iommu) {
            u64 mask = dma_get_mask(dev);
            u64 limit = dev->bus_dma_limit ? min(mask, dev->bus_dma_limit) : mask;
            u64 gpu_limit = DMA_BIT_MASK(nv_rs_rmapi_gpu_dma_bits(gpu_id));

            if (gpu_limit < limit)
                limit = gpu_limit;
            for (i = 0; i < page_count; i++) {
                u64 phys;

                if (!pages[i]) {
                    put_device(dev);
                    return -EINVAL;
                }
                phys = (u64)PFN_PHYS(page_to_pfn(pages[i]));
                if (phys > limit || (PAGE_SIZE - 1) > limit - phys ||
                    dma_need_sync(dev, (dma_addr_t)phys)) {
                    put_device(dev);
                    return -EOPNOTSUPP;
                }
            }
        } else {
            for (i = 0; i < page_count; i++) {
                if (!pages[i]) {
                    put_device(dev);
                    return -EINVAL;
                }
            }
        }
    }
    put_device(dev);

    {
        u64 map_pages = nv_rs_rmapi_dma_map_pages(count);
        u64 total_need = nv_rs_u64_sum2(count, map_pages);
        int attempt;

        for (attempt = 0;; attempt++) {
            mutex_lock(&nv_rs_rmapi_alloc_lock);
            pool = nv_rs_rmapi_total_pool_pages();
            ok = nv_rs_alloc_reg_reserve(count, true, false, pool,
                                         nv_rs_rmapi_total_max_pages(),
                                         nv_rs_rmapi_memory_max_pages());
            if (ok && !nv_rs_alloc_reg_reserve_map(map_pages, true, pool,
                                                   nv_rs_rmapi_total_max_pages(),
                                                   nv_rs_rmapi_memory_max_pages())) {
                nv_rs_alloc_reg_unreserve(count, true);
                ok = false;
            }
            mutex_unlock(&nv_rs_rmapi_alloc_lock);
            if (ok)
                break;
            if (attempt || !total_need || !nv_rs_rmapi_pool_fit_fresh(total_need, true))
                return -ENOMEM;
        }
    }

    alloc = kvzalloc(struct_size(alloc, pages, count), GFP_KERNEL_ACCOUNT);
    if (!alloc) {
        nv_rs_rmapi_unreserve_record(count, count, true);
        return -ENOMEM;
    }
    alloc->count = count;
    alloc->user_pinned = true;
    alloc->kms_pages = true;
    alloc->writable = true;
    alloc->extent = -1;
    for (i = 0; i < page_count; i++) {
        get_page(pages[i]);
        alloc->pages[i] = pages[i];
    }

    mutex_lock(&nv_rs_rmapi_alloc_lock);
    alias_rc = nv_rs_rmapi_has_bounced_alias_locked(alloc, 0, size);
    if (alias_rc != 0 || nv_rs_rmapi_total_atomic_pins == U64_MAX) {
        sorted_charge = alloc->sorted_pfns_charge;
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        err = alias_rc < 0 ? -ENOMEM : -EOPNOTSUPP;
        goto err_free_alloc;
    }
    alloc->atomic_pin_count = 1;
    nv_rs_rmapi_total_atomic_pins++;
    ok = nv_rs_alloc_reg_insert(alloc, count, count, nv_rs_rmapi_dma_map_pages(count), true, &tok);
    if (!ok) {
        alloc->atomic_pin_count = 0;
        nv_rs_rmapi_total_atomic_pins--;
        sorted_charge = alloc->sorted_pfns_charge;
    }
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    if (!ok) {
        err = -ENOMEM;
        goto err_free_alloc;
    }
    alloc->token = tok;

    nv_rs_rmapi_lock_acquire();
    rm_st = nv_rs_rmapi_reg_ext_user_pages(client, device, handle, gpu_id, tok, size);
    mutex_unlock(&nv_rs_rmapi_lock);
    if (rm_st != 0) {
        nv_rs_rmapi_os_unlock_user_pages(tok);
        return (rm_st == NV_RS_STATUS_NO_MEMORY) ? -ENOMEM : -EINVAL;
    }
    return 0;

err_free_alloc:
    for (i = 0; i < page_count; i++)
        put_page(alloc->pages[i]);
    kvfree(alloc->sorted_pfns);
    kvfree(alloc);
    nv_rs_rmapi_unreserve_record(count, count, true);
    if (sorted_charge)
        nv_rs_rmapi_uncharge_extra(sorted_charge, true);
    return err;
}
EXPORT_SYMBOL(nv_rs_rmapi_register_kms_pages);

/* Recovers retained CPU `struct page **` backing from a live page-backed RM sysmem/user-pages
 * token while retaining the allocation record and holding an `atomic_pin_count` ref so imported
 * DRM GEM objects can safely mmap the shared pages without risking sysmem-pool reuse or
 * coherent/bounced GPU DMA divergence.
 *
 * Caller holds `nv_rs_rmapi_lock` (strict lock order: nv_rs_rm_api_lock -> nv_rs_rmapi_lock ->
 * nv_rs_rmapi_alloc_lock). On success, caller owns `*out_pages` (put_page on each page + kvfree)
 * and must subsequently release `*out_pin_token` with `nv_rs_rmapi_os_release_kms_pages()`. */
int nv_rs_rmapi_os_acquire_kms_pages(u64 token, u64 expected_bytes,
                                     struct page ***out_pages,
                                     u32 *out_page_count,
                                     u64 *out_pin_token);
int nv_rs_rmapi_os_acquire_kms_pages(u64 token, u64 expected_bytes,
                                     struct page ***out_pages,
                                     u32 *out_page_count,
                                     u64 *out_pin_token)
{
    struct nv_rs_rmapi_alloc *alloc;
    struct page **pages;
    u32 nr_pages, i;
    u32 pin_rc;
    int ret = 0;

    if (!out_pages || !out_page_count || !out_pin_token ||
        expected_bytes == 0 || (expected_bytes & (PAGE_SIZE - 1)))
        return -EINVAL;
    *out_pages = NULL;
    *out_page_count = 0;
    *out_pin_token = 0;

    if ((expected_bytes >> PAGE_SHIFT) > (u64)UINT_MAX)
        return -EINVAL;
    nr_pages = (u32)(expected_bytes >> PAGE_SHIFT);

    mutex_lock(&nv_rs_rmapi_alloc_lock);
    alloc = nv_rs_rmapi_alloc_find(token);
    if (!alloc) {
        ret = -ENOENT;
        goto out_unlock;
    }
    if (alloc->external_dma || alloc->coherent_cpu || alloc->kernel_uc || !alloc->writable) {
        ret = -EOPNOTSUPP;
        goto out_unlock;
    }
    if (alloc->count < (u64)nr_pages) {
        ret = -EINVAL;
        goto out_unlock;
    }
    pin_rc = nv_rs_rmapi_pin_atomic_locked(alloc, 0, expected_bytes);
    if (pin_rc != 0) {
        if (pin_rc == NV_RS_STATUS_NO_MEMORY)
            ret = -ENOMEM;
        else if (pin_rc == NV_RS_STATUS_BUSY_RETRY)
            ret = -EBUSY;
        else
            ret = -EOPNOTSUPP;
        goto out_unlock;
    }
    if (!nv_rs_alloc_reg_retain_ptr(alloc)) {
        alloc->atomic_pin_count--;
        nv_rs_rmapi_total_atomic_pins--;
        ret = -ENOMEM;
        goto out_unlock;
    }
    pages = kvcalloc(nr_pages, sizeof(struct page *), GFP_KERNEL);
    if (!pages) {
        u64 charge = 0;

        alloc->atomic_pin_count--;
        nv_rs_rmapi_total_atomic_pins--;
        /* RM handle still holds a ref while nv_rs_rmapi_lock is held, so users > 0. */
        (void)nv_rs_alloc_reg_put_ptr(alloc, &charge);
        ret = -ENOMEM;
        goto out_unlock;
    }
    for (i = 0; i < nr_pages; i++) {
        get_page(alloc->pages[i]);
        pages[i] = alloc->pages[i];
    }
    *out_pages = pages;
    *out_page_count = nr_pages;
    *out_pin_token = token;
out_unlock:
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    return ret;
}

/* Releases the `atomic_pin_count` and allocation retention ref acquired by
 * `nv_rs_rmapi_os_acquire_kms_pages()`. Call only after all KMS page references and
 * CPU mappings have been released. */
void nv_rs_rmapi_os_release_kms_pages(u64 token);
void nv_rs_rmapi_os_release_kms_pages(u64 token)
{
    struct nv_rs_rmapi_alloc *alloc;
    u64 charge = 0;
    bool destroy = false;

    if (!token)
        return;
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    alloc = nv_rs_alloc_reg_retain_any(token);
    if (alloc) {
        if (alloc->atomic_pin_count > 0) {
            alloc->atomic_pin_count--;
            if (nv_rs_rmapi_total_atomic_pins > 0)
                nv_rs_rmapi_total_atomic_pins--;
        }
        /* Drop the lookup ref from retain_any, then the ref acquired by acquire_kms_pages. */
        (void)nv_rs_alloc_reg_put_ptr(alloc, &charge);
        destroy = nv_rs_alloc_reg_put_ptr(alloc, &charge);
    }
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    if (destroy)
        nv_rs_rmapi_alloc_destroy(alloc, charge);
}
EXPORT_SYMBOL(nv_rs_rmapi_os_release_kms_pages);
#endif

/* Atomic 64-bit compare-and-swap into an 8-byte aligned offset of a system-memory
 * allocation (e.g. 0x00da semaphore surface conditional waiter auto-update / SET_VALUE).
 *
 * Refuses any range with an active bounced/non-coherent streaming DMA mapping,
 * because sync-for-cpu + cmpxchg + sync-for-device could overwrite a concurrent GPU write
 * landing in a bounce buffer between the two copies. On coherent or non-bounced
 * hardware-coherent mappings CPU `cmpxchg64` operates directly on the shared physical RAM
 * location with no bounce-buffer sync. */
u32 nv_rs_rmapi_os_kernel_cmpxchg_u64(u32 gpu_id, u64 token, u64 offset,
                                      u64 expected, u64 desired, u64 *prev_out)
{
    struct nv_rs_rmapi_alloc *alloc;
    u64 total;
    u32 rc = 0;

    (void)gpu_id;
    if (!prev_out || (offset & 7) != 0)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    alloc = nv_rs_rmapi_alloc_find(token);
    if (!alloc || alloc->external_dma || !alloc->writable) {
        rc = NV_RS_STATUS_INVALID_ARGUMENT;
    } else {
        total = alloc->count << PAGE_SHIFT;
        if (offset > total || 8 > total - offset) {
            rc = NV_RS_STATUS_INVALID_ARGUMENT;
        } else {
            u64 start_pg = offset >> PAGE_SHIFT;
            int pend = nv_rs_rmapi_has_pending_dma_unmap_locked(alloc, start_pg, 1);

            if (pend < 0) {
                rc = NV_RS_STATUS_NO_MEMORY;
            } else if (pend > 0) {
                rc = NV_RS_STATUS_BUSY_RETRY;
            } else {
                struct nv_rs_dma_check_ctx check_ctx = {
                    .alloc = alloc,
                    .offset = offset,
                    .length = 8,
                    .needs_sync = false,
                };

                nv_rs_dma_reg_for_each_alloc(alloc, nv_rs_dma_check_needs_sync, &check_ctx);
                if (!check_ctx.needs_sync) {
                    int alias_rc = nv_rs_rmapi_has_bounced_alias_locked(alloc, offset, 8);

                    if (alias_rc < 0)
                        rc = NV_RS_STATUS_NO_MEMORY;
                    else if (alias_rc > 0)
                        check_ctx.needs_sync = true;
                }
                if (!rc) {
                    if (check_ctx.needs_sync) {
                        rc = NV_RS_STATUS_NOT_SUPPORTED;
                    } else {
                        if (!alloc->kernel) {
                            alloc->kernel = nv_rs_rmapi_kernel_map_pages(alloc);
                            if (!alloc->kernel)
                                rc = NV_RS_STATUS_NO_MEMORY;
                        }
                        if (!rc)
                            *prev_out = cmpxchg64((u64 *)((u8 *)alloc->kernel + offset), expected, desired);
                    }
                }
            }
        }
    }
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    return rc;
}

/* Atomic 32-bit compare-and-swap into a 4-byte aligned offset of a system-memory
 * allocation (e.g. 32-bit split 0x00da semaphore surface payload update).
 * See `nv_rs_rmapi_os_kernel_cmpxchg_u64` for the non-bounced DMA requirement. */
u32 nv_rs_rmapi_os_kernel_cmpxchg_u32(u32 gpu_id, u64 token, u64 offset,
                                      u32 expected, u32 desired, u32 *prev_out)
{
    struct nv_rs_rmapi_alloc *alloc;
    u64 total;
    u32 rc = 0;

    (void)gpu_id;
    if (!prev_out || (offset & 3) != 0)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    alloc = nv_rs_rmapi_alloc_find(token);
    if (!alloc || alloc->external_dma || !alloc->writable) {
        rc = NV_RS_STATUS_INVALID_ARGUMENT;
    } else {
        total = alloc->count << PAGE_SHIFT;
        if (offset > total || 4 > total - offset) {
            rc = NV_RS_STATUS_INVALID_ARGUMENT;
        } else {
            u64 start_pg = offset >> PAGE_SHIFT;
            int pend = nv_rs_rmapi_has_pending_dma_unmap_locked(alloc, start_pg, 1);

            if (pend < 0) {
                rc = NV_RS_STATUS_NO_MEMORY;
            } else if (pend > 0) {
                rc = NV_RS_STATUS_BUSY_RETRY;
            } else {
                struct nv_rs_dma_check_ctx check_ctx = {
                    .alloc = alloc,
                    .offset = offset,
                    .length = 4,
                    .needs_sync = false,
                };

                nv_rs_dma_reg_for_each_alloc(alloc, nv_rs_dma_check_needs_sync, &check_ctx);
                if (!check_ctx.needs_sync) {
                    int alias_rc = nv_rs_rmapi_has_bounced_alias_locked(alloc, offset, 4);

                    if (alias_rc < 0)
                        rc = NV_RS_STATUS_NO_MEMORY;
                    else if (alias_rc > 0)
                        check_ctx.needs_sync = true;
                }
                if (!rc) {
                    if (check_ctx.needs_sync) {
                        rc = NV_RS_STATUS_NOT_SUPPORTED;
                    } else {
                        if (!alloc->kernel) {
                            alloc->kernel = nv_rs_rmapi_kernel_map_pages(alloc);
                            if (!alloc->kernel)
                                rc = NV_RS_STATUS_NO_MEMORY;
                        }
                        if (!rc)
                            *prev_out = cmpxchg((u32 *)((u8 *)alloc->kernel + offset), expected, desired);
                    }
                }
            }
        }
    }
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    return rc;
}

/* Resolves the physical address of one 4 KiB page of a 0x3e system-memory allocation. */
u32 nv_rs_rmapi_os_page_phys(u64 token, u64 page_index, u64 *phys)
{
    struct nv_rs_rmapi_alloc *alloc;
    u32 rc = 0;

    mutex_lock(&nv_rs_rmapi_alloc_lock);
    alloc = nv_rs_rmapi_alloc_find(token);
    if (!alloc || !phys || page_index >= alloc->count)
        rc = NV_RS_STATUS_INVALID_ARGUMENT;
    else if (alloc->external_dma)
        *phys = alloc->external_dma_addrs[page_index];
    else
        *phys = (u64)page_to_phys(alloc->pages[page_index]);
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    return rc;
}

/* Resolves one 4 KiB page of a system-memory allocation for `gpu_id`. The first request for a GPU DMA-maps the whole
 * allocation (nv_rs_rmapi_dma_map_whole); when that fails, each page is mapped as it is first asked for. */
u32 nv_rs_rmapi_os_page_dma(u32 gpu_id, u64 token, u64 page_index, u64 *dma_out)
{
    struct nv_rs_rmapi_alloc *alloc;
    struct nv_rs_rmapi_dma_map *dm = NULL;
    struct device *dev;
    dma_addr_t dma;
    u64 map_pages, sg_pages, reserved;
    bool user_pinned, created = false;
    u64 dma_base;
    u32 rc = 0;
    int attempt = 0;

    if (!dma_out)
        return NV_RS_STATUS_INVALID_ARGUMENT;

retry_dev:
    dm = NULL;
    created = false;
    rc = 0;
    dev = nv_rs_rmapi_gpu_device_get(gpu_id);
    if (dev && !attempt)
        nv_rs_rmapi_gpu_ensure_default_dma(gpu_id);

retry_lookup:
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    nv_rs_rmapi_extra_charge_need = 0;
    nv_rs_rmapi_extra_charge_user_pinned = false;
    alloc = nv_rs_rmapi_alloc_find(token);
    if (!alloc || page_index >= alloc->count) {
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        if (dev)
            put_device(dev);
        return NV_RS_STATUS_INVALID_ARGUMENT;
    }
    if (alloc->external_dma) {
        if (gpu_id != alloc->external_gpu_id) {
            mutex_unlock(&nv_rs_rmapi_alloc_lock);
            if (dev)
                put_device(dev);
            return NV_RS_STATUS_INVALID_ARGUMENT;
        }
        *dma_out = alloc->external_dma_addrs[page_index];
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        if (dev)
            put_device(dev);
        return 0;
    }
    if (!dev) {
        *dma_out = (u64)page_to_phys(alloc->pages[page_index]);
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        return 0;
    }
    if (!nv_rs_rmapi_gpu_device_live(gpu_id, dev)) {
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        put_device(dev);
        return NV_RS_STATUS_INVALID_ARGUMENT;
    }
    dm = nv_rs_dma_reg_find(alloc, gpu_id, dev);
    if (dm) {
        put_device(dev);
    } else {
        bool dev_needs_sync = !dev_is_dma_coherent(dev);
        bool dm_needs_sync = false;
        bool try_whole;
        u64 req_start = alloc->contiguous ? 0 : page_index;
        u64 req_count = alloc->contiguous ? alloc->count : 1;
        int pend;
        u32 admit_rc, insert_rc;

        pend = nv_rs_rmapi_has_pending_dma_unmap_locked(alloc, req_start, req_count);
        if (pend != 0) {
            u64 extra_need = nv_rs_rmapi_extra_charge_need;
            bool extra_pinned = nv_rs_rmapi_extra_charge_user_pinned;
            u32 pend_rc = pend < 0 ? NV_RS_STATUS_NO_MEMORY : NV_RS_STATUS_BUSY_RETRY;

            mutex_unlock(&nv_rs_rmapi_alloc_lock);
            put_device(dev);
            if (nv_rs_rmapi_extra_charge_try_reclaim(pend_rc, &attempt, 0, true,
                                                     extra_need, extra_pinned))
                goto retry_dev;
            return pend_rc;
        }
        /* Reject mixed coherent + non-coherent/bounced states and multiple bounced mappings
         * across both pinned and unpinned allocations (including physical-page aliases) so
         * a stale bounce buffer can never overwrite another GPU's coherent or bounced writes
         * during CPU sync. */
        admit_rc = nv_rs_rmapi_dma_can_admit_range_locked(alloc, NULL, req_start, req_count,
                                                          dev_needs_sync);
        if (admit_rc != 0) {
            u64 extra_need = nv_rs_rmapi_extra_charge_need;
            bool extra_pinned = nv_rs_rmapi_extra_charge_user_pinned;

            mutex_unlock(&nv_rs_rmapi_alloc_lock);
            put_device(dev);
            if (nv_rs_rmapi_extra_charge_try_reclaim(admit_rc, &attempt, 0, true,
                                                     extra_need, extra_pinned))
                goto retry_dev;
            return admit_rc;
        }
        /* What the map costs - the encoded addresses and, for a range of more than one page, the scatterlist of the
         * whole-allocation path - is charged first (nv_rs_alloc_reg_charge_map: the record's own reservation for its
         * first map, a fresh admission for the rest). The record's side of the budget is taken now, under the lock:
         * `alloc` carries no reference of its own, so a concurrent final release could free it before a later
         * read. */
        user_pinned = alloc->user_pinned;
        map_pages = nv_rs_rmapi_dma_map_pages(alloc->count);
        if (!nv_rs_alloc_reg_charge_map(alloc->token, map_pages, user_pinned, nv_rs_rmapi_total_pool_pages(),
                                        nv_rs_rmapi_total_max_pages(),
                                        nv_rs_rmapi_memory_max_pages(), &reserved)) {
            u64 fresh_need = nv_rs_alloc_reg_map_fresh_need(alloc->token, map_pages);
            mutex_unlock(&nv_rs_rmapi_alloc_lock);
            if (attempt < 2 && fresh_need && nv_rs_rmapi_pool_fit_fresh(fresh_need, user_pinned)) {
                attempt++;
                goto retry_lookup;
            }
            put_device(dev);
            return NV_RS_STATUS_NO_MEMORY;
        }
        dm = nv_rs_rmapi_dma_map_alloc(alloc->count);
        if (!dm) {
            /* No map after all: what the record had reserved for it goes back to the record, the part that was
             * admitted fresh returns to the budget. */
            nv_rs_alloc_reg_uncharge_extra(map_pages - reserved, user_pinned);
            nv_rs_alloc_reg_return_map_charge(alloc->token, reserved, user_pinned);
            mutex_unlock(&nv_rs_rmapi_alloc_lock);
            put_device(dev);
            return NV_RS_STATUS_NO_MEMORY;
        }
        INIT_LIST_HEAD(&dm->pending_unmap_node);
        dm->dev = dev;
        dm->dir = nv_rs_rmapi_alloc_dma_dir(alloc);
        dm->alloc_token = alloc->token;
        dm->gpu_id = gpu_id;
        dm->user_pinned = user_pinned;
        dm->charge = map_pages;
        dm->reserved = reserved;
        dm->count = alloc->count;
        created = true;
        try_whole = alloc->count >= 2;
        if (try_whole && !alloc->contiguous) {
            int whole_pend = nv_rs_rmapi_has_pending_dma_unmap_locked(alloc, 0, alloc->count);
            if (whole_pend != 0) {
                try_whole = false;
            } else {
                u32 whole_rc = nv_rs_rmapi_dma_can_admit_range_locked(alloc, NULL, 0, alloc->count,
                                                                      dev_needs_sync);
                /* Whole-allocation mapping is optional when only one page was requested:
                 * skip it on any conflict or index-allocation OOM and let the requested-page
                 * admission path below decide strictly. */
                if (whole_rc != 0)
                    try_whole = false;
            }
            nv_rs_rmapi_extra_charge_need = 0;
        }
        /* The whole-allocation path is attempted whenever it applies: its scatterlist was admitted with the record,
         * and the per-page fallback can lose the DMA adjacency a display span needs (nv_rs_rmapi_dma_map_pages). When
         * the attempt does not produce a usable scatterlist, the pages reserved for it go back to the record's
         * reservation, so the map holds what it actually uses and the record can still map its next GPU with them. */
        {
            bool whole_mapped = try_whole && nv_rs_rmapi_dma_map_whole(dm, alloc->pages);

            if (whole_mapped) {
                struct nv_rs_dma_check_ctx check_ctx = {
                    .alloc = alloc,
                    .offset = 0,
                    .length = alloc->count << PAGE_SHIFT,
                    .needs_sync = false,
                };

                nv_rs_dma_check_needs_sync(dm, &check_ctx);
                dm_needs_sync = check_ctx.needs_sync;
                if (dm_needs_sync) {
                    admit_rc = nv_rs_rmapi_dma_can_admit_range_locked(alloc, NULL, 0, alloc->count,
                                                                      true);
                    if (admit_rc != 0) {
                        if (!alloc->contiguous) {
                            /* A non-contiguous allocation whose optional whole-span mapping
                             * requires sync and fails whole-span admission (conflict, duplicate
                             * PFN, or index-allocation OOM) discards the unpublished scatterlist
                             * and falls back to per-page admission for only the requested page. */
                            nv_rs_rmapi_dma_unmap_whole_discard(dm);
                            dm_needs_sync = false;
                            whole_mapped = false;
                            nv_rs_rmapi_extra_charge_need = 0;
                        } else {
                            u64 extra_need = nv_rs_rmapi_extra_charge_need;
                            bool extra_pinned = nv_rs_rmapi_extra_charge_user_pinned;
                            u64 fresh_map = dm->charge - dm->reserved;
                            bool dm_pinned = dm->user_pinned;

                            nv_rs_rmapi_dma_map_unmap_pending_unlock(alloc, dm,
                                                                     DMA_ATTR_SKIP_CPU_SYNC);
                            if (nv_rs_rmapi_extra_charge_try_reclaim(admit_rc, &attempt, fresh_map,
                                                                     dm_pinned, extra_need,
                                                                     extra_pinned))
                                goto retry_dev;
                            return admit_rc;
                        }
                    }
                }
            }
            if (!whole_mapped) {
                sg_pages = alloc->count < 2 ? 0 : nv_rs_rmapi_dma_sg_pages(alloc->count);
                if (sg_pages) {
                    u64 back = sg_pages < dm->reserved ? sg_pages : dm->reserved;
                    u64 fresh = sg_pages - back;

                    dm->reserved -= back;
                    dm->charge -= sg_pages;
                    /* What the record had reserved returns to it; what the fresh budget paid returns to the budget.
                     * Returning all of `sg_pages` to the record when part of them were fresh would leave the fresh
                     * portion booked to a map that no longer carries them until the allocation is destroyed
                     * (CodeRabbit on #566, round 11). */
                    if (fresh)
                        nv_rs_alloc_reg_uncharge_extra(fresh, user_pinned);
                    nv_rs_alloc_reg_return_map_charge(alloc->token, back, user_pinned);
                }
            }
        }
        if (!dm->sg_mapped)
            memset(dm->encoded, 0, dm->count * sizeof(dm->encoded[0]));
        insert_rc = nv_rs_dma_reg_insert(alloc, gpu_id, dev, dm, dm_needs_sync);
        if (insert_rc != 0) {
            /* drops the unpublished mapping, the charge and the device reference */
            nv_rs_rmapi_dma_map_unmap_pending_unlock(alloc, dm, DMA_ATTR_SKIP_CPU_SYNC);
            return insert_rc;
        }
        dm->needs_sync = dm_needs_sync;
    }
    if (dm->map_bytes) {
        if (!dm->count || !dm->encoded[0] ||
            page_index >= (dm->map_bytes >> PAGE_SHIFT)) {
            rc = NV_RS_STATUS_INVALID_ARGUMENT;
        } else {
            *dma_out = (dm->encoded[0] - 1) + (page_index << PAGE_SHIFT);
        }
    } else if (page_index >= dm->count) {
        rc = NV_RS_STATUS_INVALID_ARGUMENT;
    } else if (nv_rs_rmapi_dma_single_sg_base(dm, &dma_base)) {
        *dma_out = dma_base + (page_index << PAGE_SHIFT);
    } else if (!dm->encoded[page_index]) {
        u64 req_start = alloc->contiguous ? 0 : page_index;
        u64 req_count = alloc->contiguous ? alloc->count : 1;
        bool cand_needs_sync = dm->needs_sync || !dev_is_dma_coherent(dm->dev);
        int pend = nv_rs_rmapi_has_pending_dma_unmap_locked(alloc, req_start, req_count);
        u32 admit_rc;

        if (pend != 0) {
            rc = pend < 0 ? NV_RS_STATUS_NO_MEMORY : NV_RS_STATUS_BUSY_RETRY;
        } else if ((admit_rc = nv_rs_rmapi_dma_can_admit_range_locked(alloc, dm, req_start,
                                                                      req_count,
                                                                      cand_needs_sync)) != 0) {
            rc = admit_rc;
        } else if (alloc->contiguous) {
            dma = dma_map_page(dm->dev, alloc->pages[0], 0,
                               alloc->count << PAGE_SHIFT, dm->dir);
            if (dma_mapping_error(dm->dev, dma)) {
                rc = NV_RS_STATUS_NO_MEMORY;
            } else {
                bool needs_sync = false;
                u64 idx;
                u32 mark_rc = 0;

                for (idx = 0; idx < alloc->count; idx++) {
                    if (nv_rs_dma_addr_needs_sync(dm->dev, dma + (idx << PAGE_SHIFT),
                                                  alloc->pages[idx], 0)) {
                        needs_sync = true;
                        break;
                    }
                }
                if (needs_sync)
                    mark_rc = nv_rs_rmapi_dma_mark_needs_sync_range_locked(alloc, gpu_id, dm, 0,
                                                                           alloc->count);
                if (mark_rc != 0) {
                    dma_unmap_page_attrs(dm->dev, dma, alloc->count << PAGE_SHIFT,
                                         dm->dir, DMA_ATTR_SKIP_CPU_SYNC);
                    rc = mark_rc;
                } else {
                    dm->contiguous = true;
                    for (idx = 0; idx < alloc->count; idx++)
                        dm->encoded[idx] = (u64)dma + (idx << PAGE_SHIFT) + 1;
                    *dma_out = (u64)dma + (page_index << PAGE_SHIFT);
                }
            }
        } else {
            dma = dma_map_page(dm->dev, alloc->pages[page_index], 0, PAGE_SIZE, dm->dir);
            if (dma_mapping_error(dm->dev, dma)) {
                rc = NV_RS_STATUS_NO_MEMORY;
            } else {
                u32 mark_rc = 0;

                if (nv_rs_dma_addr_needs_sync(dm->dev, dma, alloc->pages[page_index], 0))
                    mark_rc = nv_rs_rmapi_dma_mark_needs_sync_range_locked(alloc, gpu_id, dm,
                                                                           page_index, 1);
                if (mark_rc != 0) {
                    dma_unmap_page_attrs(dm->dev, dma, PAGE_SIZE, dm->dir,
                                         DMA_ATTR_SKIP_CPU_SYNC);
                    rc = mark_rc;
                } else {
                    dm->encoded[page_index] = (u64)dma + 1;
                    nv_rs_rmapi_dma_map_note_page_mapped(dm, alloc, page_index);
                    *dma_out = (u64)dma;
                }
            }
        }
    } else {
        *dma_out = dm->encoded[page_index] - 1;
    }
    if (rc && created) {
        u64 extra_need = nv_rs_rmapi_extra_charge_need;
        bool extra_pinned = nv_rs_rmapi_extra_charge_user_pinned;
        u64 fresh_map = dm->charge - dm->reserved;
        bool dm_pinned = dm->user_pinned;

        /* This call created the map and failed: remove it from the registry and unmap any
         * mappings it populated with DMA_ATTR_SKIP_CPU_SYNC (publishing it on
         * `nv_rs_rmapi_pending_unmap_list` across the unlocked unmap) rather than retaining
         * a partially-mapped or empty record. */
        nv_rs_dma_reg_remove(alloc, gpu_id, dev);
        nv_rs_rmapi_dma_map_unmap_pending_unlock(alloc, dm, DMA_ATTR_SKIP_CPU_SYNC);
        if (nv_rs_rmapi_extra_charge_try_reclaim(rc, &attempt, fresh_map, dm_pinned,
                                                 extra_need, extra_pinned))
            goto retry_dev;
        return rc;
    }
    {
        u64 extra_need = nv_rs_rmapi_extra_charge_need;
        bool extra_pinned = nv_rs_rmapi_extra_charge_user_pinned;

        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        if (nv_rs_rmapi_extra_charge_try_reclaim(rc, &attempt, 0, true,
                                                 extra_need, extra_pinned))
            goto retry_dev;
    }
    return rc;
}

/* Per-page fallback batch mapping helper: collects sync-required DMA peers once per batch
 * (expanding once to include coherent peers if `dm` is promoted to `needs_sync`), avoiding
 * O(pages * ledger_slots) full-ledger scans under `nv_rs_rmapi_alloc_lock`. Marked `noinline`
 * to keep `nv_rs_rmapi_os_page_dma_batch`'s stack frame well below the 1024-byte limit. */
static noinline u32 nv_rs_rmapi_os_page_dma_batch_per_page_locked(
    struct nv_rs_rmapi_alloc *alloc, u32 gpu_id, struct nv_rs_rmapi_dma_map *dm,
    u64 start_page, u64 count, u64 *dmas_out, bool preflight_admitted,
    unsigned long *newly_mapped_bits, u64 *newly_mapped_count, size_t *scan_budget)
{
    struct nv_rs_dma_peer_set peer_set;
    bool preflight_needs_sync = !dev_is_dma_coherent(dm->dev);
    u64 i;
    u32 rc = 0;

    nv_rs_dma_peer_set_init(&peer_set);
    for (i = 0; i < count; i++) {
        u64 pg = start_page + i;

        if (!dm->encoded[pg]) {
            dma_addr_t dma;
            bool cand_needs_sync = dm->needs_sync || preflight_needs_sync;

            if (!preflight_admitted) {
                int pend = nv_rs_rmapi_has_pending_dma_unmap_budget_locked(alloc, pg, 1, scan_budget);

                if (pend != 0) {
                    rc = pend < 0 ? NV_RS_STATUS_NO_MEMORY : NV_RS_STATUS_BUSY_RETRY;
                    break;
                }
            }
            if (!preflight_admitted || cand_needs_sync != preflight_needs_sync) {
                rc = nv_rs_rmapi_dma_can_admit_range_peers_locked(alloc, dm, pg, 1, cand_needs_sync,
                                                                 &peer_set, scan_budget);
                if (rc != 0)
                    break;
            }
            dma = dma_map_page(dm->dev, alloc->pages[pg], 0, PAGE_SIZE, dm->dir);
            if (dma_mapping_error(dm->dev, dma)) {
                rc = NV_RS_STATUS_NO_MEMORY;
                break;
            }
            if (nv_rs_dma_addr_needs_sync(dm->dev, dma, alloc->pages[pg], 0)) {
                u32 mark_rc = nv_rs_rmapi_dma_mark_needs_sync_range_peers_locked(
                    alloc, gpu_id, dm, pg, 1, &peer_set, scan_budget);
                if (mark_rc != 0) {
                    dma_unmap_page_attrs(dm->dev, dma, PAGE_SIZE, dm->dir,
                                         DMA_ATTR_SKIP_CPU_SYNC);
                    rc = mark_rc;
                    break;
                }
            }
            dm->encoded[pg] = (u64)dma + 1;
            nv_rs_rmapi_dma_map_note_page_mapped(dm, alloc, pg);
            if (newly_mapped_bits) {
                __set_bit((unsigned long)i, newly_mapped_bits);
                (*newly_mapped_count)++;
            }
        }
        dmas_out[i] = dm->encoded[pg] - 1;
    }
    nv_rs_dma_peer_set_destroy(&peer_set);
    return rc;
}

static inline void nv_rs_rmapi_dma_copy_encoded(const struct nv_rs_rmapi_dma_map *dm,
                                                u64 start_page, u64 count, u64 *dmas_out)
{
    u64 i;

    for (i = 0; i < count; i++)
        dmas_out[i] = dm->encoded[start_page + i] - 1;
}

static inline void nv_rs_rmapi_dma_fill_contiguous(u64 base, u64 count, u64 *dmas_out)
{
    u64 i;

    for (i = 0; i < count; i++)
        dmas_out[i] = base + (i << PAGE_SHIFT);
}

/* Reads DMA addresses from an already-existing `dm` without creating or publishing any new
 * mappings. Returns true and sets `*rc_out` (0 or INVALID_ARGUMENT) when every requested page
 * is already mapped (or out of bounds); returns false when per-page mapping is still required. */
static bool nv_rs_rmapi_dma_read_mapped(const struct nv_rs_rmapi_dma_map *dm,
                                        u64 start_page, u64 count, u64 *dmas_out,
                                        bool check_per_page, u32 *rc_out)
{
    u64 dma_base, i;

    if (dm->map_bytes) {
        u64 mapped_pages = dm->map_bytes >> PAGE_SHIFT;
        if (!dm->count || !dm->encoded[0] ||
            start_page > mapped_pages || count > mapped_pages - start_page) {
            *rc_out = NV_RS_STATUS_INVALID_ARGUMENT;
        } else {
            nv_rs_rmapi_dma_fill_contiguous((dm->encoded[0] - 1) + (start_page << PAGE_SHIFT),
                                            count, dmas_out);
            *rc_out = 0;
        }
        return true;
    }
    if (start_page > dm->count || count > dm->count - start_page) {
        *rc_out = NV_RS_STATUS_INVALID_ARGUMENT;
        return true;
    }
    if (nv_rs_rmapi_dma_single_sg_base(dm, &dma_base)) {
        nv_rs_rmapi_dma_fill_contiguous(dma_base + (start_page << PAGE_SHIFT), count, dmas_out);
        *rc_out = 0;
        return true;
    }
    if (dm->sg_mapped || dm->contiguous) {
        nv_rs_rmapi_dma_copy_encoded(dm, start_page, count, dmas_out);
        *rc_out = 0;
        return true;
    }
    if (!check_per_page)
        return false;
    for (i = 0; i < count; i++) {
        if (!dm->encoded[start_page + i])
            return false;
    }
    nv_rs_rmapi_dma_copy_encoded(dm, start_page, count, dmas_out);
    *rc_out = 0;
    return true;
}

/* Inspection-only variant of nv_rs_rmapi_os_page_dma_batch: copies already-known DMA addresses
 * for [start_page, start_page + count) without creating, charging, or publishing any new DMA
 * mapping or mutating device DMA state. Returns 0 when every requested page already has a
 * resolved DMA address, or a non-zero RM status otherwise. */
u32 nv_rs_rmapi_os_page_dma_peek_batch(u32 gpu_id, u64 token, u64 start_page, u64 count, u64 *dmas_out)
{
    struct nv_rs_rmapi_alloc *alloc;
    struct nv_rs_rmapi_dma_map *dm;
    struct device *dev;
    u64 i;
    u32 rc = 0;

    if (!dmas_out || count == 0)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    dev = nv_rs_rmapi_gpu_device_get(gpu_id);

    mutex_lock(&nv_rs_rmapi_alloc_lock);
    alloc = nv_rs_rmapi_alloc_find(token);
    if (!alloc || start_page >= alloc->count || count > alloc->count - start_page) {
        rc = NV_RS_STATUS_INVALID_ARGUMENT;
        goto out_unlock;
    }
    if (alloc->external_dma) {
        if (gpu_id != alloc->external_gpu_id) {
            rc = NV_RS_STATUS_INVALID_ARGUMENT;
            goto out_unlock;
        }
        for (i = 0; i < count; i++)
            dmas_out[i] = alloc->external_dma_addrs[start_page + i];
        goto out_unlock;
    }
    if (!dev) {
        for (i = 0; i < count; i++)
            dmas_out[i] = (u64)page_to_phys(alloc->pages[start_page + i]);
        goto out_unlock;
    }
    if (!nv_rs_rmapi_gpu_device_live(gpu_id, dev)) {
        rc = NV_RS_STATUS_INVALID_ARGUMENT;
        goto out_unlock;
    }
    dm = nv_rs_dma_reg_find(alloc, gpu_id, dev);
    if (!dm || !nv_rs_rmapi_dma_read_mapped(dm, start_page, count, dmas_out, true, &rc))
        rc = NV_RS_STATUS_OBJECT_NOT_FOUND;

out_unlock:
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    if (dev)
        put_device(dev);
    return rc;
}

/* Batched DMA address lookup/mapping for `count` contiguous page indices under a single lock. */
u32 nv_rs_rmapi_os_page_dma_batch(u32 gpu_id, u64 token, u64 start_page, u64 count, u64 *dmas_out)
{
    struct nv_rs_rmapi_alloc *alloc;
    size_t scan_budget = NV_RS_DMA_SCAN_BUDGET;
    struct nv_rs_rmapi_dma_map *dm = NULL;
    struct device *dev;
    u64 i, map_pages, reserved;
    unsigned long inline_bits[4] = { 0 };
    unsigned long *newly_mapped_bits = NULL;
    u64 newly_mapped_count = 0;
    bool prev_needs_sync = false;
    unsigned long prev_min_pfn = 0, prev_max_pfn = 0;
    u64 prev_mapped_pages_count = 0;
    bool user_pinned, created = false;
    u32 rc = 0;
    int attempt = 0;

    if (!dmas_out || count == 0)
        return NV_RS_STATUS_INVALID_ARGUMENT;

retry_dev:
    dm = NULL;
    created = false;
    rc = 0;
    memset(inline_bits, 0, sizeof(inline_bits));
    newly_mapped_bits = NULL;
    newly_mapped_count = 0;
    prev_needs_sync = false;
    prev_min_pfn = 0;
    prev_max_pfn = 0;
    prev_mapped_pages_count = 0;
    dev = nv_rs_rmapi_gpu_device_get(gpu_id);
    if (dev && !attempt)
        nv_rs_rmapi_gpu_ensure_default_dma(gpu_id);

retry_lookup:
    scan_budget = NV_RS_DMA_SCAN_BUDGET;
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    nv_rs_rmapi_extra_charge_need = 0;
    nv_rs_rmapi_extra_charge_user_pinned = false;
    alloc = nv_rs_rmapi_alloc_find(token);
    if (!alloc || start_page >= alloc->count || count > alloc->count - start_page) {
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        if (dev)
            put_device(dev);
        return NV_RS_STATUS_INVALID_ARGUMENT;
    }
    if (alloc->external_dma) {
        if (gpu_id != alloc->external_gpu_id) {
            mutex_unlock(&nv_rs_rmapi_alloc_lock);
            if (dev)
                put_device(dev);
            return NV_RS_STATUS_INVALID_ARGUMENT;
        }
        for (i = 0; i < count; i++)
            dmas_out[i] = alloc->external_dma_addrs[start_page + i];
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        if (dev)
            put_device(dev);
        return 0;
    }
    if (!dev) {
        for (i = 0; i < count; i++)
            dmas_out[i] = (u64)page_to_phys(alloc->pages[start_page + i]);
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        return 0;
    }
    if (!nv_rs_rmapi_gpu_device_live(gpu_id, dev)) {
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        put_device(dev);
        return NV_RS_STATUS_INVALID_ARGUMENT;
    }
    dm = nv_rs_dma_reg_find(alloc, gpu_id, dev);
    if (dm) {
        put_device(dev);
    } else {
        bool dev_needs_sync = !dev_is_dma_coherent(dev);
        bool dm_needs_sync = false;
        bool try_whole, optional_whole;
        size_t whole_budget = NV_RS_DMA_SCAN_BUDGET;
        u64 req_start = alloc->contiguous ? 0 : start_page;
        u64 req_count = alloc->contiguous ? alloc->count : count;
        int pend;
        u32 admit_rc, insert_rc;

        pend = nv_rs_rmapi_has_pending_dma_unmap_budget_locked(alloc, req_start, req_count, &scan_budget);
        if (pend != 0) {
            u64 extra_need = nv_rs_rmapi_extra_charge_need;
            bool extra_pinned = nv_rs_rmapi_extra_charge_user_pinned;
            u32 pend_rc = pend < 0 ? NV_RS_STATUS_NO_MEMORY : NV_RS_STATUS_BUSY_RETRY;

            mutex_unlock(&nv_rs_rmapi_alloc_lock);
            put_device(dev);
            if (nv_rs_rmapi_extra_charge_try_reclaim(pend_rc, &attempt, 0, true,
                                                     extra_need, extra_pinned))
                goto retry_dev;
            return pend_rc;
        }
        /* Reject mixed coherent + non-coherent/bounced states and multiple bounced mappings
         * across both pinned and unpinned allocations (including physical-page aliases) so
         * a stale bounce buffer can never overwrite another GPU's coherent or bounced writes
         * during CPU sync. */
        admit_rc = nv_rs_rmapi_dma_can_admit_range_budget_locked(alloc, NULL, req_start, req_count,
                                                                 dev_needs_sync, &scan_budget);
        if (admit_rc != 0) {
            u64 extra_need = nv_rs_rmapi_extra_charge_need;
            bool extra_pinned = nv_rs_rmapi_extra_charge_user_pinned;

            mutex_unlock(&nv_rs_rmapi_alloc_lock);
            put_device(dev);
            if (nv_rs_rmapi_extra_charge_try_reclaim(admit_rc, &attempt, 0, true,
                                                     extra_need, extra_pinned))
                goto retry_dev;
            return admit_rc;
        }
        /* This lookup maps page by page and builds no scatterlist, so it pays for the encoded addresses only; a
         * lookup above charges nothing. The record's side of the budget is taken now, under the lock: `alloc` carries
         * no reference of its own, so a concurrent final release could free it before a later read. The record's own
         * reservation covers its first map (nv_rs_alloc_reg_charge_map). */
        user_pinned = alloc->user_pinned;
        map_pages = nv_rs_rmapi_dma_array_pages(alloc->count);
        if (!nv_rs_alloc_reg_charge_map(alloc->token, map_pages, user_pinned, nv_rs_rmapi_total_pool_pages(),
                                        nv_rs_rmapi_total_max_pages(),
                                        nv_rs_rmapi_memory_max_pages(), &reserved)) {
            u64 fresh_need = nv_rs_alloc_reg_map_fresh_need(alloc->token, map_pages);
            mutex_unlock(&nv_rs_rmapi_alloc_lock);
            if (attempt < 2 && fresh_need && nv_rs_rmapi_pool_fit_fresh(fresh_need, user_pinned)) {
                attempt++;
                goto retry_lookup;
            }
            put_device(dev);
            return NV_RS_STATUS_NO_MEMORY;
        }
        dm = nv_rs_rmapi_dma_map_alloc(alloc->count);
        if (!dm) {
            /* No map after all: what the record had reserved for it goes back to the record, the part that was
             * admitted fresh returns to the budget. */
            nv_rs_alloc_reg_uncharge_extra(map_pages - reserved, user_pinned);
            nv_rs_alloc_reg_return_map_charge(alloc->token, reserved, user_pinned);
            mutex_unlock(&nv_rs_rmapi_alloc_lock);
            put_device(dev);
            return NV_RS_STATUS_NO_MEMORY;
        }
        INIT_LIST_HEAD(&dm->pending_unmap_node);
        dm->dev = dev;
        dm->dir = nv_rs_rmapi_alloc_dma_dir(alloc);
        dm->alloc_token = alloc->token;
        dm->gpu_id = gpu_id;
        dm->user_pinned = user_pinned;
        dm->charge = map_pages;
        dm->reserved = reserved;
        dm->count = alloc->count;
        created = true;
        try_whole = alloc->count >= 2;
        optional_whole = req_start != 0 || req_count != alloc->count;
        if (try_whole && optional_whole) {
            int whole_pend = nv_rs_rmapi_has_pending_dma_unmap_budget_locked(alloc, 0, alloc->count, &whole_budget);
            if (whole_pend != 0) {
                try_whole = false;
            } else {
                u32 whole_rc = nv_rs_rmapi_dma_can_admit_range_budget_locked(alloc, NULL, 0, alloc->count,
                                                                        dev_needs_sync, &whole_budget);
                /* Whole-allocation mapping is optional for a sub-range batch: skip it on any
                 * conflict or index-allocation OOM and fall back to strict per-page admission
                 * for only the requested batch pages. */
                if (whole_rc != 0)
                    try_whole = false;
            }
            nv_rs_rmapi_extra_charge_need = 0;
        }
        /* As in nv_rs_rmapi_os_page_dma: false leaves dm->encoded all zero, and the contiguous or per-page
         * dma_map_page path below maps each page when it is asked for. A batched lookup then gets the same layout
         * as the scalar one - one scatterlist over the whole range - which the RM DMA-map path in gsp_route.rs relies
         * on (sysmem_contiguous_dma checks consecutive addresses). */
        if (try_whole && nv_rs_rmapi_dma_map_whole(dm, alloc->pages)) {
            struct nv_rs_dma_check_ctx check_ctx = {
                .alloc = alloc,
                .offset = 0,
                .length = alloc->count << PAGE_SHIFT,
                .needs_sync = false,
            };

            nv_rs_dma_check_needs_sync(dm, &check_ctx);
            dm_needs_sync = check_ctx.needs_sync;
            if (dm_needs_sync) {
                admit_rc = nv_rs_rmapi_dma_can_admit_range_budget_locked(alloc, NULL, 0, alloc->count,
                                                                      true, optional_whole ? &whole_budget :
                                                                                             &scan_budget);
                if (admit_rc != 0) {
                    if (optional_whole) {
                        /* Discard the optional unpublished scatterlist and fall back to per-page
                         * admission for only the requested batch pages. */
                        nv_rs_rmapi_dma_unmap_whole_discard(dm);
                        dm_needs_sync = false;
                        nv_rs_rmapi_extra_charge_need = 0;
                    } else {
                        u64 extra_need = nv_rs_rmapi_extra_charge_need;
                        bool extra_pinned = nv_rs_rmapi_extra_charge_user_pinned;
                        u64 fresh_map = dm->charge - dm->reserved;
                        bool dm_pinned = dm->user_pinned;

                        nv_rs_rmapi_dma_map_unmap_pending_unlock(alloc, dm,
                                                                 DMA_ATTR_SKIP_CPU_SYNC);
                        if (nv_rs_rmapi_extra_charge_try_reclaim(admit_rc, &attempt, fresh_map,
                                                                 dm_pinned, extra_need,
                                                                 extra_pinned))
                            goto retry_dev;
                        return admit_rc;
                    }
                }
            }
        }
        if (!dm->sg_mapped)
            memset(dm->encoded, 0, dm->count * sizeof(dm->encoded[0]));
        insert_rc = nv_rs_dma_reg_insert(alloc, gpu_id, dev, dm, dm_needs_sync);
        if (insert_rc != 0) {
            /* drops the unpublished mapping, the charge and the device reference */
            nv_rs_rmapi_dma_map_unmap_pending_unlock(alloc, dm, DMA_ATTR_SKIP_CPU_SYNC);
            return insert_rc;
        }
        dm->needs_sync = dm_needs_sync;
    }
    if (!nv_rs_rmapi_dma_read_mapped(dm, start_page, count, dmas_out, false, &rc)) {
        if (alloc->contiguous && !dm->encoded[start_page]) {
            bool cand_needs_sync = dm->needs_sync || !dev_is_dma_coherent(dm->dev);
            int pend = created ? 0 : nv_rs_rmapi_has_pending_dma_unmap_budget_locked(alloc, 0, alloc->count,
                                                                                     &scan_budget);
            u32 admit_rc;

            if (pend != 0) {
                rc = pend < 0 ? NV_RS_STATUS_NO_MEMORY : NV_RS_STATUS_BUSY_RETRY;
            } else if (!created && (admit_rc = nv_rs_rmapi_dma_can_admit_range_budget_locked(alloc, dm, 0,
                                                                          alloc->count,
                                                                          cand_needs_sync, &scan_budget)) != 0) {
                rc = admit_rc;
            } else {
                dma_addr_t dma = dma_map_page(dm->dev, alloc->pages[0], 0,
                                              alloc->count << PAGE_SHIFT, dm->dir);
                if (dma_mapping_error(dm->dev, dma)) {
                    rc = NV_RS_STATUS_NO_MEMORY;
                } else {
                    bool needs_sync = false;
                    u64 idx;
                    u32 mark_rc = 0;

                    for (idx = 0; idx < alloc->count; idx++) {
                        if (nv_rs_dma_addr_needs_sync(dm->dev, dma + (idx << PAGE_SHIFT),
                                                      alloc->pages[idx], 0)) {
                            needs_sync = true;
                            break;
                        }
                    }
                    if (needs_sync)
                        mark_rc = nv_rs_rmapi_dma_mark_needs_sync_range_peers_locked(
                            alloc, gpu_id, dm, 0, alloc->count, NULL, &scan_budget);
                    if (mark_rc != 0) {
                        dma_unmap_page_attrs(dm->dev, dma, alloc->count << PAGE_SHIFT,
                                             dm->dir, DMA_ATTR_SKIP_CPU_SYNC);
                        rc = mark_rc;
                    } else {
                        dm->contiguous = true;
                        for (idx = 0; idx < alloc->count; idx++)
                            dm->encoded[idx] = (u64)dma + (idx << PAGE_SHIFT) + 1;
                    }
                }
            }
        }
        if (rc == 0 && dm->contiguous) {
            nv_rs_rmapi_dma_copy_encoded(dm, start_page, count, dmas_out);
        } else {
            if (rc == 0 && !created) {
                bool any_unmapped = false;

                for (i = 0; i < count; i++) {
                    if (!dm->encoded[start_page + i]) {
                        any_unmapped = true;
                        break;
                    }
                }
                if (any_unmapped) {
                    prev_needs_sync = dm->needs_sync;
                    prev_min_pfn = dm->mapped_min_pfn;
                    prev_max_pfn = dm->mapped_max_pfn;
                    prev_mapped_pages_count = dm->mapped_pages_count;
                    if (count <= ARRAY_SIZE(inline_bits) * BITS_PER_LONG) {
                        newly_mapped_bits = inline_bits;
                    } else if (count > (u64)(SIZE_MAX - BITS_PER_LONG)) {
                        rc = NV_RS_STATUS_NO_MEMORY;
                    } else {
                        newly_mapped_bits = kvcalloc(BITS_TO_LONGS((size_t)count),
                                                     sizeof(unsigned long), GFP_KERNEL);
                        if (!newly_mapped_bits)
                            rc = NV_RS_STATUS_NO_MEMORY;
                    }
                }
            }
            if (rc == 0)
                rc = nv_rs_rmapi_os_page_dma_batch_per_page_locked(
                    alloc, gpu_id, dm, start_page, count, dmas_out, created,
                    newly_mapped_bits, &newly_mapped_count, &scan_budget);
        }
    }
    if (rc && !created && newly_mapped_count > 0 && newly_mapped_bits) {
        /* Unwind every prefix page newly mapped by this failed batch on a pre-existing DMA
         * record while still holding `nv_rs_rmapi_alloc_lock`, so no concurrent caller ever
         * observes unpublished prefix mappings or a transient `needs_sync` promotion. */
        for (i = 0; i < count; i++) {
            if (test_bit((unsigned long)i, newly_mapped_bits)) {
                u64 pg = start_page + i;
                dma_addr_t dma = (dma_addr_t)(dm->encoded[pg] - 1);

                dm->encoded[pg] = 0;
                dma_unmap_page_attrs(dm->dev, dma, PAGE_SIZE, dm->dir,
                                     DMA_ATTR_SKIP_CPU_SYNC);
            }
        }
        nv_rs_rmapi_dma_map_drop_pfn_bits(dm);
        dm->mapped_min_pfn = prev_min_pfn;
        dm->mapped_max_pfn = prev_max_pfn;
        dm->mapped_pages_count = prev_mapped_pages_count;
        dm->mapped_pfn_gen++;
        if (dm->mapped_pages_count == 0) {
            u64 sorted_charge = dm->sorted_mapped_charge;

            kvfree(dm->sorted_mapped_pfns);
            dm->sorted_mapped_pfns = NULL;
            dm->sorted_mapped_count = 0;
            dm->sorted_mapped_charge = 0;
            if (sorted_charge)
                nv_rs_alloc_reg_uncharge_extra(sorted_charge, dm->user_pinned);
        }
        if (!prev_needs_sync && dm->needs_sync) {
            nv_rs_dma_reg_clear_needs_sync(alloc, gpu_id, dm->dev);
            dm->needs_sync = false;
        }
    }
    if (newly_mapped_bits && newly_mapped_bits != inline_bits)
        kvfree(newly_mapped_bits);
    if (rc && created) {
        u64 extra_need = nv_rs_rmapi_extra_charge_need;
        bool extra_pinned = nv_rs_rmapi_extra_charge_user_pinned;
        u64 fresh_map = dm->charge - dm->reserved;
        bool dm_pinned = dm->user_pinned;

        /* This call created the map and failed (either before mapping anything or mid-batch
         * after mapping earlier pages): detach it from the registry and unmap any mapped pages
         * with DMA_ATTR_SKIP_CPU_SYNC under pending-unmap publication so a failed batch never
         * leaves behind a stale sync-required record or charge. Pre-existing records (`!created`)
         * and successful batches keep their entries. */
        nv_rs_dma_reg_remove(alloc, gpu_id, dev);
        nv_rs_rmapi_dma_map_unmap_pending_unlock(alloc, dm, DMA_ATTR_SKIP_CPU_SYNC);
        if (nv_rs_rmapi_extra_charge_try_reclaim(rc, &attempt, fresh_map, dm_pinned,
                                                 extra_need, extra_pinned))
            goto retry_dev;
        return rc;
    }
    {
        u64 extra_need = nv_rs_rmapi_extra_charge_need;
        bool extra_pinned = nv_rs_rmapi_extra_charge_user_pinned;

        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        if (nv_rs_rmapi_extra_charge_try_reclaim(rc, &attempt, 0, true,
                                                 extra_need, extra_pinned))
            goto retry_dev;
    }
    return rc;
}

/* Batch variant of nv_rs_rmapi_os_page_dma (allows count == 0). */
u32 nv_rs_rmapi_os_pages_dma(u32 gpu_id, u64 token, u64 start_page, u64 count, u64 *dma_out)
{
    if (!count)
        return 0;
    return nv_rs_rmapi_os_page_dma_batch(gpu_id, token, start_page, count, dma_out);
}

/* nv_alloc_user_mapping: the physical address of the page plus the offset in it. */
u32 nv_rs_rmapi_os_user_map(u64 token, u64 page_index, u32 page_offset, u64 *address)
{
    struct nv_rs_rmapi_alloc *alloc;
    u32 rc = 0;

    mutex_lock(&nv_rs_rmapi_alloc_lock);
    alloc = nv_rs_rmapi_alloc_find(token);
    if (!alloc || alloc->external_dma || !address || page_index >= alloc->count || page_offset >= PAGE_SIZE)
        rc = NV_RS_STATUS_INVALID_ARGUMENT;
    else
        *address = (u64)page_to_phys(alloc->pages[page_index]) + page_offset;
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    return rc;
}

/* os_match_mmap_offset: the page of the allocation at this physical address. */
u32 nv_rs_rmapi_os_match_offset(u64 token, u64 address, u64 *page_index)
{
    struct nv_rs_rmapi_alloc *alloc;
    u64 index;
    u32 rc = NV_RS_STATUS_OBJECT_NOT_FOUND;

    mutex_lock(&nv_rs_rmapi_alloc_lock);
    alloc = nv_rs_rmapi_alloc_find(token);
    if (alloc && !alloc->external_dma && page_index) {
        for (index = 0; index < alloc->count; index++) {
            if ((u64)page_to_phys(alloc->pages[index]) == address) {
                *page_index = index;
                rc = 0;
                break;
            }
        }
    }
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    return rc;
}

/* nv_add_mapping_context_to_file for system memory: the descriptor must name a file of
 * this driver's control node (INVALID_ARGUMENT otherwise, as for a closed descriptor), and
 * a file takes one context for its lifetime (STATE_IN_USE). The file is only looked at
 * here; fput of a user task defers the final release, which takes nv_rs_rmapi_lock. */
u32 nv_rs_rmapi_os_add_context(s32 descriptor, u32 protection, u64 token, u64 page_index,
                               u32 caching)
{
    struct nv_rs_rmapi_alloc *alloc;
    struct nv_rs_rmapi_file *context;
    struct file *target = fget(descriptor);
    u32 status = 0;
    if (!target)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    context = target->private_data;
    if (target->f_op != &nv_rs_rmapi_operations) {
        status = NV_RS_STATUS_INVALID_ARGUMENT;
    } else {
        struct nv_rs_rmapi_alloc *retained = NULL;
        int rc = 0;
        mutex_lock(&nv_rs_rmapi_alloc_lock);
        alloc = nv_rs_rmapi_alloc_find(token);
        if (!alloc || alloc->external_dma || page_index >= alloc->count) {
            mutex_unlock(&nv_rs_rmapi_alloc_lock);
            status = NV_RS_STATUS_INVALID_ARGUMENT;
        } else {
            retained = nv_rs_alloc_reg_retain(token);
            if (!retained) {
                mutex_unlock(&nv_rs_rmapi_alloc_lock);
                status = NV_RS_STATUS_INVALID_ARGUMENT;
            } else {
                rc = nv_rs_file_map_insert_alloc(context->owner, retained, page_index,
                                                 protection, caching);
                mutex_unlock(&nv_rs_rmapi_alloc_lock);
                if (rc == 1) {
                    nv_rs_rmapi_alloc_put(retained);
                    status = NV_RS_STATUS_STATE_IN_USE;
                } else if (rc < 0) {
                    nv_rs_rmapi_alloc_put(retained);
                    status = NV_RS_STATUS_NO_MEMORY;
                }
            }
        }
    }
    fput(target);
    return status;
}

/* The offsets the map functions below receive are relative to the BARs of the GPU that
 * owns the object (`gpu_id`), but they are checked against and mapped from the BARs of the
 * device node the descriptor names. The open layer's nvidia_mmap checks an absolute
 * physical address against the BARs of the file's device, so a descriptor for another
 * GPU can never reach a mapping there. Refuse it here the same way. Caller holds
 * nv_rs_rmapi_lock, which guards nv_rs_rmapi_gpu_nodes. */
static bool nv_rs_rmapi_context_on_gpu(const struct nv_rs_rmapi_file *context, u32 gpu_id)
{
    const struct nv_rs_rmapi_gpu_node *node;
    if (context->gpu < 0 || context->gpu >= NV_RS_RMAPI_MAX_GPUS)
        return false;
    node = &nv_rs_rmapi_gpu_nodes[context->gpu];
    return node->live && node->gpu_id == gpu_id;
}

/* An uncached IO mapping of registers in BAR0 or BAR1 for a device-node file. */
static u32 nv_rs_rmapi_map_io(u32 gpu_id, bool bar1, u64 offset, u64 length, bool write_only,
                              s32 descriptor, u64 *address)
{
    struct file *target;
    struct nv_rs_rmapi_file *context;
    u64 io_phys = 0, user_addr;
    u32 status = 0;
    if (!address || !length || ((offset | length) & ~PAGE_MASK))
        return NV_RS_STATUS_INVALID_ARGUMENT;
    target = fget(descriptor);
    if (!target)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    context = target->private_data;
    if (!nv_rs_is_gpu_file(target) || !context || context->gpu < 0 ||
        context->gpu >= NV_RS_RMAPI_MAX_GPUS) {
        status = NV_RS_STATUS_INVALID_ARGUMENT;
    } else if (!nv_rs_rmapi_context_on_gpu(context, gpu_id)) {
        status = NV_RS_STATUS_INVALID_ARGUMENT;
    } else if (nv_rs_dyn_bar1_file_busy(context)) {
        status = NV_RS_STATUS_STATE_IN_USE;
    } else if (bar1 ? !nv_rs_gpu_slot_validate_bar1((u32)context->gpu, context->generation, offset,
                                                    length, offset, &io_phys, &user_addr)
                    : !nv_rs_gpu_slot_validate_bar0((u32)context->gpu, context->generation, offset,
                                                    length, &io_phys)) {
        status = NV_RS_STATUS_INVALID_ARGUMENT;
    } else {
        int rc;
        mutex_lock(&nv_rs_rmapi_alloc_lock);
        rc = nv_rs_file_map_insert_io(context->owner, io_phys, length,
                                      write_only ? 2 : 1, 6);
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        if (rc == 0)
            *address = io_phys;
        else if (rc == 1)
            status = NV_RS_STATUS_STATE_IN_USE;
        else
            status = NV_RS_STATUS_NO_MEMORY;
    }
    fput(target);
    return status;
}

/* Attaches a BAR0 IO mapping context (0xc361 VOLTA_USERMODE_A or 0x90e6
 * GF100_SUBDEVICE_MASTER) to a device-node file and returns BAR0 + offset. */
u32 nv_rs_rmapi_os_map_register(u32 gpu_id, u64 offset, u64 length, bool write_only,
                                s32 descriptor, u64 *address)
{
    return nv_rs_rmapi_map_io(gpu_id, false, offset, length, write_only, descriptor, address);
}

/* The same for the doorbell page in BAR1 (Hopper and later). */
u32 nv_rs_rmapi_os_map_doorbell(u32 gpu_id, u64 offset, u64 length, s32 descriptor, u64 *address)
{
    return nv_rs_rmapi_map_io(gpu_id, true, offset, length, true, descriptor, address);
}

/* Attaches a BAR1 video-memory IO mapping context (0x40 video memory / USERD) to a
 * device-node file and returns BAR1 + offset. Sub-page lengths/offsets (e.g. 0x200-byte
 * Volta USERD) are rounded to enclosing pages for remap_pfn_range while returning the exact
 * BAR1 physical offset to the caller. *owner is the owner token of the file that holds the
 * context, from the same fget: Rust keeps the frames until that file is released. */
u32 nv_rs_rmapi_os_map_video(u32 gpu_id, u64 offset, u64 length, s32 descriptor,
                             u64 *address, u64 *owner)
{
    struct file *target;
    struct nv_rs_rmapi_file *context;
    u64 aligned_off, aligned_len, io_phys = 0, user_addr = 0;
    u32 status = 0;
    if (!address || !owner || !length)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    aligned_off = offset & PAGE_MASK;
    aligned_len = PAGE_ALIGN((offset & ~PAGE_MASK) + length);
    if (!aligned_len)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    target = fget(descriptor);
    if (!target)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    context = target->private_data;
    if (!nv_rs_is_gpu_file(target) || !context || context->gpu < 0 ||
        context->gpu >= NV_RS_RMAPI_MAX_GPUS) {
        status = NV_RS_STATUS_INVALID_ARGUMENT;
    } else if (!nv_rs_rmapi_context_on_gpu(context, gpu_id)) {
        status = NV_RS_STATUS_INVALID_ARGUMENT;
    } else if (nv_rs_rmapi_gpu_nodes[context->gpu].pascal_userd_gpu && nv_rs_runtime_engines()) {
        /* Do not create an identity-window mapping before or after BAR1 takeover. */
        status = 0x56; /* NV_ERR_NOT_SUPPORTED */
    } else if (nv_rs_dyn_bar1_file_busy(context)) {
        status = NV_RS_STATUS_STATE_IN_USE;
    } else if (!nv_rs_gpu_slot_validate_bar1((u32)context->gpu, context->generation,
                                             aligned_off, aligned_len, offset,
                                             &io_phys, &user_addr)) {
        status = NV_RS_STATUS_INVALID_ARGUMENT;
    } else if (!context->owner) {
        /* No owner token: nothing could key the pin, so no record is made. */
        status = NV_RS_STATUS_INVALID_STATE;
    } else {
        int rc;
        mutex_lock(&nv_rs_rmapi_alloc_lock);
        rc = nv_rs_file_map_insert_io(context->owner, io_phys, aligned_len, 3, 2);
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        if (rc == 0) {
            *address = user_addr;
            *owner = context->owner;
        } else if (rc == 1)
            status = NV_RS_STATUS_STATE_IN_USE;
        else
            status = NV_RS_STATUS_NO_MEMORY;
    }
    fput(target);
    return status;
}

void nv_rs_rmapi_os_kernel_unmap_video(u64 address)
{
    if (address)
        iounmap((void *)(unsigned long)address);
}

/* Validates BAR1 extents and builds a page-aligned scatter table for mmap(). */
static u32 nv_rs_build_bar1_scatter(const struct nv_rs_rmapi_file *context, u64 bar1_base,
                                    const struct nv_rs_extent *extents, size_t count,
                                    struct nv_rs_io_scatter **out_sc, u64 *out_total_aligned,
                                    u64 *out_first_user_addr)
{
    struct nv_rs_io_scatter *sc;
    u64 total_aligned = 0, first_user_addr = 0;
    u32 status = 0;
    size_t i;

    if (!extents || count == 0 || count > 65536)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    sc = kvzalloc(struct_size(sc, segs, count), GFP_KERNEL_ACCOUNT);
    if (!sc)
        return NV_RS_STATUS_NO_MEMORY;
    sc->count = (u32)count;
    for (i = 0; i < count; i++) {
        u64 base = extents[i].base;
        u64 last = extents[i].last;
        u64 seg_len, raw_off, aligned_off, aligned_len, io_phys = 0, user_addr = 0;
        if (last < base || (base == 0 && last == U64_MAX)) {
            status = NV_RS_STATUS_INVALID_ARGUMENT;
            break;
        }
        seg_len = (last - base) + 1;
        if (bar1_base > U64_MAX - base) {
            status = NV_RS_STATUS_INVALID_ARGUMENT;
            break;
        }
        raw_off = bar1_base + base;
        if (seg_len > U64_MAX - raw_off) {
            status = NV_RS_STATUS_INVALID_ARGUMENT;
            break;
        }
        /* Internal segment boundaries must be page-aligned for contiguous mmap(). */
        if (count > 1) {
            if (i > 0 && (raw_off & ~PAGE_MASK)) {
                status = NV_RS_STATUS_NOT_SUPPORTED;
                break;
            }
            if (i + 1 < count && ((raw_off + seg_len) & ~PAGE_MASK)) {
                status = NV_RS_STATUS_NOT_SUPPORTED;
                break;
            }
        }
        aligned_off = raw_off & PAGE_MASK;
        aligned_len = PAGE_ALIGN((raw_off & ~PAGE_MASK) + seg_len);
        if (!aligned_len || aligned_len > U64_MAX - total_aligned) {
            status = NV_RS_STATUS_INVALID_ARGUMENT;
            break;
        }
        if (!nv_rs_gpu_slot_validate_bar1((u32)context->gpu, context->generation,
                                          aligned_off, aligned_len, raw_off,
                                          &io_phys, &user_addr)) {
            status = NV_RS_STATUS_INVALID_ARGUMENT;
            break;
        }
        sc->segs[i].io_phys = io_phys;
        sc->segs[i].io_bytes = aligned_len;
        total_aligned += aligned_len;
        sc->segs[i].end_off = total_aligned;
        if (i == 0)
            first_user_addr = user_addr;
    }
    if (status != 0) {
        kvfree(sc);
        return status;
    }
    *out_sc = sc;
    *out_total_aligned = total_aligned;
    *out_first_user_addr = first_user_addr;
    return 0;
}

/* Attaches a scatter-gather BAR1 video-memory IO mapping context (multi-segment
 * NONCONTIGUOUS/ALLOW_NONCONTIGUOUS 0x40 video memory) so mmap() maps all physical BAR1
 * segments contiguously into a single user VMA via per-segment remap_pfn_range(). */
u32 nv_rs_rmapi_os_map_video_scatter(u32 gpu_id, u64 bar1_base,
                                     const struct nv_rs_extent *extents, size_t count,
                                     s32 descriptor, u64 *address, u64 *owner)
{
    struct file *target;
    struct nv_rs_rmapi_file *context;
    struct nv_rs_io_scatter *sc = NULL;
    u64 total_aligned = 0, first_user_addr = 0;
    u32 status;

    if (!address || !owner || !extents || count == 0 || count > 65536)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    target = fget(descriptor);
    if (!target)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    context = target->private_data;
    if (!nv_rs_is_gpu_file(target) || !context || context->gpu < 0 ||
        context->gpu >= NV_RS_RMAPI_MAX_GPUS || !nv_rs_rmapi_context_on_gpu(context, gpu_id)) {
        fput(target);
        return NV_RS_STATUS_INVALID_ARGUMENT;
    }
    if (nv_rs_dyn_bar1_file_busy(context)) {
        fput(target);
        return NV_RS_STATUS_STATE_IN_USE;
    }
    if (!context->owner) {
        /* No owner token: nothing could key the pin, so no record is made. */
        fput(target);
        return NV_RS_STATUS_INVALID_STATE;
    }
    status = nv_rs_build_bar1_scatter(context, bar1_base, extents, count, &sc,
                                      &total_aligned, &first_user_addr);
    if (status == 0) {
        int rc;
        mutex_lock(&nv_rs_rmapi_alloc_lock);
        rc = nv_rs_file_map_insert_io_scatter(context->owner, sc, total_aligned, 3, 2);
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        if (rc == 0) {
            *address = first_user_addr;
            *owner = context->owner;
            sc = NULL; /* ownership transferred to FileMappingLedger */
        } else if (rc == 1) {
            status = NV_RS_STATUS_STATE_IN_USE;
        } else {
            status = NV_RS_STATUS_NO_MEMORY;
        }
    }
    if (sc)
        kvfree(sc);
    fput(target);
    return status;
}

static bool nv_rs_userd_block_available_locked(u32 gpu_id, u32 block, u64 owner)
{
    const struct nv_rs_rmapi_file *context;

    list_for_each_entry(context, &nv_rs_rmapi_userd_files, userd_link) {
        if (context->userd_gpu_id == gpu_id && context->userd_block == block &&
            (!context->userd_map_refs ||
             (u64)(unsigned long)context->userd_control->private_data != owner))
            return false;
    }
    return true;
}

bool nv_rs_rmapi_userd_block_available(u32 gpu_id, u32 block, u64 owner)
{
    bool available;

    mutex_lock(&nv_rs_rmapi_userd_lock);
    available = nv_rs_userd_block_available_locked(gpu_id, block, owner);
    mutex_unlock(&nv_rs_rmapi_userd_lock);
    return available;
}

static bool nv_rs_rmapi_userd_admitted_locked(struct nv_rs_rmapi_file *context, u32 gpu_id)
{
    struct nv_rs_rmapi_gpu_node *node = &nv_rs_rmapi_gpu_nodes[context->gpu];
    unsigned long flags;
    bool live;

    spin_lock_irqsave(&nv_rs_rmapi_gpu_dev_lock, flags);
    live = node->live && node->generation == context->generation &&
        node->gpu_id == gpu_id && node->userd_runtime_live;
    spin_unlock_irqrestore(&nv_rs_rmapi_gpu_dev_lock, flags);
    return live;
}

u32 nv_rs_rmapi_os_map_pascal_userd(u32 gpu_id, u64 offset, u64 length, s32 descriptor,
                                   u64 owner, u32 block, u64 *address, u64 *cookie)
{
    struct nv_rs_rmapi_file *source = (struct nv_rs_rmapi_file *)(unsigned long)owner;
    struct nv_rs_rmapi_file *context;
    struct file *target;
    u64 io_phys, user_addr;
    u32 status = NV_RS_STATUS_INVALID_ARGUMENT;

    if (!source || source->gpu != -1 || PAGE_SIZE != 4096 || !address || !cookie ||
        !length || length > 0x200 - (offset & 0x1ff) ||
        (offset & PAGE_MASK) != 0x200000ULL + (u64)block * PAGE_SIZE)
        return status;
    target = fget(descriptor);
    if (!target)
        return status;
    if (!nv_rs_is_gpu_file(target))
        goto put;
    context = target->private_data;
    /* Libcuda can open a dedicated GPU file without REGISTER_FD. Pin its
     * verified RM owner only after validating the GPU, generation and BAR1. */
    if (!context || (context->control && context->control != source->file) ||
        nv_rs_dyn_bar1_file_busy(context) ||
        !nv_rs_rmapi_context_on_gpu(context, gpu_id) ||
        !nv_rs_gpu_slot_validate_bar1((u32)context->gpu, context->generation,
                                     offset & PAGE_MASK, PAGE_SIZE, offset,
                                     &io_phys, &user_addr) ||
        !IS_ALIGNED(io_phys, PAGE_SIZE))
        goto put;

    mutex_lock(&nv_rs_rmapi_userd_lock);
    if (!nv_rs_rmapi_userd_admitted_locked(context, gpu_id))
        goto unlock;
    if (context->userd_pgoff) {
        /* The same file and live generation were validated above. The whole
         * page is shared, so the pinned owner and block must also match.
         * A cookie undergoing a zap cannot be reused. */
        if (!context->userd_map_refs || context->userd_map_refs == U32_MAX ||
            context->userd_control != source->file ||
            context->userd_gpu_id != gpu_id || context->userd_block != block) {
            goto unlock;
        } else {
            context->userd_map_refs++;
            *address = user_addr;
            *cookie = context->userd_pgoff;
            status = 0;
        }
    } else if (nv_rs_rmapi_userd_last_pgoff < (MAX_LFS_FILESIZE >> PAGE_SHIFT) - 1 &&
               nv_rs_userd_block_available_locked(gpu_id, block, owner)) {
        int rc;

        mutex_lock(&nv_rs_rmapi_alloc_lock);
        rc = nv_rs_file_map_insert_io(context->owner, io_phys, PAGE_SIZE, 3, 2);
        if (!rc) {
            /* The GPU file survives all its VMAs. Keep the owner token unique
             * until that file goes away, even if its descriptor was closed. */
            context->userd_control = get_file(source->file);
            context->userd_gpu_id = gpu_id;
            context->userd_block = block;
            context->userd_map_refs = 1;
            context->userd_file = true;
            context->userd_pgoff = ++nv_rs_rmapi_userd_last_pgoff;
            list_add_tail(&context->userd_link, &nv_rs_rmapi_userd_files);
            *address = user_addr;
            *cookie = context->userd_pgoff;
            status = 0;
        }
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
    }
unlock:
    mutex_unlock(&nv_rs_rmapi_userd_lock);
put:
    fput(target);
    return status;
}

static u32 nv_rs_rmapi_alloc_ensure_kernel_locked(struct nv_rs_rmapi_alloc *alloc)
{
    if (!alloc->kernel) {
        alloc->kernel = nv_rs_rmapi_kernel_map_pages(alloc);
        if (!alloc->kernel)
            return NV_RS_STATUS_NO_MEMORY;
    }
    return 0;
}

static struct pci_dev *nv_rs_rmapi_gpu_pci_get(u32 gpu_id)
{
    unsigned long flags;
    struct pci_dev *pdev = NULL;
    int i;

    spin_lock_irqsave(&nv_rs_rmapi_gpu_dev_lock, flags);
    for (i = 0; i < NV_RS_RMAPI_MAX_GPUS; i++) {
        if (nv_rs_rmapi_gpu_nodes[i].live &&
            nv_rs_rmapi_gpu_nodes[i].gpu_id == gpu_id &&
            nv_rs_rmapi_gpu_nodes[i].pdev) {
            pdev = pci_dev_get(nv_rs_rmapi_gpu_nodes[i].pdev);
            break;
        }
    }
    spin_unlock_irqrestore(&nv_rs_rmapi_gpu_dev_lock, flags);
    return pdev;
}

/* Kernel-mode NvRmMapMemory (NVOS33, caller.is_kernel()) for system memory:
 * lazily vmaps the pages and returns the kernel virtual address + offset.
 * Callers must retain an allocation reference while using the returned address. */
u32 nv_rs_rmapi_os_kernel_map_va(u64 token, u64 offset, u64 length, u64 *address)
{
    struct nv_rs_rmapi_alloc *alloc;
    u64 total;
    u32 rc = 0;

    if (!address || !length)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    alloc = nv_rs_rmapi_alloc_find(token);
    if (!alloc) {
        rc = NV_RS_STATUS_INVALID_ARGUMENT;
    } else {
        total = alloc->count << PAGE_SHIFT;
        if (offset > total || length > total - offset) {
            rc = NV_RS_STATUS_INVALID_ARGUMENT;
        } else {
            rc = nv_rs_rmapi_alloc_ensure_kernel_locked(alloc);
            if (!rc)
                *address = (u64)(uintptr_t)((u8 *)alloc->kernel + offset);
        }
    }
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    return rc;
}

/* Kernel-mode NvRmMapMemory (NVOS33) for BAR0 register windows (e.g. DispSfUser
 * and NvDisplay Core/Window/Cursor channels mapped by stock nvidia-modeset.ko). */
u32 nv_rs_rmapi_os_kernel_map_register(u32 gpu_id, u64 offset, u64 length, u64 *address)
{
    struct pci_dev *pdev;
    resource_size_t bar0_start, bar0_len;
    void __iomem *va;
    u32 rc = 0;

    if (!address || !length)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    pdev = nv_rs_rmapi_gpu_pci_get(gpu_id);
    if (!pdev)
        return NV_RS_STATUS_OBJECT_NOT_FOUND;
    bar0_start = pci_resource_start(pdev, 0);
    bar0_len = pci_resource_len(pdev, 0);
    if (!bar0_start || offset > (u64)bar0_len || length > (u64)bar0_len - offset) {
        rc = NV_RS_STATUS_INVALID_ARGUMENT;
        goto out_put;
    }
    va = ioremap(bar0_start + offset, length);
    if (!va) {
        rc = NV_RS_STATUS_NO_MEMORY;
        goto out_put;
    }
    *address = (u64)(uintptr_t)va;
out_put:
    pci_dev_put(pdev);
    return rc;
}

/* Kernel-mode NvRmMapMemory (NVOS33) for BAR1 video memory (ioremap_wc). */
u32 nv_rs_rmapi_os_kernel_map_video(u32 gpu_id, u64 offset, u64 length, u64 *address)
{
    struct pci_dev *pdev;
    resource_size_t bar1_start, bar1_len;
    void __iomem *va;
    u32 rc = 0;

    if (!address || !length)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    pdev = nv_rs_rmapi_gpu_pci_get(gpu_id);
    if (!pdev)
        return NV_RS_STATUS_OBJECT_NOT_FOUND;
    bar1_start = pci_resource_start(pdev, nv_rs_pci_bar_index(pdev, 1));
    bar1_len = pci_resource_len(pdev, nv_rs_pci_bar_index(pdev, 1));
    if (!bar1_start || offset > (u64)bar1_len || length > (u64)bar1_len - offset) {
        rc = NV_RS_STATUS_INVALID_ARGUMENT;
        goto out_put;
    }
    va = ioremap_wc(bar1_start + offset, length);
    if (!va) {
        rc = NV_RS_STATUS_NO_MEMORY;
        goto out_put;
    }
    *address = (u64)(uintptr_t)va;
out_put:
    pci_dev_put(pdev);
    return rc;
}

u32 nv_rs_rmapi_os_kernel_video_phys(u32 gpu_id, u64 offset, u64 length, u64 *phys_out)
{
    struct pci_dev *pdev;
    resource_size_t bar1_start, bar1_len;
    u32 rc = 0;

    if (!phys_out || !length)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    pdev = nv_rs_rmapi_gpu_pci_get(gpu_id);
    if (!pdev)
        return NV_RS_STATUS_OBJECT_NOT_FOUND;
    bar1_start = pci_resource_start(pdev, nv_rs_pci_bar_index(pdev, 1));
    bar1_len = pci_resource_len(pdev, nv_rs_pci_bar_index(pdev, 1));
    if (!bar1_start || offset > (u64)bar1_len || length > (u64)bar1_len - offset) {
        rc = NV_RS_STATUS_INVALID_ARGUMENT;
        goto out_put;
    }
    *phys_out = (u64)bar1_start + offset;
out_put:
    pci_dev_put(pdev);
    return rc;
}

/* Syncs any active `needs_sync` streaming DMA mapping covering the physical page at `offset`
 * of `alloc` that was not already synced by the direct `alloc` pass for `synced_gpu_id`:
 * - an aliasing `struct nv_rs_rmapi_alloc` sharing the same physical PFN,
 * - a `needs_sync` mapping on `alloc` belonging to a different `gpu_id`, or
 * - a per-page `needs_sync` mapping on `alloc` that mapped the same PFN at another index.
 *
 * Allocation-free (cannot fail with -ENOMEM) and O(1) when `!nv_rs_dma_reg_has_any_needs_sync()`.
 * Caller holds `nv_rs_rmapi_alloc_lock` and has already checked pending DMA unmaps on `alloc`. */
static void nv_rs_rmapi_sync_bounced_page_locked(struct nv_rs_rmapi_alloc *alloc,
                                                 const struct nv_rs_dma_sync_ctx *direct,
                                                 u64 offset, u64 length, bool for_device)
{
    u64 page_idx, in_page_off;
    unsigned long target_pfn;
    size_t idx, len;

    if (!alloc || alloc->external_dma || !length || !nv_rs_dma_reg_has_any_needs_sync())
        return;
    page_idx = offset >> PAGE_SHIFT;
    in_page_off = offset & ~PAGE_MASK;
    if (page_idx >= alloc->count || length > PAGE_SIZE - in_page_off)
        return;
    target_pfn = page_to_pfn(alloc->pages[page_idx]);

    len = nv_rs_dma_reg_slot_len();
    for (idx = 0; idx < len; idx++) {
        void *other_alloc_ptr = NULL;
        void *other_dev_ptr = NULL;
        void *other_dm_ptr = NULL;
        bool other_needs_sync = false;
        struct nv_rs_rmapi_alloc *other_alloc;
        struct nv_rs_rmapi_dma_map *other_dm;
        u64 other_pg, limit;
        bool per_page = false;

        if (!nv_rs_dma_reg_entry_at(idx, &other_alloc_ptr, &other_dev_ptr,
                                    &other_dm_ptr, &other_needs_sync))
            continue;
        if (!other_needs_sync)
            continue;
        other_alloc = other_alloc_ptr;
        other_dm = other_dm_ptr;
        if (!other_alloc || !other_dm || other_alloc->external_dma ||
            other_dm->coherent || !other_alloc->count)
            continue;

        /* Skip if the direct `nv_rs_dma_reg_for_each_alloc(alloc, ...)` pass already synced
         * this exact mapping and page index. */
        if (other_alloc == alloc && (!direct->filter_gpu || other_dm->gpu_id == direct->gpu_id)) {
            if (other_dm->sg_mapped)
                continue;
            if (other_dm->map_bytes) {
                if (other_dm->count && other_dm->encoded[0] && offset < other_dm->map_bytes)
                    continue;
            } else if (other_dm->contiguous) {
                if (other_dm->count && other_dm->encoded[0])
                    continue;
            } else if (page_idx < other_dm->count && other_dm->encoded[page_idx]) {
                continue;
            }
        }

        if (other_dm->sg_mapped) {
            limit = other_alloc->count;
        } else if (other_dm->map_bytes) {
            u64 mapped_pages = other_dm->map_bytes >> PAGE_SHIFT;

            if (!other_dm->count || !other_dm->encoded[0] || !mapped_pages)
                continue;
            limit = mapped_pages < other_alloc->count ? mapped_pages : other_alloc->count;
        } else if (other_dm->contiguous) {
            if (!other_dm->count || !other_dm->encoded[0])
                continue;
            limit = other_alloc->count;
        } else {
            if (other_dm->mapped_pages_count == 0)
                continue;
            if (target_pfn < other_dm->mapped_min_pfn || target_pfn > other_dm->mapped_max_pfn)
                continue;
            if (other_dm->sorted_mapped_pfns &&
                other_dm->sorted_mapped_gen == other_dm->mapped_pfn_gen &&
                !nv_rs_pfn_in_sorted(other_dm->sorted_mapped_pfns,
                                     other_dm->sorted_mapped_count, target_pfn))
                continue;
            limit = other_dm->count < other_alloc->count ? other_dm->count : other_alloc->count;
            per_page = true;
        }

        if (!per_page) {
            nv_rs_rmapi_alloc_ensure_pfn_bounds(other_alloc);
            if (target_pfn < other_alloc->min_pfn || target_pfn > other_alloc->max_pfn)
                continue;
            if (other_alloc->sorted_pfns &&
                !nv_rs_pfn_in_sorted(other_alloc->sorted_pfns,
                                     other_alloc->sorted_pfn_count, target_pfn))
                continue;
        }

        if (other_alloc == alloc && page_idx < limit &&
            (!per_page || other_dm->encoded[page_idx])) {
            struct nv_rs_dma_sync_ctx alias_ctx = {
                .offset = offset,
                .length = length,
                .gpu_id = other_dm->gpu_id,
                .filter_gpu = false,
                .dir = DMA_BIDIRECTIONAL,
            };
            nv_rs_dma_sync_range(other_dm, &alias_ctx, for_device);
            return;
        }

        for (other_pg = 0; other_pg < limit; other_pg++) {
            if ((other_pg & 0xfff) == 0xfff)
                cond_resched();
            if (per_page && !other_dm->encoded[other_pg])
                continue;
            if (page_to_pfn(other_alloc->pages[other_pg]) == target_pfn) {
                struct nv_rs_dma_sync_ctx alias_ctx = {
                    .offset = (other_pg << PAGE_SHIFT) + in_page_off,
                    .length = length,
                    .gpu_id = other_dm->gpu_id,
                    .filter_gpu = false,
                    .dir = DMA_BIDIRECTIONAL,
                };
                nv_rs_dma_sync_range(other_dm, &alias_ctx, for_device);
                return;
            }
        }
    }
}

static void nv_rs_rmapi_sync_bounced_range_locked(struct nv_rs_rmapi_alloc *alloc,
                                                  const struct nv_rs_dma_sync_ctx *direct,
                                                  bool for_device)
{
    u64 offset = direct->offset, remaining = direct->length;

    if (!nv_rs_dma_reg_has_any_needs_sync())
        return;
    while (remaining) {
        u64 chunk = min_t(u64, remaining, PAGE_SIZE - (offset & ~PAGE_MASK));

        nv_rs_rmapi_sync_bounced_page_locked(alloc, direct, offset, chunk, for_device);
        offset += chunk;
        remaining -= chunk;
    }
}

u32 nv_rs_rmapi_os_kernel_read_u64_status(u32 gpu_id, u64 token, u64 offset, u64 *val_out)
{
    struct nv_rs_rmapi_alloc *alloc;
    u64 total;
    u32 rc = 0;

    if (!val_out || (offset & 7))
        return NV_RS_STATUS_INVALID_ARGUMENT;
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    alloc = nv_rs_rmapi_alloc_find(token);
    if (!alloc) {
        rc = NV_RS_STATUS_OBJECT_NOT_FOUND;
    } else if (alloc->external_dma) {
        rc = NV_RS_STATUS_INVALID_ARGUMENT;
    } else {
        total = alloc->count << PAGE_SHIFT;
        if (offset > total || 8 > total - offset) {
            rc = NV_RS_STATUS_INVALID_ARGUMENT;
        } else {
            int pend = nv_rs_rmapi_has_pending_dma_unmap_locked(alloc, offset >> PAGE_SHIFT, 1);

            if (pend < 0) {
                rc = NV_RS_STATUS_NO_MEMORY;
            } else if (pend > 0) {
                rc = NV_RS_STATUS_BUSY_RETRY;
            } else {
                rc = nv_rs_rmapi_alloc_ensure_kernel_locked(alloc);
                if (!rc) {
                    struct nv_rs_dma_sync_ctx sync_ctx = {
                        .offset = offset,
                        .length = 8,
                        .gpu_id = gpu_id,
                        .filter_gpu = gpu_id != 0,
                        .dir = DMA_BIDIRECTIONAL,
                    };
                    nv_rs_dma_reg_for_each_alloc(alloc, nv_rs_dma_sync_range_cpu, &sync_ctx);
                    nv_rs_rmapi_sync_bounced_page_locked(alloc, &sync_ctx, offset, 8, false);
                    *val_out = READ_ONCE(*(volatile u64 *)((u8 *)alloc->kernel + offset));
                }
            }
        }
    }
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    return rc;
}

u32 nv_rs_rmapi_os_kernel_read_u32_status(u32 gpu_id, u64 token, u64 offset, u32 *val_out)
{
    struct nv_rs_rmapi_alloc *alloc;
    u64 total;
    u32 rc = 0;

    if (!val_out || (offset & 3))
        return NV_RS_STATUS_INVALID_ARGUMENT;
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    alloc = nv_rs_rmapi_alloc_find(token);
    if (!alloc) {
        rc = NV_RS_STATUS_OBJECT_NOT_FOUND;
    } else if (alloc->external_dma) {
        rc = NV_RS_STATUS_INVALID_ARGUMENT;
    } else {
        total = alloc->count << PAGE_SHIFT;
        if (offset > total || 4 > total - offset) {
            rc = NV_RS_STATUS_INVALID_ARGUMENT;
        } else {
            int pend = nv_rs_rmapi_has_pending_dma_unmap_locked(alloc, offset >> PAGE_SHIFT, 1);

            if (pend < 0) {
                rc = NV_RS_STATUS_NO_MEMORY;
            } else if (pend > 0) {
                rc = NV_RS_STATUS_BUSY_RETRY;
            } else {
                rc = nv_rs_rmapi_alloc_ensure_kernel_locked(alloc);
                if (!rc) {
                    struct nv_rs_dma_sync_ctx sync_ctx = {
                        .offset = offset,
                        .length = 4,
                        .gpu_id = gpu_id,
                        .filter_gpu = gpu_id != 0,
                        .dir = DMA_BIDIRECTIONAL,
                    };
                    nv_rs_dma_reg_for_each_alloc(alloc, nv_rs_dma_sync_range_cpu, &sync_ctx);
                    nv_rs_rmapi_sync_bounced_page_locked(alloc, &sync_ctx, offset, 4, false);
                    *val_out = READ_ONCE(*(volatile u32 *)((u8 *)alloc->kernel + offset));
                }
            }
        }
    }
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    return rc;
}

/* Legacy 64-bit read (`gpu_id = 0` syncs without a GPU filter). Safe against stale
 * bounce-buffer overwrite because DMA mapping admission enforces non-coherent/bounced
 * exclusivity on both pinned and unpinned allocations (at most one non-coherent/bounced
 * mapping, never mixed with coherent or other bounced mappings). */
u32 nv_rs_rmapi_os_kernel_read_u64(u64 token, u64 offset, u64 *val_out)
{
    return nv_rs_rmapi_os_kernel_read_u64_status(0, token, offset, val_out);
}

void nv_rs_rmapi_os_kernel_unmap_io(u64 address)
{
    if (address)
        iounmap((void __iomem *)(uintptr_t)address);
}

/* Mark dead before releasing the fault lock, but keep the cookie and block
 * reserved until the zap completes. The revoke mutex pins the context against
 * file release and excludes parallel zaps. Entry and exit hold USERD lock. */
static void nv_rs_rmapi_revoke_userd_locked(struct nv_rs_rmapi_file *context)
{
    struct file *control = context->userd_control;
    loff_t start = (loff_t)context->userd_pgoff << PAGE_SHIFT;

    context->userd_map_refs = 0;
    mutex_unlock(&nv_rs_rmapi_userd_lock);
    unmap_mapping_range(context->file->f_mapping, start, PAGE_SIZE, 1);
    mutex_lock(&nv_rs_rmapi_userd_lock);

    mutex_lock(&nv_rs_rmapi_alloc_lock);
    nv_rs_file_map_remove(context->owner); /* USERD entries are IO-only. */
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    list_del_init(&context->userd_link);
    context->userd_pgoff = 0;
    context->userd_control = NULL;
    fput(control);
}

void nv_rs_rmapi_os_unmap_pascal_userd(u64 cookie)
{
    struct nv_rs_rmapi_file *context;

    mutex_lock(&nv_rs_rmapi_userd_revoke_lock);
    mutex_lock(&nv_rs_rmapi_userd_lock);
    list_for_each_entry(context, &nv_rs_rmapi_userd_files, userd_link) {
        if (context->userd_pgoff == cookie) {
            if (--context->userd_map_refs == 0)
                nv_rs_rmapi_revoke_userd_locked(context);
            break;
        }
    }
    mutex_unlock(&nv_rs_rmapi_userd_lock);
    mutex_unlock(&nv_rs_rmapi_userd_revoke_lock);
}

static void nv_rs_rmapi_revoke_gpu_userd(int minor, u32 generation)
{
    struct nv_rs_rmapi_file *context, *next;

    mutex_lock(&nv_rs_rmapi_userd_revoke_lock);
    mutex_lock(&nv_rs_rmapi_userd_lock);
    list_for_each_entry_safe(context, next, &nv_rs_rmapi_userd_files, userd_link) {
        if (context->gpu == minor && context->generation == generation)
            nv_rs_rmapi_revoke_userd_locked(context);
    }
    mutex_unlock(&nv_rs_rmapi_userd_lock);
    mutex_unlock(&nv_rs_rmapi_userd_revoke_lock);
}

/* Runtime stop can leave the PCI node registered. Close admission before
 * dropping the fault lock for any zaps, including on the lost PM path. */
void nv_rs_rmapi_revoke_runtime_userd(u32 gpu_id, bool pm_lost)
{
    struct nv_rs_rmapi_file *context, *next;
    unsigned long flags;
    int i;

    mutex_lock(&nv_rs_rmapi_userd_revoke_lock);
    mutex_lock(&nv_rs_rmapi_userd_lock);
    spin_lock_irqsave(&nv_rs_rmapi_gpu_dev_lock, flags);
    for (i = 0; i < NV_RS_RMAPI_MAX_GPUS; i++) {
        struct nv_rs_rmapi_gpu_node *node = &nv_rs_rmapi_gpu_nodes[i];

        if (node->live && node->gpu_id == gpu_id) {
            node->userd_runtime_live = false;
            node->userd_pm_lost |= pm_lost;
        }
    }
    spin_unlock_irqrestore(&nv_rs_rmapi_gpu_dev_lock, flags);
    list_for_each_entry_safe(context, next, &nv_rs_rmapi_userd_files, userd_link) {
        if (context->userd_gpu_id == gpu_id)
            nv_rs_rmapi_revoke_userd_locked(context);
    }
    mutex_unlock(&nv_rs_rmapi_userd_lock);
    mutex_unlock(&nv_rs_rmapi_userd_revoke_lock);
    nv_rs_rmapi_revoke_dyn_bar1_runtime(gpu_id, pm_lost);
}

/* Only a successful runtime activation opens admission. PM resume clears the
 * lost latch after BAR0 verification, but does not publish an old runtime. */
void nv_rs_rmapi_runtime_userd_ready(u32 gpu_id, bool verified_pm_resume)
{
    unsigned long flags;
    int i;

    mutex_lock(&nv_rs_rmapi_userd_revoke_lock);
    mutex_lock(&nv_rs_rmapi_userd_lock);
    spin_lock_irqsave(&nv_rs_rmapi_gpu_dev_lock, flags);
    for (i = 0; i < NV_RS_RMAPI_MAX_GPUS; i++) {
        struct nv_rs_rmapi_gpu_node *node = &nv_rs_rmapi_gpu_nodes[i];

        if (!node->live || node->gpu_id != gpu_id)
            continue;
        if (verified_pm_resume)
            node->dyn_bar1_pm_lost = false;
        if (!node->pascal_userd_gpu)
            continue;
        if (verified_pm_resume)
            node->userd_pm_lost = false;
        else if (!node->userd_pm_lost)
            node->userd_runtime_live = true;
    }
    spin_unlock_irqrestore(&nv_rs_rmapi_gpu_dev_lock, flags);
    mutex_unlock(&nv_rs_rmapi_userd_lock);
    mutex_unlock(&nv_rs_rmapi_userd_revoke_lock);
}

/* Returns the init-namespace TGID (stable across PID namespaces) for TSG nice tracking. */
u32 nv_rs_current_tgid(void);
u32 nv_rs_current_tgid(void)
{
    return (u32)task_tgid_nr(current);
}

/* Returns the group leader's monotonic boot start time for PID-reuse detection. */
u64 nv_rs_current_start_time(void);
u64 nv_rs_current_start_time(void)
{
    u64 start_time = 0;

    rcu_read_lock();
    if (!nv_rs_sample_tg_meta_rcu(nv_rs_current_tg_leader_rcu(), &start_time, NULL, NULL,
                                  NULL, NULL, 0, NULL))
        start_time = nv_rs_current_tg_leader_rcu()->start_boottime;
    rcu_read_unlock();
    return start_time;
}

bool nv_rs_os_capable_nice(void);
bool nv_rs_os_capable_nice(void)
{
    return capable(CAP_SYS_NICE);
}

bool nv_rs_current_has_desktop_cap(void);
bool nv_rs_current_has_desktop_cap(void)
{
    bool has_cap = false;

    rcu_read_lock();
    if (!nv_rs_sample_tg_meta_rcu(nv_rs_current_tg_leader_rcu(), NULL, NULL, NULL, NULL,
                                  NULL, 0, &has_cap)) {
        const struct cred *cred = __task_cred(current);
        has_cap = cred && cred->user_ns == &init_user_ns &&
                  (cap_raised(cred->cap_effective, CAP_SYS_NICE) ||
                   cap_raised(cred->cap_effective, CAP_SYS_ADMIN));
    }
    rcu_read_unlock();
    return has_cap;
}

int nv_rs_current_nice(void);
int nv_rs_current_nice(void)
{
    s32 nice = 0;

    rcu_read_lock();
    if (!nv_rs_sample_tg_meta_rcu(nv_rs_current_tg_leader_rcu(), NULL, &nice, NULL, NULL,
                                  NULL, 0, NULL))
        nice = task_nice(current);
    rcu_read_unlock();
    return (int)nice;
}

u32 nv_rs_current_uid(void);
u32 nv_rs_current_uid(void)
{
    u32 uid = (u32)-1;

    rcu_read_lock();
    if (!nv_rs_sample_tg_meta_rcu(nv_rs_current_tg_leader_rcu(), NULL, NULL, &uid, NULL,
                                  NULL, 0, NULL)) {
        const struct cred *cred = __task_cred(current);
        uid = cred ? from_kuid_munged(&init_user_ns, cred->uid) : (u32)-1;
    }
    rcu_read_unlock();
    return uid;
}

void nv_rs_current_comm(u8 *out, size_t len);
void nv_rs_current_comm(u8 *out, size_t len)
{
    if (!out || !len)
        return;
    memset(out, 0, len);
    rcu_read_lock();
    if (!nv_rs_sample_tg_meta_rcu(nv_rs_current_tg_leader_rcu(), NULL, NULL, NULL, NULL,
                                  out, len, NULL)) {
        size_t n = min_t(size_t, len - 1, TASK_COMM_LEN - 1);
        task_lock(current);
        memcpy(out, current->comm, n);
        task_unlock(current);
        out[n] = '\0';
    }
    rcu_read_unlock();
}

/* The release of GPU-cacheable system memory. The original writes 1 to the BAR0
 * registers 0x70000, 0x70010 and 0x70004 and polls each; that needs the GPU's register
 * mapping, which these nodes do not have. Counted, nothing else. */
void nv_rs_rmapi_os_flush_gpu_cache(void)
{
    nv_rs_rmapi_gpu_cache_flushes++;
}

/* Resolves a POSIX fd belonging to the calling process to the `owner` token of the
 * `/dev/nvidiactl` file it refers to, or 0 if invalid or not a control node file.
 * Caller holds nv_rs_rmapi_lock, preventing concurrent release of that owner. */
/* The owner token of the nvidia_rs file `descriptor` (0: not one of ours), only of the control
 * node when `control_only`. */
static u64 nv_rs_rmapi_fd_owner(s32 descriptor, bool control_only)
{
    struct file *target;
    struct nv_rs_rmapi_file *context;
    u64 owner = 0;
    if (descriptor < 0)
        return 0;
    target = fget(descriptor);
    if (target) {
        context = target->private_data;
        if (target->f_op == &nv_rs_rmapi_operations && context &&
            (!control_only || context->gpu < 0))
            owner = context->owner;
        fput(target);
    }
    return owner;
}

u64 nv_rs_rmapi_os_ctl_fd_owner(s32 descriptor);
u64 nv_rs_rmapi_os_ctl_fd_owner(s32 descriptor)
{
    return nv_rs_rmapi_fd_owner(descriptor, true);
}

/* The init-namespace TGID `pid` as the calling task's PID namespace sees it
 * (stock os_find_ns_pid: pid_vnr), or 0 when that namespace cannot see it. */
u32 nv_rs_rmapi_os_ns_pid(u32 pid);
u32 nv_rs_rmapi_os_ns_pid(u32 pid)
{
    struct pid *p;
    pid_t vnr = 0;
    if (pid == 0 || pid > (u32)PID_MAX_LIMIT)
        return 0;
    rcu_read_lock();
    p = find_pid_ns((pid_t)pid, &init_pid_ns);
    if (p)
        vnr = pid_vnr(p);
    rcu_read_unlock();
    return vnr > 0 ? (u32)vnr : 0;
}

/* Validates and retains a `/dev/nvidia-caps` file descriptor for `expected_minor`, matching
 * stock `osRmCapAcquire` / `nv_cap_validate_and_dup_fd` (os.c:4992-5073, nv-caps.c:506-559).
 * Returns 0 (NV_OK) with a retained `struct file *` token in `*token_out`, 0x56
 * (NV_ERR_NOT_SUPPORTED) when `nvidia-caps` is not registered, 0x1f (NV_ERR_INVALID_ARGUMENT)
 * for an unknown minor, or 0x1b (NV_ERR_INSUFFICIENT_PERMISSIONS) when `fd` fails validation. */
u32 nv_rs_rmapi_os_acquire_cap(u32 expected_minor, s32 fd, u64 *token_out);
u32 nv_rs_rmapi_os_acquire_cap(u32 expected_minor, s32 fd, u64 *token_out)
{
#ifdef CONFIG_PROC_FS
    struct file *file;
    struct inode *inode;

    if (token_out)
        *token_out = 0;
    if (expected_minor != NV_RS_CAP_MINOR_MIG_CONFIG &&
        expected_minor != NV_RS_CAP_MINOR_MIG_MONITOR)
        return 0x1fu; /* NV_ERR_INVALID_ARGUMENT */
    if (!nv_rs_caps_registered)
        return 0x56u; /* NV_ERR_NOT_SUPPORTED */
    if (!token_out || fd < 0)
        return 0x1bu; /* NV_ERR_INSUFFICIENT_PERMISSIONS */
    file = fget((unsigned int)fd);
    if (!file)
        return 0x1bu; /* NV_ERR_INSUFFICIENT_PERMISSIONS */
    inode = file_inode(file);
    if (!inode || file->f_op != &nv_rs_caps_fops || iminor(inode) != expected_minor) {
        fput(file);
        return 0x1bu; /* NV_ERR_INSUFFICIENT_PERMISSIONS */
    }
    *token_out = (u64)(uintptr_t)file;
    return 0u;
#else
    (void)expected_minor;
    (void)fd;
    if (token_out)
        *token_out = 0;
    return 0x56u; /* NV_ERR_NOT_SUPPORTED */
#endif
}

/* Releases a `struct file *` token previously retained by `nv_rs_rmapi_os_acquire_cap`
 * (stock `osRmCapRelease`, os.c:4894-4905). */
void nv_rs_rmapi_os_release_cap(u64 token);
void nv_rs_rmapi_os_release_cap(u64 token)
{
#ifdef CONFIG_PROC_FS
    struct file *file = (struct file *)(uintptr_t)token;
    if (file)
        fput(file);
#else
    (void)token;
#endif
}

static int nv_rs_rmapi_open(struct inode *inode, struct file *file)
{
    struct nv_rs_rmapi_file *context;
#ifndef NV_RS_PCI_TEST_EDU
    if (!nv_rs_rmapi_driver_version_supported())
        return -EPROTO;
#endif
    if (!compat_chardev_major && imajor(inode) == (unsigned int)NV_RS_NV_MAJOR &&
        !smp_load_acquire(&nv_rs_std_major_ready))
        return -ENODEV;
    context = nv_rs_rmapi_context(file, -1);
    if (!context)
        return -ENOMEM;
    file->private_data = context;
    return nonseekable_open(inode, file);
}

/* Called from RM_CONTROL with nv_rs_rmapi_lock held, which pins read32 and cookie. */
bool nv_rs_rmapi_gp104_ce_config(u32 gpu_id, u32 *value)
{
    unsigned int i;

    for (i = 0; i < NV_RS_RMAPI_MAX_GPUS; i++) {
        struct nv_rs_rmapi_gpu_node *node = &nv_rs_rmapi_gpu_nodes[i];

        if (node->live && node->gpu_id == gpu_id && node->read32)
            return node->read32(node->cookie, 0x104034, value) == 0;
    }
    return false;
}

/* The registers the original's attach and copy-engine load read for the controls this node
 * answers (the Rust side lists them: the fuse and Jtag status words and the eleven PCE-LCE
 * mapping words of the copy engines). Read once per GPU, at the first
 * open of its device node, through the reader the PCI driver registered. Nothing is
 * written. A failed or missing read leaves the dependent control unavailable. Caller
 * holds nv_rs_rmapi_lock, which also keeps the GPU from being removed meanwhile. */
static void nv_rs_rmapi_read_attach_registers(struct nv_rs_rmapi_gpu_node *node, int gpu)
{
    u32 values[NV_RS_RMAPI_ATTACH_REGISTERS];
    u32 count = nv_rs_rmapi_attach_register_count(), index;
    if (!node->read32 || count > NV_RS_RMAPI_ATTACH_REGISTERS ||
        !nv_rs_rmapi_gpu_needs_registers(nv_rs_rmapi_state, gpu))
        return;
    for (index = 0; index < count; index++) {
        bool optional = false;
        u32 offset = nv_rs_rmapi_attach_register(nv_rs_rmapi_state, gpu, index, &optional);
        if (node->read32(node->cookie, offset, &values[index])) {
            if (!optional)
                return;
            /* The temperature: no reading; the other words still publish. */
            values[index] = U32_MAX;
        }
    }
    nv_rs_rmapi_gpu_attach_registers(nv_rs_rmapi_state, gpu, values, count);
}

/* Device node. The open succeeds without engine initialization and attaches the GPU: it is
 * then listed as attached and device objects can be made on it, but only the controls that
 * need no engine state answer (see the implementation notes). The original runs the whole
 * adapter initialization here and fails the open without it. */
static int nv_rs_rmapi_gpu_open_index(int gpu, struct inode *inode, struct file *file)
{
    struct nv_rs_rmapi_gpu_node *node;
    struct nv_rs_rmapi_file *context;
    struct nv_rs_gpu_owner *owner = NULL;
    int result;
#ifndef NV_RS_PCI_TEST_EDU
    if (!nv_rs_rmapi_driver_version_supported())
        return -EPROTO;
#endif
    if (gpu < 0 || gpu >= NV_RS_RMAPI_MAX_GPUS)
        return -ENODEV;
    node = &nv_rs_rmapi_gpu_nodes[gpu];
    context = nv_rs_rmapi_context(file, gpu);
    if (!context)
        return -ENOMEM;
    nv_rs_rmapi_lock_acquire();
    if (node->live && node->owner) {
        owner = node->owner;
        atomic_inc(&node->runtime_start_users);
    }
    mutex_unlock(&nv_rs_rmapi_lock);
    if (owner && nv_rs_runtime_engines()) {
        result = nv_rs_gpu_owner_runtime_start(owner);
        if (atomic_dec_and_test(&node->runtime_start_users))
            wake_up_all(&nv_rs_rmapi_owner_wq);
        if (result) {
            kfree(context);
            return result;
        }
    } else if (owner) {
        if (atomic_dec_and_test(&node->runtime_start_users))
            wake_up_all(&nv_rs_rmapi_owner_wq);
    }
    nv_rs_rmapi_lock_acquire();
    result = node->live ? nv_rs_rmapi_gpu_open(nv_rs_rmapi_state, gpu) : -ENODEV;
    context->generation = node->generation;
    if (!result)
        nv_rs_rmapi_read_attach_registers(node, gpu);
    mutex_unlock(&nv_rs_rmapi_lock);
    if (result) {
        kfree(context);
        return result;
    }
    file->private_data = context;
    return nonseekable_open(inode, file);
}

static int nv_rs_rmapi_gpu_open_file(struct inode *inode, struct file *file)
{
    struct nv_rs_rmapi_gpu_node *node;
    if (imajor(inode) == NV_RS_COMPAT_MAJOR)
        return nv_rs_rmapi_gpu_open_index((int)iminor(inode), inode, file);
    /* misc_open left the miscdevice in private_data. */
    node = container_of(file->private_data, struct nv_rs_rmapi_gpu_node, misc);
    return nv_rs_rmapi_gpu_open_index((int)(node - nv_rs_rmapi_gpu_nodes), inode, file);
}

static int nv_rs_rmapi_gpu_cdev_open(struct inode *inode, struct file *file)
{
    if (!smp_load_acquire(&nv_rs_std_major_ready))
        return -ENODEV;
    return nv_rs_rmapi_gpu_open_index((int)iminor(inode), inode, file);
}

static void nv_rs_rmapi_plat_io_release_file(struct file *file);

static int nv_rs_rmapi_release(struct inode *inode, struct file *file)
{
    struct nv_rs_rmapi_file *context = file->private_data;
    struct nv_rs_file_map_record removed;
    bool had_map;
    (void)inode;
    nv_rs_rmapi_lock_acquire();
    nv_rs_rmapi_close(nv_rs_rmapi_state, context->owner);
    if (context->gpu >= 0 &&
        nv_rs_gpu_slot_is_live_gen((u32)context->gpu, context->generation))
        nv_rs_rmapi_gpu_release(nv_rs_rmapi_state, context->gpu);
    /* The final file reference implies no VMA, but a revoker may still be zapping. */
    mutex_lock(&nv_rs_rmapi_userd_revoke_lock);
    mutex_lock(&nv_rs_rmapi_userd_lock);
    list_del_init(&context->userd_link);
    mutex_unlock(&nv_rs_rmapi_userd_lock);
    mutex_unlock(&nv_rs_rmapi_userd_revoke_lock);
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    had_map = nv_rs_file_map_take(context->owner, &removed);
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    if (had_map && removed.alloc_ptr) {
        if (removed.is_io)
            kvfree(removed.alloc_ptr);
        else
            nv_rs_rmapi_alloc_put(removed.alloc_ptr);
    }
    mutex_unlock(&nv_rs_rmapi_lock);
    nv_rs_rmapi_dyn_bar1_release_file(context);
    nv_rs_rmapi_plat_io_release_file(file);
    nv_rs_rmapi_fast_nonstall_purge_owner(context->owner);
    {
        unsigned long flags;
        struct nv_rs_rmapi_event_node *ev_node, *ev_tmp;
        LIST_HEAD(pending);

        spin_lock_irqsave(&context->event_lock, flags);
        list_splice_init(&context->event_queue, &pending);
        context->event_queue_len = 0;
        spin_unlock_irqrestore(&context->event_lock, flags);
        list_for_each_entry_safe(ev_node, ev_tmp, &pending, list) {
            list_del(&ev_node->list);
            kfree(ev_node);
        }
    }
    if (context->control)
        fput(context->control);
    if (context->userd_control)
        fput(context->userd_control);
    kfree_rcu(context, rcu);
    /* Return pooled system pages to the OS after client teardown (both control-fd
     * and per-GPU device-fd closes run through here), outside nv_rs_rmapi_lock. */
    nv_rs_rmapi_trim_page_pools_on_client_close();
    return 0;
}

/* nv_is_gpu_accessible of the original's open layer: the device nodes the calling process
 * holds open. Runs under the files lock (no sleeping), so it only collects the files'
 * (minor, generation) pairs; nv_rs_rmapi_gpu_access checks them under the node lock. */
struct nv_rs_rmapi_access { u32 seen; unsigned int generation[NV_RS_RMAPI_MAX_GPUS]; };
static int nv_rs_rmapi_match_gpu(const void *cookie, struct file *file, unsigned int fd)
{
    struct nv_rs_rmapi_access *access = (struct nv_rs_rmapi_access *)cookie;
    (void)fd;
    if (nv_rs_is_gpu_file(file)) {
        struct nv_rs_rmapi_file *context = file->private_data;
        /* private_data still holds the miscdevice while the open is in progress. */
        if (context && context->owner == (u64)(unsigned long)context &&
            !(access->seen & (1u << context->gpu))) {
            access->seen |= 1u << context->gpu;
            access->generation[context->gpu] = context->generation;
        }
    }
    return 0;
}

/* Mask of the minor numbers of live device nodes the calling process holds open. Call with
 * nv_rs_rmapi_lock held. */
static u32 nv_rs_rmapi_gpu_access(const struct nv_rs_rmapi_access *access)
{
    u32 mask = 0;
    int gpu;
    for (gpu = 0; gpu < NV_RS_RMAPI_MAX_GPUS; gpu++)
        if ((access->seen & (1u << gpu)) &&
            nv_rs_gpu_slot_is_live_gen((u32)gpu, access->generation[gpu]))
            mask |= 1u << gpu;
    return mask;
}

/* NV_ESC_REGISTER_FD: associates a control file with the calling file. */
static int nv_rs_rmapi_register(struct file *file, const u8 *top, size_t size)
{
    struct nv_rs_rmapi_file *context = file->private_data, *target_context = NULL;
    struct file *target;
    s32 fd;
    u32 status;
    if (size != sizeof(fd))
        return -EINVAL;
    memcpy(&fd, top, sizeof(fd));
    target = fget(fd);
    if (target && target->f_op == &nv_rs_rmapi_operations)
        target_context = target->private_data;
    nv_rs_rmapi_lock_acquire();
    mutex_lock(&nv_rs_rmapi_userd_lock);
    status = nv_rs_rmapi_register_fd(context->control != NULL ||
                                     (context->userd_control && context->userd_control != target),
                                     target_context != NULL,
                                     target_context && target_context->control != NULL,
                                     target == file);
    mutex_unlock(&nv_rs_rmapi_userd_lock);
    if (!status) {
        context->control = target;
        target = NULL;
    }
    mutex_unlock(&nv_rs_rmapi_lock);
    if (target)
        fput(target);
    /* rm_ioctl's non-zero result becomes -EINVAL; the block goes back unchanged. */
    return status ? -EINVAL : 0;
}

/* NV_ESC_QUERY_DEVICE_INTR (0xd5): 8-byte { u32 intrStatus; u32 status; } — device node only. */
static int nv_rs_rmapi_query_device_intr(struct file *file, u8 *top, size_t size)
{
    struct nv_rs_rmapi_file *context = file->private_data;
    u32 intr = 0, status = 0;

    if (context->gpu < 0 || size != 8)
        return -EINVAL;
    nv_rs_rmapi_lock_acquire();
    if (context->gpu < NV_RS_RMAPI_MAX_GPUS) {
        struct nv_rs_rmapi_gpu_node *node = &nv_rs_rmapi_gpu_nodes[context->gpu];
        if (node->live && node->read32)
            (void)node->read32(node->cookie, 0x100, &intr);
    }
    mutex_unlock(&nv_rs_rmapi_lock);
    memcpy(top, &intr, sizeof(intr));
    memcpy(top + 4, &status, sizeof(status));
    return 0;
}

/* NV_ESC_SET_NUMA_STATUS (0xd8): 4-byte { s32 status; } — device node only. */
static int nv_rs_rmapi_set_numa_status(struct file *file, const u8 *top, size_t size)
{
    struct nv_rs_rmapi_file *context = file->private_data;
    s32 st = 0;

    if (!capable(CAP_SYS_ADMIN))
        return -EPERM;
    if (context->gpu < 0 || size != 4)
        return -EINVAL;
    memcpy(&st, top, sizeof(st));
    if (st < 0 || st > 5)
        return -EINVAL;
    nv_rs_rmapi_lock_acquire();
    if (context->gpu >= 0 && context->gpu < NV_RS_RMAPI_MAX_GPUS)
        (void)nv_rs_gpu_slot_set_numa((u32)context->gpu, st);
    mutex_unlock(&nv_rs_rmapi_lock);
    return 0;
}

/* NV_ESC_EXPORT_TO_DMABUF_FD (0xd9): stock-ABI dma-buf export backed by BAR1 P2PDMA.
 * Layout verified against stock 580.178.04 nv_ioctl_export_to_dma_buf_fd_t (2608 bytes):
 *   off 0:    s32 fd (IN/OUT: OUT when index==0, IN when index>0)
 *   off 4:    u32 hClient (IN)
 *   off 8:    u32 totalObjects (IN)
 *   off 12:   u32 numObjects (IN, 1..=128)
 *   off 16:   u32 index (IN, starting object index for batched >128 exports)
 *   off 24:   u64 totalSize (IN)
 *   off 32:   u8  mappingType (IN: 0=DEFAULT, 1=FORCE_PCIE)
 *   off 33:   u8  bAllowMmap (IN)
 *   off 36:   u32 handles[128] (IN)
 *   off 552:  u64 offsets[128] (IN)
 *   off 1576: u64 sizes[128] (IN)
 *   off 2600: u32 status (OUT) */
static u32 nv_rs_errno_to_nv_status(int err)
{
    if (err == -ENOMEM)
        return 0x00000051u; /* NV_ERR_NO_MEMORY */
    if (err == -EPERM || err == -EACCES)
        return 0x0000001bu; /* NV_ERR_INSUFFICIENT_PERMISSIONS */
    if (err == -ENODEV)
        return 0x00000040u; /* NV_ERR_INVALID_STATE */
    if (err == -EOPNOTSUPP)
        return 0x00000056u; /* NV_ERR_NOT_SUPPORTED */
    return 0x0000001fu; /* NV_ERR_INVALID_ARGUMENT */
}

void nv_rs_dmabuf_unpin_pins_locked(const struct nv_rs_dmabuf_pin *pins, u32 num_pins)
{
    u32 i;

    lockdep_assert_held(&nv_rs_rmapi_lock);
    if (!nv_rs_rmapi_state || !pins)
        return;
    for (i = 0; i < num_pins; i++)
        nv_rs_rmapi_dmabuf_unpin(nv_rs_rmapi_state, &pins[i]);
}

void nv_rs_dmabuf_unpin_pins(const struct nv_rs_dmabuf_pin *pins, u32 num_pins)
{
    nv_rs_rmapi_lock_acquire();
    nv_rs_dmabuf_unpin_pins_locked(pins, num_pins);
    mutex_unlock(&nv_rs_rmapi_lock);
}

/* The growing list of BAR1 extents one export resolves to. */
struct nv_rs_dmabuf_extents {
    struct nv_rs_dmabuf_extent *ext;
    u32 count;
    u32 cap;
    struct nv_rs_dmabuf_range *scratch;
    u32 scratch_cap;
};

static int nv_rs_dmabuf_extents_reserve(struct nv_rs_dmabuf_extents *e, u32 more)
{
    struct nv_rs_dmabuf_extent *grown;
    u32 cap;

    if (more > NV_RS_DMABUF_MAX_EXTENTS - e->count)
        return -E2BIG;
    if (e->count + more <= e->cap)
        return 0;
    cap = min_t(u32, max_t(u32, e->count + more, e->cap * 2), NV_RS_DMABUF_MAX_EXTENTS);
    grown = kvmalloc_array(cap, sizeof(*grown), GFP_KERNEL_ACCOUNT);
    if (!grown)
        return -ENOMEM;
    if (e->count)
        memcpy(grown, e->ext, (size_t)e->count * sizeof(*grown));
    kvfree(e->ext);
    e->ext = grown;
    e->cap = cap;
    return 0;
}

static void nv_rs_dmabuf_extents_free(struct nv_rs_dmabuf_extents *e)
{
    kvfree(e->ext);
    kvfree(e->scratch);
}

/* Resolve and pin one (h_client, h_memory, offset, size) entry and append its BAR1 extents. With
 * nv_rs_rmapi_lock held. *pdev is the GPU of the earlier entries (NULL for the first): an entry
 * on another GPU is refused. Returns the NV_STATUS; on success *pin holds the pin, on failure
 * nothing is pinned. */
static u32 nv_rs_dmabuf_resolve_one(u64 owner, u64 control_owner, bool admin, u32 h_client,
                                    u32 h_memory, u64 offset, u64 size,
                                    struct nv_rs_dmabuf_extents *e, struct pci_dev **pdev,
                                    struct nv_rs_dmabuf_resolved *res,
                                    struct nv_rs_dmabuf_pin *pin)
{
    resource_size_t bar1_start, bar1_len;
    struct pci_dev *gpu_pdev;
    u32 st, i;

    lockdep_assert_held(&nv_rs_rmapi_lock);
    for (;;) {
        memset(res, 0, sizeof(*res));
        st = nv_rs_rmapi_resolve_dmabuf_object(nv_rs_rmapi_state, owner, control_owner, admin,
                                               h_client, h_memory, offset, size, res,
                                               e->scratch, e->scratch_cap, pin);
        if (st != 0x00000002u) /* NV_ERR_BUFFER_TOO_SMALL: a non-contiguous allocation */
            break;
        if (res->num_ranges <= e->scratch_cap || res->num_ranges > NV_RS_DMABUF_MAX_EXTENTS)
            return 0x00000056u; /* NV_ERR_NOT_SUPPORTED */
        kvfree(e->scratch);
        e->scratch_cap = 0;
        e->scratch = kvmalloc_array(res->num_ranges, sizeof(*e->scratch), GFP_KERNEL_ACCOUNT);
        if (!e->scratch)
            return 0x00000051u; /* NV_ERR_NO_MEMORY */
        e->scratch_cap = res->num_ranges;
    }
    if (st != 0)
        return st;

    /* pinned from here: undo on every failure */
    st = 0x00000040u; /* NV_ERR_INVALID_STATE */
    if (res->gpu_minor >= NV_RS_RMAPI_MAX_GPUS || !nv_rs_rmapi_gpu_nodes[res->gpu_minor].live ||
        !nv_rs_rmapi_gpu_nodes[res->gpu_minor].pdev)
        goto unpin;
    st = 0x00000056u; /* NV_ERR_NOT_SUPPORTED: BAR1 may be reprogrammed under the export */
    if (nv_rs_rmapi_gpu_nodes[res->gpu_minor].pascal_userd_gpu && nv_rs_runtime_engines())
        goto unpin;
    gpu_pdev = nv_rs_rmapi_gpu_nodes[res->gpu_minor].pdev;
    st = 0x0000001fu; /* NV_ERR_INVALID_ARGUMENT: cross-GPU mix */
    if (*pdev && *pdev != gpu_pdev)
        goto unpin;
    bar1_start = pci_resource_start(gpu_pdev, nv_rs_pci_bar_index(gpu_pdev, 1));
    bar1_len = pci_resource_len(gpu_pdev, nv_rs_pci_bar_index(gpu_pdev, 1));
    st = 0x00000056u; /* NV_ERR_NOT_SUPPORTED: outside the BAR1 aperture */
    if (!bar1_start || res->num_ranges == 0 || res->num_ranges > e->scratch_cap)
        goto unpin;
    for (i = 0; i < res->num_ranges; i++) {
        const struct nv_rs_dmabuf_range *r = &e->scratch[i];

        if (r->bar1_offset >= (u64)bar1_len || r->size > (u64)bar1_len - r->bar1_offset)
            goto unpin;
    }
    st = 0x00000051u; /* NV_ERR_NO_MEMORY */
    if (nv_rs_dmabuf_extents_reserve(e, res->num_ranges))
        goto unpin;
    for (i = 0; i < res->num_ranges; i++) {
        e->ext[e->count].bar1_phys = bar1_start + (resource_size_t)e->scratch[i].bar1_offset;
        e->ext[e->count].size = e->scratch[i].size;
        e->count++;
    }
    *pdev = gpu_pdev;
    return 0;

unpin:
    nv_rs_rmapi_dmabuf_unpin(nv_rs_rmapi_state, pin);
    return st;
}

/* nvidia_rs dma-buf export of one RM video-memory object range, for callers that found the object
 * themselves (uvm_node.c: by the CUDA GPU virtual address, through the UVM external mapping). It is
 * the single-object case of NV_ESC_EXPORT_TO_DMABUF_FD below, authorized the same way: the
 * memory's client must belong to the RM file the caller passes as rm_fd (or to that file's control
 * file), or the caller is CAP_SYS_ADMIN. A UVM mapping of the memory is not enough on its own.
 * Takes nv_rs_rmapi_lock itself (the caller must not hold it). Returns the fd reserved in
 * `pending` (the caller publishes it once its reply is copied out), or a negative errno with
 * *status_out set to the NV_STATUS. */
int nv_rs_rmapi_export_dmabuf_object(int rm_fd, u32 h_client, u32 h_memory, u64 offset, u64 size,
                                     bool allow_mmap, u32 *status_out,
                                     struct nv_rs_dmabuf_pending *pending);
int nv_rs_rmapi_export_dmabuf_object(int rm_fd, u32 h_client, u32 h_memory, u64 offset, u64 size,
                                     bool allow_mmap, u32 *status_out,
                                     struct nv_rs_dmabuf_pending *pending)
{
    struct nv_rs_dmabuf_extents e = { 0 };
    struct nv_rs_dmabuf_resolved res;
    struct nv_rs_dmabuf_pin pin;
    struct nv_rs_rmapi_file *context;
    struct pci_dev *pdev = NULL;
    struct dma_buf *dmabuf = NULL;
    struct file *rm_file;
    bool admin = capable(CAP_SYS_ADMIN);
    u64 owner, control_owner = 0;
    u32 st;
    int fd;

    *status_out = 0x0000001fu; /* NV_ERR_INVALID_ARGUMENT */
    if (!size || ((offset | size) & (PAGE_SIZE - 1)))
        return -EINVAL;
    rm_file = fget(rm_fd);
    if (!rm_file)
        return -EBADF;
    if (rm_file->f_op != &nv_rs_rmapi_operations && !nv_rs_is_gpu_file(rm_file)) {
        fput(rm_file);
        return -EINVAL;
    }
    context = rm_file->private_data;
    if (nv_rs_rmapi_lock_acquire_interruptible()) {
        fput(rm_file);
        return -ERESTARTSYS;
    }
    owner = context->owner;
    if (context->control)
        control_owner = ((struct nv_rs_rmapi_file *)context->control->private_data)->owner;
    st = nv_rs_dmabuf_resolve_one(owner, control_owner, admin, h_client, h_memory, offset, size,
                                  &e, &pdev, &res, &pin);
    if (st == 0) {
        dmabuf = nv_rs_dmabuf_export_create(pdev, res.client_owner, h_client, res.gpu_id, 1,
                                            size, allow_mmap, e.ext, e.count, &pin, 1);
        if (IS_ERR(dmabuf)) {
            st = nv_rs_errno_to_nv_status(PTR_ERR(dmabuf));
            dmabuf = NULL;
            nv_rs_dmabuf_unpin_pins_locked(&pin, 1);
        }
    }
    mutex_unlock(&nv_rs_rmapi_lock);
    fput(rm_file);
    nv_rs_dmabuf_extents_free(&e);
    if (st != 0) {
        *status_out = st;
        return -EINVAL;
    }
    fd = nv_rs_dmabuf_reserve_fd(pending, dmabuf);
    *status_out = fd >= 0 ? 0 : nv_rs_errno_to_nv_status(fd);
    return fd;
}

/* The fd of a new dma-buf is only reserved here, in `pending`: the ioctl installs it once the
 * reply has been copied out. */
static int nv_rs_rmapi_export_dmabuf(struct file *file, u8 *top, size_t size,
                                     struct nv_rs_dmabuf_pending *pending)
{
    struct nv_rs_rmapi_file *context = file->private_data;
    struct pci_dev *pdev = NULL;
    struct nv_rs_dmabuf_extents ext = { 0 };
    struct nv_rs_dmabuf_pin *pins = NULL;
    struct dma_buf *new_buf = NULL;
    s32 in_fd = -1, out_fd = -1;
    u32 h_client = 0, total_objects = 0, num_objects = 0, index = 0, num_pins = 0;
    u64 total_size = 0;
    u8 mapping_type = 0, allow_mmap = 0;
    u32 status = 0x0000001fu; /* NV_ERR_INVALID_ARGUMENT */
    u32 gpu_id = 0, i;
    u64 client_owner = 0, control_owner = 0;
    bool admin = capable(CAP_SYS_ADMIN);

    if (size != NV_RS_DMABUF_EXPORT_IOCTL_SIZE)
        return -EINVAL;

    memcpy(&in_fd, top + 0, sizeof(in_fd));
    memcpy(&h_client, top + 4, sizeof(h_client));
    memcpy(&total_objects, top + 8, sizeof(total_objects));
    memcpy(&num_objects, top + 12, sizeof(num_objects));
    memcpy(&index, top + 16, sizeof(index));
    memcpy(&total_size, top + 24, sizeof(total_size));
    mapping_type = top[32];
    allow_mmap = top[33];

    /* Backwards-compatible raw BAR1 diagnostic export (root-only, no RM handles). */
    if (h_client == 0 && total_objects == 0 && num_objects == 0) {
        u64 offset0 = 0, size0 = 0, export_size;
        int gpu;

        if (!admin)
            return -EPERM;
        memcpy(&offset0, top + 552, sizeof(offset0));
        memcpy(&size0, top + 1576, sizeof(size0));
        export_size = size0 ? size0 : total_size;

        nv_rs_rmapi_lock_acquire();
        gpu = context->gpu;
        if (gpu >= 0 && gpu < NV_RS_RMAPI_MAX_GPUS && nv_rs_rmapi_gpu_nodes[gpu].live) {
            pdev = nv_rs_rmapi_gpu_nodes[gpu].pdev;
        } else {
            for (gpu = 0; gpu < NV_RS_RMAPI_MAX_GPUS; gpu++) {
                if (nv_rs_rmapi_gpu_nodes[gpu].live && nv_rs_rmapi_gpu_nodes[gpu].pdev) {
                    pdev = nv_rs_rmapi_gpu_nodes[gpu].pdev;
                    break;
                }
            }
        }
        /* A raw export could outlive a reprogramming of the aperture. */
        if (pdev && nv_rs_rmapi_gpu_nodes[gpu].pascal_userd_gpu && nv_rs_runtime_engines())
            pdev = NULL;
        if (pdev)
            pci_dev_get(pdev);
        mutex_unlock(&nv_rs_rmapi_lock);

        if (pdev && export_size > 0) {
            struct dma_buf *raw = nv_rs_dmabuf_export_bar1(pdev, offset0, export_size);
            int res = IS_ERR(raw) ? PTR_ERR(raw) : nv_rs_dmabuf_reserve_fd(pending, raw);

            if (res >= 0) {
                out_fd = res;
                status = 0;
            } else {
                status = nv_rs_errno_to_nv_status(res);
            }
        }
        if (pdev)
            pci_dev_put(pdev);
        goto reply;
    }

    if (mapping_type > 1) {
        status = 0x00000056u; /* NV_ERR_NOT_SUPPORTED (e.g. FORCE_C2C on PCIe) */
        goto reply;
    }
    if (total_objects == 0 || total_objects > NV_RS_DMABUF_MAX_OBJECTS ||
        num_objects == 0 || num_objects > 128u ||
        index > total_objects || num_objects > total_objects - index ||
        total_size == 0 || (total_size & (PAGE_SIZE - 1))) {
        status = 0x0000001fu; /* NV_ERR_INVALID_ARGUMENT */
        goto reply;
    }

    pins = kcalloc(num_objects, sizeof(*pins), GFP_KERNEL);
    if (!pins) {
        status = 0x00000051u; /* NV_ERR_NO_MEMORY */
        goto reply;
    }

    if (nv_rs_rmapi_lock_acquire_interruptible()) {
        kfree(pins);
        return -ERESTARTSYS;
    }
    if (context->control)
        control_owner = ((struct nv_rs_rmapi_file *)context->control->private_data)->owner;

    status = 0;
    for (i = 0; i < num_objects; i++) {
        struct nv_rs_dmabuf_resolved res;
        u32 h_mem = 0;
        u64 off_i = 0, size_i = 0;

        memcpy(&h_mem, top + 36 + (size_t)i * 4, sizeof(h_mem));
        memcpy(&off_i, top + 552 + (size_t)i * 8, sizeof(off_i));
        memcpy(&size_i, top + 1576 + (size_t)i * 8, sizeof(size_i));

        status = nv_rs_dmabuf_resolve_one(context->owner, control_owner, admin, h_client, h_mem,
                                          off_i, size_i, &ext, &pdev, &res, &pins[num_pins]);
        if (status != 0)
            break;
        num_pins++;
        if (num_pins == 1) {
            gpu_id = res.gpu_id;
            client_owner = res.client_owner;
        } else if (res.gpu_id != gpu_id) {
            status = 0x0000001fu; /* NV_ERR_INVALID_ARGUMENT: cross-GPU mix */
            break;
        }
    }

    /* Create (or extend) the dma-buf in the critical section that took the pins; it owns them
     * from then on. A failure drops them again. */
    if (status == 0 && pdev) {
        if (index == 0) {
            new_buf = nv_rs_dmabuf_export_create(pdev, client_owner, h_client, gpu_id,
                                                 total_objects, total_size, allow_mmap != 0,
                                                 ext.ext, ext.count, pins, num_pins);
            if (IS_ERR(new_buf)) {
                status = nv_rs_errno_to_nv_status(PTR_ERR(new_buf));
                new_buf = NULL;
            }
        } else {
            int rc = nv_rs_dmabuf_export_append_fd(in_fd, client_owner, h_client,
                                                   gpu_id, total_objects, index,
                                                   ext.ext, ext.count, pins, num_pins);
            if (rc == 0)
                out_fd = in_fd;
            else
                status = nv_rs_errno_to_nv_status(rc);
        }
    }
    if (status != 0)
        nv_rs_dmabuf_unpin_pins_locked(pins, num_pins);
    mutex_unlock(&nv_rs_rmapi_lock);

    if (new_buf) {
        int res_fd = nv_rs_dmabuf_reserve_fd(pending, new_buf);
        if (res_fd >= 0)
            out_fd = res_fd;
        else
            status = nv_rs_errno_to_nv_status(res_fd);
    }
    kfree(pins);
    nv_rs_dmabuf_extents_free(&ext);

reply:
    if (index == 0 || status == 0)
        memcpy(top, &out_fd, sizeof(out_fd));
    memcpy(top + 2600, &status, sizeof(status));
    return 0;
}

/* Locked fallback to nv_rs_rmapi_prepare() when the single-lock 0x2a RM_CONTROL
 * pre-copy hits a kvmalloc() failure or user copy fault, preserving RM status
 * precedence (e.g. INVALID_CLIENT Finish instead of returning -ENOMEM/-EFAULT). */
static int nv_rs_rmapi_ctrl_prepare_fallback(struct nv_rs_rmapi_file *context,
                                             u64 owner, u64 file_owner,
                                             bool admin, bool control_node,
                                             const struct nv_rs_rmapi_access *access,
                                             const struct nv_rs_request *request,
                                             u8 *top, int *result)
{
    u64 addr = 0;
    size_t len = 0;
    u32 gpu_access;
    int step;

    if (nv_rs_rmapi_lock_acquire_interruptible())
        return -ERESTARTSYS;
    if (context->control)
        owner = ((struct nv_rs_rmapi_file *)context->control->private_data)->owner;
    gpu_access = nv_rs_rmapi_gpu_access(access);
    step = nv_rs_rmapi_prepare(nv_rs_rmapi_state, owner, file_owner, admin,
                               control_node, gpu_access, request->command, top,
                               request->size, &addr, &len, result);
    mutex_unlock(&nv_rs_rmapi_lock);
    return step;
}

static size_t nv_rs_rmapi_parse_libcuda_version(const char *name, size_t len,
                                                char *out, size_t out_cap)
{
    static const char prefix[] = "libcuda.so.";
    const size_t prefix_len = sizeof(prefix) - 1;
    size_t ver_len, pos = 0, digits = 0;

    if (len <= prefix_len || strncmp(name, prefix, prefix_len) != 0)
        return 0;
    name += prefix_len;
    ver_len = len - prefix_len;
    if (ver_len == 0 || ver_len >= out_cap)
        return 0;

    /* Require a dotted numeric release version: 3-4 digit major + '.' + 1-4 digit minor
     * + optional ('.' + 1-4 digit patch), skipping symlinks like libcuda.so.1. */
    while (pos < ver_len && isdigit((unsigned char)name[pos])) {
        pos++;
        digits++;
    }
    if (digits < 3 || digits > 4 || pos >= ver_len || name[pos] != '.')
        return 0;
    pos++;
    digits = 0;
    while (pos < ver_len && isdigit((unsigned char)name[pos])) {
        pos++;
        digits++;
    }
    if (digits < 1 || digits > 4)
        return 0;
    if (pos < ver_len) {
        if (name[pos] != '.')
            return 0;
        pos++;
        digits = 0;
        while (pos < ver_len && isdigit((unsigned char)name[pos])) {
            pos++;
            digits++;
        }
        if (digits < 1 || digits > 4 || pos != ver_len)
            return 0;
    }
    memcpy(out, name, ver_len);
    out[ver_len] = '\0';
    return ver_len;
}

/* Detect the mapped libcuda.so.<ver> release of the calling process before
 * taking nv_rs_rmapi_lock (so mmap_read_lock never nests inside it). Returns 0
 * when no libcuda.so.<ver> mapping exists or when two different releases are
 * mapped in the same process (#1592). */
static size_t nv_rs_rmapi_detect_caller_lib_version(char *out, size_t out_cap)
{
    struct mm_struct *mm = current->mm;
    struct vm_area_struct *vma;
    char cand[32];
    size_t found_len = 0;
    bool ambiguous = false;
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 1, 0)
    VMA_ITERATOR(vmi, mm, 0);
#endif

    if (!mm || !out || out_cap < 8)
        return 0;

    mmap_read_lock(mm);
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 1, 0)
    for_each_vma(vmi, vma) {
#else
    for (vma = mm->mmap; vma; vma = vma->vm_next) {
#endif
        struct dentry *dentry;
        size_t len;

        if (!(vma->vm_flags & VM_EXEC) || !vma->vm_file)
            continue;
        dentry = vma->vm_file->f_path.dentry;
        if (!dentry)
            continue;
        spin_lock(&dentry->d_lock);
        len = nv_rs_rmapi_parse_libcuda_version((const char *)dentry->d_name.name,
                                                dentry->d_name.len, cand, sizeof(cand));
        spin_unlock(&dentry->d_lock);
        if (!len)
            continue;
        if (len >= out_cap) {
            ambiguous = true;
            break;
        }
        if (!found_len) {
            memcpy(out, cand, len + 1);
            found_len = len;
        } else if (len != found_len || memcmp(out, cand, len) != 0) {
            ambiguous = true;
            break;
        }
    }
    mmap_read_unlock(mm);

    if (ambiguous) {
        out[0] = '\0';
        return 0;
    }
    return found_len;
}

static noinline int nv_rs_rmapi_hint_for_build_version(u64 file_owner, u32 command,
                                                       const u8 *top, size_t size)
{
    u32 ctrl_cmd;
    char ver[32];
    size_t ver_len;

    if (command != 0x2a || size < 12)
        return 0;
    ctrl_cmd = *(const u32 *)(top + 8);
    if (ctrl_cmd != 0x101u && ctrl_cmd != 0x13eu)
        return 0;
    ver_len = nv_rs_rmapi_detect_caller_lib_version(ver, sizeof(ver));
    if (!ver_len)
        return 0;
    if (nv_rs_rmapi_lock_acquire_interruptible())
        return -ERESTARTSYS;
    {
        int rc = nv_rs_rmapi_hint_caller_version(nv_rs_rmapi_state, file_owner,
                                                 (u32)task_tgid_nr(current), ver, ver_len);
        mutex_unlock(&nv_rs_rmapi_lock);
        return rc;
    }
}

static long nv_rs_rmapi_ioctl(struct file *file, unsigned int command, unsigned long argument)
{
    struct nv_rs_rmapi_file *context = file->private_data;
    struct nv_rs_request request;
    struct nv_rs_xfer xfer;
    struct nv_rs_rmapi_write writes[3];
    struct nv_rs_os_desc_pin pp = {0};
    size_t build_reservation = SIZE_MAX;
    void __user *user;
    u8 top_buf[96];
    u8 params_buf[192];
    u8 *top = NULL, *params = NULL, *nested = NULL;
    u64 address = 0, owner = context->owner, file_owner = context->owner;
    u64 nested_in = 0, nested_out = 0;
    size_t length = 0, nested_len = 0;
    u32 write_count = 0, index, build_major = 0;
    bool reply_copied = true;
    bool admin = capable(CAP_SYS_ADMIN), control_node = context->gpu < 0;
    bool owner_resolved = false;
    struct nv_rs_rmapi_access access = { 0 };
    struct nv_rs_dmabuf_pending dmabuf_pending = { 0 };
    u32 gpu_access;
    int result, step = 0;

    BUILD_BUG_ON(sizeof(struct nv_rs_os_desc_pin) != 32);
    BUILD_BUG_ON(offsetof(struct nv_rs_os_desc_pin, address) != 0);
    BUILD_BUG_ON(offsetof(struct nv_rs_os_desc_pin, pages) != 8);
    BUILD_BUG_ON(offsetof(struct nv_rs_os_desc_pin, token) != 16);
    BUILD_BUG_ON(offsetof(struct nv_rs_os_desc_pin, status) != 24);
    BUILD_BUG_ON(offsetof(struct nv_rs_os_desc_pin, writable) != 28);
    BUILD_BUG_ON(offsetof(struct nv_rs_os_desc_pin, taken) != 29);

    result = nv_rs_plan(command, argument, NULL, &request);
    if (result == 1) {
        if (copy_from_user(&xfer, (void __user *)argument, sizeof(xfer)))
            return -EFAULT;
        result = nv_rs_plan(command, argument, &xfer, &request);
    }
    if (result)
        return result;
    user = u64_to_user_ptr(request.pointer);
    if (request.size <= sizeof(top_buf)) {
        top = top_buf;
    } else {
        top = kmalloc(request.size, GFP_KERNEL);
        if (!top)
            return -ENOMEM;
    }
    if (copy_from_user(top, user, request.size)) {
        result = -EFAULT;
        goto out;
    }
    if (request.command == NV_RS_ESC_REGISTER_FD) {
        result = nv_rs_rmapi_register(file, top, request.size);
        goto copy_top;
    }
    if (request.command == NV_RS_ESC_QUERY_DEVICE_INTR) {
        result = nv_rs_rmapi_query_device_intr(file, top, request.size);
        goto copy_top;
    }
    if (request.command == NV_RS_ESC_SET_NUMA_STATUS) {
        result = nv_rs_rmapi_set_numa_status(file, top, request.size);
        goto copy_top;
    }
    if (request.command == NV_RS_ESC_EXPORT_TO_DMABUF_FD) {
        result = nv_rs_rmapi_export_dmabuf(file, top, request.size, &dmabuf_pending);
        goto copy_top;
    }
    if (request.command == NV_RS_ESC_RM_GET_EVENT_DATA) {
        struct nv_rs_rmapi_event_node *ev_node = NULL;
        unsigned long flags;
        u32 more = 0;
        u32 st;
        if (request.size != 16) {
            result = -EINVAL;
            goto out;
        }
        spin_lock_irqsave(&context->event_lock, flags);
        if (!list_empty(&context->event_queue)) {
            ev_node = list_first_entry(&context->event_queue,
                                       struct nv_rs_rmapi_event_node, list);
            list_del(&ev_node->list);
            if (context->event_queue_len > 0)
                context->event_queue_len--;
            more = !list_empty(&context->event_queue) ? 1u : 0u;
        }
        spin_unlock_irqrestore(&context->event_lock, flags);
        if (ev_node) {
            struct nv_rs_unix_event ev = { 0 };
            u64 ev_ptr = 0;

            BUILD_BUG_ON(sizeof(ev) != 16);
            ev.h_object = ev_node->h_object;
            ev.notify_index = ev_node->notify_index;
            ev.info32 = ev_node->info32;
            ev.info16 = ev_node->info16;
            kfree(ev_node);
            memcpy(&ev_ptr, top, sizeof(ev_ptr));
            if (!ev_ptr || copy_to_user(u64_to_user_ptr(ev_ptr), &ev, sizeof(ev)))
                st = NV_RS_STATUS_INVALID_ADDRESS;
            else
                st = 0u;
        } else {
            st = test_and_clear_bit(0, &context->events) ? 0u : 0x57u;
        }
        memcpy(top + 8, &more, sizeof(more));
        memcpy(top + 12, &st, sizeof(st));
        result = 0;
        goto copy_top;
    }
    /* Only NV_ESC_RM_ALLOC (0x2b) for class 0x80 (NV01_DEVICE_0) consults gpu_access
     * (deviceConstruct_IMPL -> osIsGpuAccessible). Skip iterate_fd over current->files
     * on all other RM escapes to avoid taking files->file_lock on every ioctl. */
    if (request.command == 0x2b && request.size >= 16 && *(u32 *)(top + 12) == 0x80u)
        iterate_fd(current->files, 0, nv_rs_rmapi_match_gpu, &access);
    /* Stateless parameter-copy planning for RM_CONTROL (0x2a) and non-channel
     * RM_ALLOC (0x2b): read params pointer/size from `top` without acquiring
     * nv_rs_rmapi_lock so each ioctl takes the global lock only once. Only channel
     * RM_ALLOC (368-byte R580 NV_CHANNEL_ALLOC_PARAMS, which grows to 376 B on
     * R620+ userspace) inspects negotiated version state during prepare(). */
    if (request.command == 0x2a) {
        if (control_node && request.size == 0x20) {
            u32 ctrl_cmd = *(u32 *)(top + 8);
            u32 ctrl_flags = *(u32 *)(top + 12);
            u64 ctrl_addr = *(u64 *)(top + 16);
            u32 ctrl_size = *(u32 *)(top + 24);
            if ((ctrl_cmd & 0x3fffu) == 0u || (ctrl_flags & 3u) != 0u) {
                address = 0;
                length = 0;
            } else if (ctrl_cmd == 0x101u) {
                if ((ctrl_flags & 4u) == 0u && ctrl_addr != 0) {
                    address = ctrl_addr;
                    length = 40u;
                } else {
                    address = 0;
                    length = 0;
                }
            } else if (ctrl_addr != 0 && ctrl_size != 0 && ctrl_size <= 0x40000u) {
                address = ctrl_addr;
                length = ctrl_size;
            } else {
                address = 0;
                length = 0;
            }
        }
    } else if (request.command == 0x2b) {
        step = nv_rs_rmapi_prepare_alloc(control_node, top, request.size, &address, &length);
        if (step < 0) {
            result = step;
            goto out;
        }
        if (length == 368u) {
            if (nv_rs_rmapi_lock_acquire_interruptible()) {
                result = -ERESTARTSYS;
                goto out;
            }
            if (context->control)
                owner = ((struct nv_rs_rmapi_file *)context->control->private_data)->owner;
            owner_resolved = true;
            gpu_access = nv_rs_rmapi_gpu_access(&access);
            step = nv_rs_rmapi_prepare(nv_rs_rmapi_state, owner, file_owner, admin, control_node,
                                       gpu_access, request.command, top, request.size, &address,
                                       &length, &result);
            mutex_unlock(&nv_rs_rmapi_lock);
            if (step < 0) {
                result = step;
                goto out;
            }
            if (step == 1)
                goto copy_top;
        }
    }
    if (length) {
        if (length <= sizeof(params_buf)) {
            params = params_buf;
        } else {
            params = kvmalloc(length, GFP_KERNEL_ACCOUNT);
            if (!params) {
                if (request.command == 0x2a) {
                    step = nv_rs_rmapi_ctrl_prepare_fallback(
                        context, owner, file_owner, admin, control_node,
                        &access, &request, top, &result);
                    if (step < 0) {
                        result = step;
                        goto out;
                    }
                    if (step == 1) {
                        length = 0;
                        goto copy_top;
                    }
                }
                result = -ENOMEM;
                goto out;
            }
        }
        if (copy_from_user(params, u64_to_user_ptr(address), length)) {
            if (request.command == 0x2a) {
                step = nv_rs_rmapi_ctrl_prepare_fallback(
                    context, owner, file_owner, admin, control_node,
                    &access, &request, top, &result);
                if (step < 0) {
                    result = step;
                    goto out;
                }
                if (step == 1) {
                    length = 0;
                    goto copy_top;
                }
            }
            result = nv_rs_rmapi_copy_fault(request.command, top, request.size, false);
            length = 0;
            goto copy_top;
        }
        if (nv_rs_rmapi_nested_plan(top, request.size, params, length, &nested_in, &nested_out,
                                    &nested_len) == 1 && nested_len) {
            nested = kvmalloc(nested_len, GFP_KERNEL_ACCOUNT);
            if (!nested) {
                if (request.command == 0x2a) {
                    step = nv_rs_rmapi_ctrl_prepare_fallback(
                        context, owner, file_owner, admin, control_node,
                        &access, &request, top, &result);
                    if (step < 0) {
                        result = step;
                        goto out;
                    }
                    if (step == 1) {
                        length = 0;
                        nested_len = 0;
                        goto copy_top;
                    }
                }
                result = -ENOMEM;
                goto out;
            }
            if (copy_from_user(nested, u64_to_user_ptr(nested_in), nested_len)) {
                if (request.command == 0x2a) {
                    step = nv_rs_rmapi_ctrl_prepare_fallback(
                        context, owner, file_owner, admin, control_node,
                        &access, &request, top, &result);
                    if (step < 0) {
                        result = step;
                        goto out;
                    }
                    if (step == 1) {
                        length = 0;
                        nested_len = 0;
                        goto copy_top;
                    }
                }
                result = nv_rs_rmapi_copy_fault(request.command, top, request.size, false);
                length = 0;
                nested_len = 0;
                goto copy_top;
            }
        }
    }
    if (nv_rs_rmapi_os_desc_request(request.command, top, request.size, &pp))
        pp.status = nv_rs_rmapi_os_lock_user_pages(pp.address, pp.pages, pp.writable, &pp.token);
    result = nv_rs_rmapi_hint_for_build_version(file_owner, request.command, top, request.size);
    if (result)
        goto out;
    if (nv_rs_rmapi_lock_acquire_interruptible()) {
        result = -ERESTARTSYS;
        goto out;
    }
    /* Keep the owner selected during prepare() when prepare() ran under lock
     * (RM_CONTROL or channel RM_ALLOC) so a concurrent REGISTER_FD between
     * prepare and execute cannot split preflight and execution across two
     * owners. Single-lock escapes resolve context->control once here under
     * nv_rs_rmapi_lock. */
    if (!owner_resolved && context->control &&
        request.command != NV_RS_ESC_ALLOC_OS_EVENT &&
        request.command != NV_RS_ESC_FREE_OS_EVENT)
        owner = ((struct nv_rs_rmapi_file *)context->control->private_data)->owner;
    /* The lock was dropped for the user copy: a GPU may have left meanwhile. */
    if (!admin && nv_rs_unpriv_profiling()) {
        if (request.command == 0x2a && request.size >= 12) {
            u32 ctrl_cmd = *(u32 *)(top + 8);
            u32 cls = ctrl_cmd >> 16;
            u32 cat = ctrl_cmd >> 8;
            if (cat == 0x208020u || cat == 0x208030u ||
                cls == 0xb0ccu || cls == 0xb1ccu || cls == 0xb2ccu)
                admin = true;
        } else if (request.command == 0x2b && request.size >= 16) {
            u32 hclass = *(u32 *)(top + 12);
            if (hclass == 0xb0ccu || hclass == 0xb1ccu || hclass == 0xb2ccu)
                admin = true;
        }
    }
    if (request.command == 0x2a || request.command == 0x2b)
        nv_rs_gpu_nice_apply_params_locked(false);
    gpu_access = nv_rs_rmapi_gpu_access(&access);
    result = nv_rs_rmapi_execute(nv_rs_rmapi_state, owner, file_owner, admin, control_node,
                                 gpu_access, request.command, top, request.size, params, length,
                                 nested, nested_len, writes, &write_count, &pp, &build_major);
    if (result == 1) {
        result = 0;
        length = 0;
        nested_len = 0;
    }
    /* Reserve storage before userspace can see a successful version reply. */
    if (build_major) {
        build_reservation = nv_rs_rmapi_reserve_build_version();
        if (build_reservation == SIZE_MAX)
            result = -ENOMEM;
    }
    {
        bool has_nice_tsgs = (request.command == 0x2a || request.command == 0x2b) &&
                             nv_rs_gpu_nice_has_tracked(nv_rs_rmapi_state);
        mutex_unlock(&nv_rs_rmapi_lock);
#ifndef NV_RS_PCI_TEST_EDU
        {
            extern void nv_rs_gpu_dispatch_pending_kcbs(void);
            nv_rs_gpu_dispatch_pending_kcbs();
        }
#endif
        nv_rs_gpu_nice_schedule_if_active(has_nice_tsgs);
    }
    if (build_major && result)
        goto out;
    if (nv_rs_runtime_engines() && result != 0)
        pr_info_ratelimited("nvidia_rs: rt RM_ESC cmd=0x%x size=0x%x rc=%d\n",
                            request.command, request.size, result);
    if (nv_rs_runtime_engines() && result == 0) {
        if (request.command == 0x2b && request.size >= 0x20) {
            u32 hclass = *(u32 *)(top + 12);
            u32 st = request.size >= 0x30 ? *(u32 *)(top + 40) : *(u32 *)(top + 28);
            if (st != 0)
                pr_info_ratelimited("nvidia_rs: rt RM_ALLOC class=0x%x status=0x%x\n", hclass, st);
        } else if (request.command == 0x2a && request.size >= 0x20) {
            u32 cmd = *(u32 *)(top + 8);
            u32 size = *(u32 *)(top + 24);
            u32 st = *(u32 *)(top + 28);
            /* paramsSize (NVOS54 offset 24) shows a caller that sends another release's struct size. */
            if (st != 0 && cmd != 0x2080182a && cmd != 0x00de0001 &&
                cmd != 0x2080a637 && cmd != 0x20808165 &&
                !((cmd == 0x90960101u || cmd == 0x90960102u ||
                   cmd == 0x90960104u || cmd == 0x90960105u) && st == 0x80u))
                pr_info_ratelimited("nvidia_rs: rt RM_CONTROL cmd=0x%x status=0x%x size=%u\n",
                                    cmd, st, size);
        } else if (request.command == 0x4e && request.size >= 0x38) {
            u32 st = *(u32 *)(top + 40);
            if (st != 0)
                pr_info_ratelimited("nvidia_rs: rt RM_MAP_MEMORY handle=0x%x status=0x%x\n",
                                    *(u32 *)(top + 8), st);
        } else if (request.command == 0x57 && request.size >= 0x40) {
            u32 st = *(u32 *)(top + 56);
            if (st != 0) {
                u64 off = *(u64 *)(top + 16);
                u64 len = *(u64 *)(top + 24);
                u32 fl = *(u32 *)(top + 32);
                u64 va = *(u64 *)(top + 48);
                pr_info_ratelimited("nvidia_rs: rt RM_MAP_MEMORY_DMA handle=0x%x fl=0x%x off=0x%llx len=0x%llx va=0x%llx status=0x%x\n",
                                    *(u32 *)(top + 12), fl, off, len, va, st);
            }
        }
    }
    for (index = 0; index < write_count; index++) {
        const void *src = writes[index].use_inline ? writes[index].inline_data : writes[index].data;
        if (copy_to_user(u64_to_user_ptr(writes[index].address), src,
                         writes[index].length)) {
            reply_copied = false;
            nv_rs_rmapi_copy_fault(request.command, top, request.size, true);
            break;
        }
    }
    if (nested_len && copy_to_user(u64_to_user_ptr(nested_out), nested, nested_len)) {
        reply_copied = false;
        nv_rs_rmapi_copy_fault(request.command, top, request.size, true);
    }
    if (length && copy_to_user(u64_to_user_ptr(address), params, length)) {
        reply_copied = false;
        nv_rs_rmapi_copy_fault(request.command, top, request.size, true);
    }
copy_top:
    /* As nvidia_ioctl: the block goes back whatever the result is. A dma-buf fd it carries is
     * installed only if it arrived. */
    if (copy_to_user(user, top, request.size)) {
        result = -EFAULT;
        reply_copied = false;
        nv_rs_dmabuf_publish_fd(&dmabuf_pending, false);
    } else {
        nv_rs_dmabuf_publish_fd(&dmabuf_pending, true);
    }
out:
    if (build_reservation != SIZE_MAX) {
        nv_rs_rmapi_lock_acquire();
        nv_rs_rmapi_finish_build_version(build_reservation, reply_copied ? build_major : 0);
        mutex_unlock(&nv_rs_rmapi_lock);
    }
    if (pp.token && !pp.taken)
        nv_rs_rmapi_os_unlock_user_pages(pp.token);
    kvfree(nested);
    if (params && params != params_buf)
        kvfree(params);
    if (top && top != top_buf)
        kfree(top);
    return result;
}

#ifdef CONFIG_COMPAT
static long nv_rs_rmapi_compat_ioctl(struct file *file, unsigned int command, unsigned long arg)
{
    return nv_rs_rmapi_ioctl(file, command, (unsigned long)compat_ptr(arg));
}
#endif

/* All pages are inserted by mmap; nothing is ever faulted in (nvidia_fault on the
 * control node). */
static vm_fault_t nv_rs_rmapi_fault(struct vm_fault *fault)
{
    (void)fault;
    return VM_FAULT_SIGBUS;
}
static const struct vm_operations_struct nv_rs_rmapi_vm_operations = {
    .fault = nv_rs_rmapi_fault,
};

/* nvidia_mmap_helper for the control node (nv-mmap.c): a file without a mapping context
 * is refused with EINVAL (always the case for a device-node file here: BAR mappings do
 * not exist), the offset must be 0, the mapping starts at the context's page and must end
 * inside the allocation (ERANGE). The pages are inserted at once with vm_insert_page,
 * whose page references keep them alive while mapped.
 *
 * Differences from the original: a private mapping is refused with EINVAL (the original
 * turns it into a shared one by setting VM_SHARED afterwards); the allocation's cache type
 * is applied only when its kernel mapping was made uncached (for pinned user pages: when
 * their range maps such allocations, all of one type, which the record's mappings take),
 * otherwise the pages are mapped cached; pinned user pages of write-combined mappings are
 * mapped write-combined, not uncached; a read-only context is applied before the pages
 * are inserted, not after.
 *
 * The context is immutable once valid and holds a use of the allocation until the file is
 * released, so nothing is locked here. */
static inline void nv_rs_vm_flags_set(struct vm_area_struct *vma, vm_flags_t flags)
{
#if defined(NV_RS_HAVE_VMA_FLAGS_SET_WORD)
    vma_flags_set_word(&vma->flags, flags);
#elif defined(NV_RS_HAVE_VM_FLAGS_SET) || LINUX_VERSION_CODE >= KERNEL_VERSION(6, 3, 0)
    vm_flags_set(vma, flags);
#else
    vma->vm_flags |= flags;
#endif
}

static inline void nv_rs_vm_flags_clear(struct vm_area_struct *vma, vm_flags_t flags)
{
#if defined(NV_RS_HAVE_VMA_FLAGS_SET_WORD)
    vma_flags_clear_word(&vma->flags, flags);
#elif defined(NV_RS_HAVE_VM_FLAGS_SET) || LINUX_VERSION_CODE >= KERNEL_VERSION(6, 3, 0)
    vm_flags_clear(vma, flags);
#else
    vma->vm_flags &= ~flags;
#endif
}

static bool nv_rs_rmapi_userd_live_locked(struct nv_rs_rmapi_file *context)
{
    return context->userd_map_refs &&
        nv_rs_rmapi_userd_admitted_locked(context, context->userd_gpu_id);
}

static vm_fault_t nv_rs_rmapi_userd_fault(struct vm_fault *vmf)
{
    struct vm_area_struct *vma = vmf->vma;
    struct nv_rs_rmapi_file *context = vma->vm_file->private_data;
    struct nv_rs_file_map_record mapping;
    vm_fault_t result = VM_FAULT_SIGBUS;
    bool found;

    /* Revocation marks the cookie dead under this lock, then zaps unlocked. */
    mutex_lock(&nv_rs_rmapi_userd_lock);
    if (vmf->pgoff == context->userd_pgoff && nv_rs_rmapi_userd_live_locked(context)) {
        mutex_lock(&nv_rs_rmapi_alloc_lock);
        found = nv_rs_file_map_get(context->owner, &mapping);
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        if (found && mapping.is_io && mapping.io_bytes == PAGE_SIZE)
            result = vmf_insert_pfn_prot(vma, vmf->address, mapping.io_phys >> PAGE_SHIFT,
                                         vma->vm_page_prot);
    }
    mutex_unlock(&nv_rs_rmapi_userd_lock);
    return result;
}

static const struct vm_operations_struct nv_rs_rmapi_userd_vm_operations = {
    .fault = nv_rs_rmapi_userd_fault,
};

static bool nv_rs_rmapi_plat_node_live(int gpu, unsigned int generation)
{
    unsigned long flags;
    bool live = false;

    if (gpu < 0 || gpu >= NV_RS_RMAPI_MAX_GPUS)
        return false;
    spin_lock_irqsave(&nv_rs_rmapi_gpu_dev_lock, flags);
    live = nv_rs_rmapi_gpu_nodes[gpu].live &&
           nv_rs_rmapi_gpu_nodes[gpu].generation == generation &&
           nv_rs_rmapi_gpu_nodes[gpu].is_platform;
    spin_unlock_irqrestore(&nv_rs_rmapi_gpu_dev_lock, flags);
    return live;
}

#include "rmapi_plat_io.h"

#if defined(NV_RS_PCI_TEST_EDU) && defined(NV_RS_EDU_FORCE_SCALAR_MMAP)
#undef NV_RS_HAVE_VM_INSERT_PAGES
#endif
#if defined(NV_RS_PCI_TEST_EDU) && defined(NV_RS_HAVE_VM_INSERT_PAGES)
/* Guest-only controls. The production build has no runtime toggle. */
static bool nv_rs_guest_batch_pages = true;
static bool nv_rs_guest_batch_fail;
/* Sequential guest fixture only: remember scalar identities and counts,
 * never a dereferenceable reference to retired backing. */
static unsigned long nv_rs_guest_batch_retry_owner;
static u64 nv_rs_guest_batch_retry_index;
static int nv_rs_guest_batch_retry_refs[8];

module_param_named(rmapi_guest_batch_pages, nv_rs_guest_batch_pages, bool, 0600);
module_param_named(rmapi_guest_batch_fail, nv_rs_guest_batch_fail, bool, 0600);
#endif

/* Dynamic BAR1 user VMA tracking and synchronous cookie revocation:
 * prevents stale CPU VMAs or unconsumed mmap contexts from aliasing a
 * recycled BAR1 VA span after NV_ESC_RM_UNMAP_MEMORY / FREE / deactivate. */
struct nv_rs_dyn_bar1_map {
    struct kref refcount;
    struct list_head link;
    struct nv_rs_rmapi_file *context;
    struct file *file;
    int minor;
    unsigned int generation;
    u32 gpu_id;
    u64 cookie;
    u64 total_bytes;
    unsigned long pgoff;
    u32 protection;
    bool revoked;
    struct nv_rs_io_scatter *sc;
};

/* Lock ordering:
 *   nv_rs_rmapi_lock -> nv_rs_dyn_bar1_revoke_lock -> (nv_rs_dyn_bar1_lock | i_mmap_lock_write)
 *   nv_rs_dyn_bar1_lock -> (nv_rs_rmapi_gpu_dev_lock | nv_rs_rmapi_alloc_lock)
 *   mmap_lock (.mmap/.fault) -> nv_rs_dyn_bar1_lock -> nv_rs_rmapi_gpu_dev_lock
 * `.mmap` and `.fault` never take `nv_rs_dyn_bar1_revoke_lock` or `nv_rs_rmapi_lock`. */
static DEFINE_MUTEX(nv_rs_dyn_bar1_revoke_lock);
static DEFINE_MUTEX(nv_rs_dyn_bar1_lock);
static LIST_HEAD(nv_rs_dyn_bar1_maps);
static unsigned long nv_rs_dyn_bar1_next_pgoff = 1UL << 24;

static bool nv_rs_dyn_bar1_file_busy(struct nv_rs_rmapi_file *context)
{
    bool busy;

    mutex_lock(&nv_rs_dyn_bar1_lock);
    busy = context->dyn_bar1_map != NULL;
    mutex_unlock(&nv_rs_dyn_bar1_lock);
    return busy;
}

static bool nv_rs_userd_file_busy(struct nv_rs_rmapi_file *context)
{
    bool busy;

    mutex_lock(&nv_rs_rmapi_userd_lock);
    busy = context->userd_file;
    mutex_unlock(&nv_rs_rmapi_userd_lock);
    return busy;
}

static bool nv_rs_rmapi_dyn_bar1_admitted(int gpu, unsigned int generation)
{
    unsigned long flags;
    bool live = false;

    if (gpu < 0 || gpu >= NV_RS_RMAPI_MAX_GPUS)
        return false;
    spin_lock_irqsave(&nv_rs_rmapi_gpu_dev_lock, flags);
    live = nv_rs_rmapi_gpu_nodes[gpu].live &&
           nv_rs_rmapi_gpu_nodes[gpu].generation == generation &&
           nv_rs_rmapi_gpu_nodes[gpu].dyn_bar1_runtime_live &&
           !nv_rs_rmapi_gpu_nodes[gpu].dyn_bar1_pm_lost &&
           (nv_rs_rmapi_gpu_nodes[gpu].owner != NULL ||
            nv_rs_rmapi_gpu_nodes[gpu].pdev != NULL);
    spin_unlock_irqrestore(&nv_rs_rmapi_gpu_dev_lock, flags);
    return live;
}

void nv_rs_rmapi_dyn_bar1_ready(u32 gpu_id)
{
    unsigned long flags;
    int i;

    mutex_lock(&nv_rs_dyn_bar1_revoke_lock);
    mutex_lock(&nv_rs_dyn_bar1_lock);
    spin_lock_irqsave(&nv_rs_rmapi_gpu_dev_lock, flags);
    for (i = 0; i < NV_RS_RMAPI_MAX_GPUS; i++) {
        struct nv_rs_rmapi_gpu_node *node = &nv_rs_rmapi_gpu_nodes[i];

        if (node->live && node->gpu_id == gpu_id && !node->dyn_bar1_pm_lost)
            node->dyn_bar1_runtime_live = true;
    }
    spin_unlock_irqrestore(&nv_rs_rmapi_gpu_dev_lock, flags);
    mutex_unlock(&nv_rs_dyn_bar1_lock);
    mutex_unlock(&nv_rs_dyn_bar1_revoke_lock);
}

static void nv_rs_dyn_bar1_free(struct kref *kref)
{
    struct nv_rs_dyn_bar1_map *map = container_of(kref, struct nv_rs_dyn_bar1_map, refcount);

    kvfree(map->sc);
    kfree(map);
}

static void nv_rs_dyn_bar1_vma_open(struct vm_area_struct *vma)
{
    struct nv_rs_dyn_bar1_map *map = vma->vm_private_data;

    if (map)
        kref_get(&map->refcount);
}

static void nv_rs_dyn_bar1_vma_close(struct vm_area_struct *vma)
{
    struct nv_rs_dyn_bar1_map *map = vma->vm_private_data;

    if (map)
        kref_put(&map->refcount, nv_rs_dyn_bar1_free);
}

static vm_fault_t nv_rs_dyn_bar1_fault(struct vm_fault *vmf)
{
    struct vm_area_struct *vma = vmf->vma;
    struct nv_rs_dyn_bar1_map *map = vma->vm_private_data;
    vm_fault_t result = VM_FAULT_SIGBUS;

    if (!map)
        return VM_FAULT_SIGBUS;
    mutex_lock(&nv_rs_dyn_bar1_lock);
    if (!map->revoked && vmf->pgoff >= map->pgoff &&
        nv_rs_rmapi_dyn_bar1_admitted(map->minor, map->generation)) {
        u64 off = (u64)(vmf->pgoff - map->pgoff) << PAGE_SHIFT;
        if (off < map->total_bytes && map->sc && map->sc->count > 0) {
            const struct nv_rs_io_scatter *sc = map->sc;
            u32 lo = 0, hi = sc->count;
            while (lo < hi) {
                u32 mid = lo + ((hi - lo) >> 1);
                if (off < sc->segs[mid].end_off)
                    hi = mid;
                else
                    lo = mid + 1;
            }
            if (lo < sc->count) {
                u64 seg_start = sc->segs[lo].end_off - sc->segs[lo].io_bytes;
                u64 phys = sc->segs[lo].io_phys + (off - seg_start);
                result = vmf_insert_pfn_prot(vma, vmf->address, phys >> PAGE_SHIFT,
                                             vma->vm_page_prot);
            }
        }
    }
    mutex_unlock(&nv_rs_dyn_bar1_lock);
    return result;
}

static const struct vm_operations_struct nv_rs_rmapi_dyn_bar1_vm_operations = {
    .open = nv_rs_dyn_bar1_vma_open,
    .close = nv_rs_dyn_bar1_vma_close,
    .fault = nv_rs_dyn_bar1_fault,
};

u32 nv_rs_rmapi_os_map_video_dyn(u32 gpu_id, const struct nv_rs_extent *extents, size_t count,
                                 bool read_only, u64 bar1_cookie, s32 descriptor, u64 *address)
{
    struct file *target;
    struct nv_rs_rmapi_file *context;
    struct nv_rs_io_scatter *sc = NULL;
    struct nv_rs_dyn_bar1_map *map = NULL;
    struct nv_rs_file_map_record existing;
    u64 total_aligned = 0, first_user_addr = 0, pages;
    u32 status;
    bool has_existing;

    if (!address || !bar1_cookie || !extents || count == 0 || count > 65536)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    target = fget(descriptor);
    if (!target)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    context = target->private_data;
    if (!nv_rs_is_gpu_file(target) || !context || context->gpu < 0 ||
        context->gpu >= NV_RS_RMAPI_MAX_GPUS || !nv_rs_rmapi_context_on_gpu(context, gpu_id)) {
        fput(target);
        return NV_RS_STATUS_INVALID_ARGUMENT;
    }
    if (nv_rs_rmapi_gpu_nodes[context->gpu].pascal_userd_gpu && nv_rs_runtime_engines()) {
        fput(target);
        return 0x56; /* NV_ERR_NOT_SUPPORTED */
    }
    if (nv_rs_userd_file_busy(context) || nv_rs_dyn_bar1_file_busy(context)) {
        fput(target);
        return NV_RS_STATUS_STATE_IN_USE;
    }
    status = nv_rs_build_bar1_scatter(context, 0, extents, count, &sc,
                                      &total_aligned, &first_user_addr);
    if (status != 0) {
        fput(target);
        return status;
    }
    pages = total_aligned >> PAGE_SHIFT;
    map = kzalloc(sizeof(*map), GFP_KERNEL);
    if (!map) {
        kvfree(sc);
        fput(target);
        return NV_RS_STATUS_NO_MEMORY;
    }
    mutex_lock(&nv_rs_dyn_bar1_lock);
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    has_existing = nv_rs_file_map_get(context->owner, &existing);
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    if (!nv_rs_rmapi_dyn_bar1_admitted(context->gpu, context->generation)) {
        status = 0x56; /* NV_ERR_NOT_SUPPORTED (runtime closed or PM lost) */
    } else if (context->dyn_bar1_map || has_existing) {
        status = NV_RS_STATUS_STATE_IN_USE;
    } else if (!pages || pages > (MAX_LFS_FILESIZE >> PAGE_SHIFT) ||
               nv_rs_dyn_bar1_next_pgoff > (MAX_LFS_FILESIZE >> PAGE_SHIFT) - pages) {
        status = NV_RS_STATUS_NO_MEMORY;
    } else {
        kref_init(&map->refcount);
        map->context = context;
        map->file = target;
        map->minor = context->gpu;
        map->generation = context->generation;
        map->gpu_id = gpu_id;
        map->cookie = bar1_cookie;
        map->total_bytes = total_aligned;
        map->pgoff = nv_rs_dyn_bar1_next_pgoff;
        nv_rs_dyn_bar1_next_pgoff += pages;
        map->protection = read_only ? 1 : 3;
        map->sc = sc;
        list_add_tail(&map->link, &nv_rs_dyn_bar1_maps);
        context->dyn_bar1_map = map;
        *address = first_user_addr;
        map = NULL;
        sc = NULL;
        status = 0;
    }
    mutex_unlock(&nv_rs_dyn_bar1_lock);
    if (map)
        kfree(map);
    if (sc)
        kvfree(sc);
    fput(target);
    return status;
}

/* Caller MUST hold `nv_rs_dyn_bar1_revoke_lock` so concurrent unmaps, suspends, and PCI
 * removals wait until `unmap_mapping_range()` has synchronously zapped every CPU PTE. */
static void nv_rs_rmapi_revoke_dyn_bar1_matching_locked(bool by_cookie, u32 gpu_id, u64 cookie,
                                                        bool by_minor, int minor,
                                                        unsigned int generation)
{
    for (;;) {
        struct nv_rs_dyn_bar1_map *map, *target = NULL;
        struct file *file = NULL;
        loff_t start = 0, len = 0;

        mutex_lock(&nv_rs_dyn_bar1_lock);
        list_for_each_entry(map, &nv_rs_dyn_bar1_maps, link) {
            bool match;
            if (by_cookie)
                match = (map->gpu_id == gpu_id && map->cookie == cookie);
            else if (by_minor)
                match = (map->minor == minor && map->generation == generation);
            else
                match = (map->gpu_id == gpu_id);
            if (!match)
                continue;
            map->revoked = true;
            list_del_init(&map->link);
            if (map->context) {
                map->context->dyn_bar1_map = NULL;
                map->context = NULL;
            }
            if (map->file)
                file = nv_rs_plat_io_try_get_file(map->file);
            map->file = NULL;
            start = (loff_t)map->pgoff << PAGE_SHIFT;
            len = (loff_t)map->total_bytes;
            target = map;
            break;
        }
        mutex_unlock(&nv_rs_dyn_bar1_lock);
        if (!target)
            break;
        if (file) {
            unmap_mapping_range(file->f_mapping, start, len, 1);
            fput(file);
        }
        kref_put(&target->refcount, nv_rs_dyn_bar1_free);
    }
}

void nv_rs_rmapi_os_revoke_bar1_cookie(u32 gpu_id, u64 bar1_cookie)
{
    if (!bar1_cookie)
        return;
    mutex_lock(&nv_rs_dyn_bar1_revoke_lock);
    nv_rs_rmapi_revoke_dyn_bar1_matching_locked(true, gpu_id, bar1_cookie, false, -1, 0);
    mutex_unlock(&nv_rs_dyn_bar1_revoke_lock);
}

static DEFINE_MUTEX(nv_rs_modeset_bar1_revoke_lock);
static void (*nv_rs_modeset_bar1_revoke_fn)(u32 gpu_id);

bool nv_rs_rmapi_dyn_bar1_is_live(u32 gpu_id)
{
    unsigned long flags;
    bool live = false;
    int i;

    spin_lock_irqsave(&nv_rs_rmapi_gpu_dev_lock, flags);
    for (i = 0; i < NV_RS_RMAPI_MAX_GPUS; i++) {
        struct nv_rs_rmapi_gpu_node *node = &nv_rs_rmapi_gpu_nodes[i];

        if (node->live && node->gpu_id == gpu_id) {
            live = node->dyn_bar1_runtime_live && !node->dyn_bar1_pm_lost;
            break;
        }
    }
    spin_unlock_irqrestore(&nv_rs_rmapi_gpu_dev_lock, flags);
    return live;
}

void nv_rs_modeset_register_bar1_revoke(void (*fn)(u32 gpu_id))
{
    mutex_lock(&nv_rs_modeset_bar1_revoke_lock);
    nv_rs_modeset_bar1_revoke_fn = fn;
    mutex_unlock(&nv_rs_modeset_bar1_revoke_lock);
}
EXPORT_SYMBOL(nv_rs_modeset_register_bar1_revoke);

static void nv_rs_notify_modeset_bar1_revoke(u32 gpu_id)
{
    mutex_lock(&nv_rs_modeset_bar1_revoke_lock);
    if (nv_rs_modeset_bar1_revoke_fn)
        nv_rs_modeset_bar1_revoke_fn(gpu_id);
    mutex_unlock(&nv_rs_modeset_bar1_revoke_lock);
}

static void nv_rs_rmapi_revoke_dyn_bar1_runtime(u32 gpu_id, bool pm_lost)
{
    unsigned long flags;
    int i;

    mutex_lock(&nv_rs_dyn_bar1_revoke_lock);
    mutex_lock(&nv_rs_dyn_bar1_lock);
    spin_lock_irqsave(&nv_rs_rmapi_gpu_dev_lock, flags);
    for (i = 0; i < NV_RS_RMAPI_MAX_GPUS; i++) {
        struct nv_rs_rmapi_gpu_node *node = &nv_rs_rmapi_gpu_nodes[i];

        if (node->live && node->gpu_id == gpu_id) {
            node->dyn_bar1_runtime_live = false;
            node->dyn_bar1_pm_lost |= pm_lost;
        }
    }
    spin_unlock_irqrestore(&nv_rs_rmapi_gpu_dev_lock, flags);
    mutex_unlock(&nv_rs_dyn_bar1_lock);
    nv_rs_rmapi_revoke_dyn_bar1_matching_locked(false, gpu_id, 0, false, -1, 0);
    mutex_unlock(&nv_rs_dyn_bar1_revoke_lock);
    nv_rs_notify_modeset_bar1_revoke(gpu_id);
}

static void nv_rs_rmapi_revoke_gpu_dyn_bar1(int minor, unsigned int generation, u32 gpu_id)
{
    mutex_lock(&nv_rs_dyn_bar1_revoke_lock);
    nv_rs_rmapi_revoke_dyn_bar1_matching_locked(false, 0, 0, true, minor, generation);
    mutex_unlock(&nv_rs_dyn_bar1_revoke_lock);
    nv_rs_notify_modeset_bar1_revoke(gpu_id);
}

static void nv_rs_rmapi_dyn_bar1_release_file(struct nv_rs_rmapi_file *context)
{
    struct nv_rs_dyn_bar1_map *map = NULL;

    if (!context)
        return;
    mutex_lock(&nv_rs_dyn_bar1_revoke_lock);
    mutex_lock(&nv_rs_dyn_bar1_lock);
    if (context->dyn_bar1_map) {
        map = context->dyn_bar1_map;
        context->dyn_bar1_map = NULL;
        map->context = NULL;
        map->file = NULL;
        map->revoked = true;
        list_del_init(&map->link);
    }
    mutex_unlock(&nv_rs_dyn_bar1_lock);
    mutex_unlock(&nv_rs_dyn_bar1_revoke_lock);
    if (map)
        kref_put(&map->refcount, nv_rs_dyn_bar1_free);
}

static void nv_rs_rmapi_dyn_bar1_exit_drain(void)
{
    struct nv_rs_dyn_bar1_map *map, *tmp;
    unsigned int leaked = 0;

    mutex_lock(&nv_rs_dyn_bar1_revoke_lock);
    mutex_lock(&nv_rs_dyn_bar1_lock);
    list_for_each_entry_safe(map, tmp, &nv_rs_dyn_bar1_maps, link) {
        list_del_init(&map->link);
        map->revoked = true;
        map->context = NULL;
        map->file = NULL;
        leaked++;
        kref_put(&map->refcount, nv_rs_dyn_bar1_free);
    }
    mutex_unlock(&nv_rs_dyn_bar1_lock);
    mutex_unlock(&nv_rs_dyn_bar1_revoke_lock);
    if (leaked)
        pr_warn("nvidia_rs: drained %u leaked dynamic BAR1 VMA record(s) at exit\n", leaked);
}

/* Returns 0 if handled as dynamic BAR1, 1 if not a dynamic BAR1 file, or negative errno. */
static int nv_rs_rmapi_dyn_bar1_mmap_setup(struct nv_rs_rmapi_file *context,
                                           struct vm_area_struct *vma)
{
    struct nv_rs_dyn_bar1_map *map;
    unsigned long size = vma->vm_end - vma->vm_start;

    mutex_lock(&nv_rs_dyn_bar1_lock);
    map = context->dyn_bar1_map;
    if (!map) {
        mutex_unlock(&nv_rs_dyn_bar1_lock);
        return 1;
    }
    if (map->revoked || !nv_rs_rmapi_dyn_bar1_admitted(map->minor, map->generation)) {
        mutex_unlock(&nv_rs_dyn_bar1_lock);
        return -ENODEV;
    }
    if (!size || size > map->total_bytes) {
        mutex_unlock(&nv_rs_dyn_bar1_lock);
        return -ERANGE;
    }
    kref_get(&map->refcount);
    if (!(map->protection & 2)) {
        nv_rs_vm_flags_clear(vma, VM_WRITE | VM_MAYWRITE);
        vma->vm_page_prot = vm_get_page_prot(vma->vm_flags);
    }
    vma->vm_page_prot = pgprot_writecombine(vma->vm_page_prot);
    nv_rs_vm_flags_set(vma, VM_IO | VM_PFNMAP | VM_DONTEXPAND | VM_DONTDUMP);
    vma->vm_pgoff = map->pgoff;
    vma->vm_private_data = map;
    vma->vm_ops = &nv_rs_rmapi_dyn_bar1_vm_operations;
    mutex_unlock(&nv_rs_dyn_bar1_lock);
    return 0;
}

static int nv_rs_rmapi_mmap(struct file *file, struct vm_area_struct *vma)
{
    struct nv_rs_rmapi_file *context = file->private_data;
    struct nv_rs_file_map_record mapping;
    struct nv_rs_rmapi_alloc *alloc;
    unsigned long address = vma->vm_start;
    u64 pages = (vma->vm_end - vma->vm_start) >> PAGE_SHIFT;
    bool has_map;
    int dyn_rc;

    if (vma->vm_pgoff != 0 || !(vma->vm_flags & VM_SHARED))
        return -EINVAL;

    dyn_rc = nv_rs_rmapi_dyn_bar1_mmap_setup(context, vma);
    if (dyn_rc <= 0)
        return dyn_rc;

    /* Take the mode and cookie together. A previously authorized mmap may
     * publish its VMA after a zap; its immutable old key then faults closed. */
    mutex_lock(&nv_rs_rmapi_userd_lock);
    if (context->userd_file) {
        if (!nv_rs_rmapi_userd_live_locked(context)) {
            mutex_unlock(&nv_rs_rmapi_userd_lock);
            return -ENODEV;
        }
        if (pages != 1) {
            mutex_unlock(&nv_rs_rmapi_userd_lock);
            return -ERANGE;
        }
        vma->vm_pgoff = context->userd_pgoff;
        mutex_unlock(&nv_rs_rmapi_userd_lock);
        vma->vm_page_prot = pgprot_writecombine(vma->vm_page_prot);
        nv_rs_vm_flags_set(vma, VM_IO | VM_PFNMAP | VM_DONTEXPAND | VM_DONTDUMP);
        vma->vm_ops = &nv_rs_rmapi_userd_vm_operations;
        return 0;
    }
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    has_map = nv_rs_file_map_get(context->owner, &mapping);
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    mutex_unlock(&nv_rs_rmapi_userd_lock);
    if (!has_map)
        return -EINVAL;
    if (mapping.is_io) {
        unsigned long size = vma->vm_end - vma->vm_start;
        struct nv_rs_pci *pci = NULL;
        struct pci_dev *pdev = NULL;
        struct device *plat_dev = NULL;
        unsigned long flags;
        int rc;
        if (!size || size > mapping.io_bytes) {

            return -ERANGE;
        }
        if (context->gpu < 0 || context->gpu >= NV_RS_RMAPI_MAX_GPUS)
            return -ENODEV;
        spin_lock_irqsave(&nv_rs_rmapi_gpu_dev_lock, flags);
        if (nv_rs_rmapi_gpu_nodes[context->gpu].live &&
            nv_rs_rmapi_gpu_nodes[context->gpu].generation == context->generation) {
            if (nv_rs_rmapi_gpu_nodes[context->gpu].owner)
                pci = nv_rs_gpu_owner_pci_get(nv_rs_rmapi_gpu_nodes[context->gpu].owner);
            else if (nv_rs_rmapi_gpu_nodes[context->gpu].pdev)
                pdev = pci_dev_get(nv_rs_rmapi_gpu_nodes[context->gpu].pdev);
            else if (nv_rs_rmapi_gpu_nodes[context->gpu].is_platform &&
                     nv_rs_rmapi_gpu_nodes[context->gpu].dev)
                plat_dev = get_device(nv_rs_rmapi_gpu_nodes[context->gpu].dev);
        }
        spin_unlock_irqrestore(&nv_rs_rmapi_gpu_dev_lock, flags);
        if (!pci && !pdev && !plat_dev)
            return -ENODEV;
        if (!(mapping.protection & 2)) {
            nv_rs_vm_flags_clear(vma, VM_WRITE | VM_MAYWRITE);
            vma->vm_page_prot = vm_get_page_prot(vma->vm_flags);
        }
        if (mapping.caching == 2)
            vma->vm_page_prot = pgprot_writecombine(vma->vm_page_prot);
        else
            vma->vm_page_prot = pgprot_noncached(vma->vm_page_prot);
        nv_rs_vm_flags_set(vma, VM_IO | VM_PFNMAP | VM_DONTEXPAND | VM_DONTDUMP);
        if (plat_dev) {
            if (mapping.alloc_ptr)
                rc = -EOPNOTSUPP;
            else
                rc = nv_rs_rmapi_plat_io_mmap_setup(file, vma, context->gpu,
                                                    context->generation, mapping.io_phys,
                                                    size);
            put_device(plat_dev);
            return rc;
        }
        if (mapping.alloc_ptr) {
            const struct nv_rs_io_scatter *sc = (const struct nv_rs_io_scatter *)mapping.alloc_ptr;
            unsigned long cur_addr = vma->vm_start;
            unsigned long rem = size;
            u32 seg_i;
            rc = 0;
            for (seg_i = 0; seg_i < sc->count && rem > 0; seg_i++) {
                unsigned long take = (unsigned long)min_t(u64, rem, sc->segs[seg_i].io_bytes);
                rc = remap_pfn_range(vma, cur_addr, sc->segs[seg_i].io_phys >> PAGE_SHIFT,
                                     take, vma->vm_page_prot);
                if (rc)
                    break;
                cur_addr += take;
                rem -= take;
            }
            if (!rc && rem != 0)
                rc = -ERANGE;
        } else {
            rc = remap_pfn_range(vma, vma->vm_start, mapping.io_phys >> PAGE_SHIFT,
                                 size, vma->vm_page_prot);
        }
        if (pci)
            nv_rs_pci_put(pci);
        if (pdev)
            pci_dev_put(pdev);
        return rc;
    }
    alloc = (struct nv_rs_rmapi_alloc *)mapping.alloc_ptr;
    if (!alloc || alloc->external_dma || mapping.page_index + pages > alloc->count)
        return -ERANGE;
    if (!(mapping.protection & 2)) {
        nv_rs_vm_flags_clear(vma, VM_WRITE | VM_MAYWRITE);
        vma->vm_page_prot = vm_get_page_prot(vma->vm_flags);
    }
    /* nvidia_mmap: nv_encode_caching(at->cache_type) before nvidia_mmap_sysmem (580.178.04 nv-mmap.c:328-394,
     * 699-708; 620.73.04 nv-mmap.c:346-363 uses pgprot_writecombine / pgprot_noncached as here). The type is the
     * one nv_rs_rmapi_pin_scan counts this area as. */
    switch (nv_rs_rmapi_user_cache(alloc)) {
    case 2:
        vma->vm_page_prot = pgprot_writecombine(vma->vm_page_prot);
        break;
    case 1:
        vma->vm_page_prot = pgprot_noncached(vma->vm_page_prot);
        break;
    default:
        break;
    }
    nv_rs_vm_flags_set(vma, VM_DONTEXPAND | VM_DONTDUMP);
    if (alloc->coherent_cpu) {
        vma->vm_pgoff = mapping.page_index;
        return dma_mmap_coherent(alloc->coherent_dev, vma, alloc->coherent_cpu,
                                 alloc->coherent_dma, alloc->coherent_bytes);
    }
    vma->vm_ops = &nv_rs_rmapi_vm_operations;
    /* NV_VMA_PRIVATE(vma) = at (580.178.04 nv-mmap.c:706); read by nv_rs_rmapi_area_alloc */
    vma->vm_private_data = alloc;
#ifdef NV_RS_HAVE_VM_INSERT_PAGES
    /* Master now batches all ordinary mappings. Preserve that policy on
     * kernels exporting vm_insert_pages; retain the scalar compatibility
     * path and the guest-only comparison/fault controls. */
#ifdef NV_RS_PCI_TEST_EDU
    if (READ_ONCE(nv_rs_guest_batch_pages)) {
#else
    {
#endif
        unsigned long remaining = pages;
        int rc;
#ifdef NV_RS_PCI_TEST_EDU
        if (pages >= ARRAY_SIZE(nv_rs_guest_batch_retry_refs) &&
            READ_ONCE(nv_rs_guest_batch_fail)) {
            /* Simulate an error after real insertion of a prefix. The
             * mmap unwind must release those page references, not retry. */
            unsigned long prefix = 8;
            unsigned int n;
            WRITE_ONCE(nv_rs_guest_batch_fail, false);
            if (nv_rs_guest_batch_retry_owner) {
                pr_err("NV_RS_VM_FAIL batch retry not consumed\n");
                return -EAGAIN;
            }
            for (n = 0; n < ARRAY_SIZE(nv_rs_guest_batch_retry_refs); ++n)
                nv_rs_guest_batch_retry_refs[n] =
                    page_count(alloc->pages[mapping.page_index + n]);
            rc = vm_insert_pages(vma, address,
                                 &alloc->pages[mapping.page_index], &prefix);
            if (rc || prefix)
                pr_err("NV_RS_VM_FAIL batch prefix insertion\n");
            else {
                nv_rs_guest_batch_retry_index = mapping.page_index;
                nv_rs_guest_batch_retry_owner = (unsigned long)file;
                pr_info("NV_RS_VM_BATCH_PARTIAL_FAIL\n");
            }
            return -EAGAIN;
        }
        if (pages >= ARRAY_SIZE(nv_rs_guest_batch_retry_refs) &&
            nv_rs_guest_batch_retry_owner == (unsigned long)file &&
            nv_rs_guest_batch_retry_index == mapping.page_index) {
            unsigned int n;
            nv_rs_guest_batch_retry_owner = 0;
            for (n = 0; n < ARRAY_SIZE(nv_rs_guest_batch_retry_refs); ++n) {
                if (page_count(alloc->pages[mapping.page_index + n]) !=
                    nv_rs_guest_batch_retry_refs[n]) {
                    pr_err("NV_RS_VM_FAIL batch prefix reference leak\n");
                    return -EAGAIN;
                }
            }
            pr_info("NV_RS_VM_BATCH_REFS_RESTORED\n");
        }
#endif
        rc = vm_insert_pages(vma, address, &alloc->pages[mapping.page_index],
                             &remaining);
        /* The mmap caller tears down any partial insertion. Do not
         * replay the same address range or release the file's allocation. */
        if (rc || remaining)
            return -EAGAIN;
        return 0;
    }
#endif
    {
        u64 index;

        for (index = mapping.page_index; index < mapping.page_index + pages; index++) {
            /* On failure the caller removes the area and with it the pages inserted so far. */
            if (vm_insert_page(vma, address, alloc->pages[index]))
                return -EAGAIN;
            address += PAGE_SIZE;
        }
    }
    return 0;
}

/* Post a dataless OS event to `owner` (matching stock `nv_post_event` without data).
 * Caller must hold `nv_rs_rmapi_lock` or an `rcu_read_lock()` section entered before
 * `nv_rs_rmapi_release` purged `owner` and deferred `kfree_rcu(context, rcu)`. */
void nv_rs_rmapi_file_post(u64 owner)
{
    struct nv_rs_rmapi_file *context = (struct nv_rs_rmapi_file *)(unsigned long)owner;
    if (!context)
        return;
    if (!test_bit(0, &context->events) && !test_and_set_bit(0, &context->events)) {
        smp_mb__after_atomic();
        if (waitqueue_active(&context->wait))
            wake_up_interruptible_poll(&context->wait, EPOLLPRI | EPOLLIN);
    }
}

/* Post a data-bearing OS event to `owner` (matching stock `nv_post_event(..., data_valid=TRUE)`).
 * Caller must hold `nv_rs_rmapi_lock` so `context` remains live until `nv_rs_rmapi_close`.
 * Returns `true` when queued, `false` on allocation or queue-capacity failure. */
bool nv_rs_rmapi_file_post_data(u64 owner, u32 h_object, u32 notify_index, u32 info32, u16 info16)
{
    struct nv_rs_rmapi_file *context = (struct nv_rs_rmapi_file *)(unsigned long)owner;
    struct nv_rs_rmapi_event_node *node;
    unsigned long flags;
    bool queued = false;

    if (!context)
        return false;
    node = kmalloc(sizeof(*node), GFP_ATOMIC);
    if (!node)
        return false;
    node->h_object = h_object;
    node->notify_index = notify_index;
    node->info32 = info32;
    node->info16 = info16;

    spin_lock_irqsave(&context->event_lock, flags);
    if (context->event_queue_len < NV_RS_EVENT_QUEUE_MAX) {
        list_add_tail(&node->list, &context->event_queue);
        context->event_queue_len++;
        queued = true;
    }
    spin_unlock_irqrestore(&context->event_lock, flags);

    if (!queued) {
        kfree(node);
        return false;
    }
    smp_mb();
    if (waitqueue_active(&context->wait))
        wake_up_interruptible(&context->wait);
    return true;
}

/* The engines' non-stall interrupts of `gpu` whose event slots are in `mask` happened (ga10x_events.rs, from an IRQ
 * thread): the OS-event files registered for them are posted (nv_rs_gpu_events). The lock is only tried: -EBUSY while
 * the node is busy (the caller tries again; it never waits, so stopping it under the lock cannot deadlock); otherwise
 * the number of non-stall events registered on the GPU. */
#ifndef NV_RS_PCI_TEST_EDU /* the guest test module has no GA10x / GV100 event code */
int nv_rs_rmapi_engine_events(u32 gpu, u32 mask);
int nv_rs_rmapi_engine_events(u32 gpu, u32 mask)
{
    extern u32 nv_rs_gpu_events(void *node, u32 gpu, u32 mask);
    int n;

    if (!mutex_trylock(&nv_rs_rmapi_lock))
        return -EBUSY;
    n = nv_rs_rmapi_state ? (int)nv_rs_gpu_events(nv_rs_rmapi_state, gpu, mask) : 0;
    mutex_unlock(&nv_rs_rmapi_lock);
    return n;
}

/* An IRQ thread ran out of tries (the node busy for ~200 ms in one go): the slots stay pending in the event code and
 * this work posts them once the lock is free (nv_rs_gpu_events_retry), without waiting for another interrupt. It
 * only tries the lock too (again every 5 ms), so a teardown holding the lock never waits for it; cancelled at node
 * exit. */
struct nv_rs_pending_modeset {
    u32 gpu_id;
    u32 vblank_heads;
    u32 plug_mask;
    u32 unplug_mask;
};

static void nv_rs_rmapi_events_retry_fn(struct work_struct *work);
static DECLARE_DELAYED_WORK(nv_rs_rmapi_events_retry, nv_rs_rmapi_events_retry_fn);
static void nv_rs_rmapi_events_retry_fn(struct work_struct *work)
{
    extern u32 nv_rs_gpu_events_retry(void *node, struct nv_rs_pending_modeset *out, u32 cap);
    extern void nv_rs_gpu_events_dispatch_modeset(const struct nv_rs_pending_modeset *items, u32 count);
    extern void nv_rs_gpu_dispatch_pending_kcbs(void);
    static struct nv_rs_pending_modeset pending[NV_RS_RMAPI_MAX_GPUS];
    u32 count = 0;

    if (!mutex_trylock(&nv_rs_rmapi_lock)) {
        schedule_delayed_work(&nv_rs_rmapi_events_retry, msecs_to_jiffies(1));
        return;
    }
    if (nv_rs_rmapi_state)
        count = nv_rs_gpu_events_retry(nv_rs_rmapi_state, pending, ARRAY_SIZE(pending));
    mutex_unlock(&nv_rs_rmapi_lock);
    if (count > 0)
        nv_rs_gpu_events_dispatch_modeset(pending, count);
    nv_rs_gpu_dispatch_pending_kcbs();
    if (count >= ARRAY_SIZE(pending))
        schedule_delayed_work(&nv_rs_rmapi_events_retry, msecs_to_jiffies(1));
}

void nv_rs_rmapi_engine_events_later(void);
void nv_rs_rmapi_engine_events_later(void)
{
    schedule_delayed_work(&nv_rs_rmapi_events_retry, msecs_to_jiffies(1));
}

void nv_rs_rmapi_engine_events_now(void);
void nv_rs_rmapi_engine_events_now(void)
{
    mod_delayed_work(NV_RS_SYSTEM_PERCPU_WQ, &nv_rs_rmapi_events_retry, 0);
}

#define NV_RS_FAST_NONSTALL_MAX 64

struct nv_rs_fast_nonstall_entry {
    u32 gpu_id;
    u32 slot_mask;
    u64 owner;
};

struct nv_rs_fast_nonstall_gpu {
    u32 gpu_id;
    u32 fallback_mask;
};

struct nv_rs_fast_nonstall_unposted {
    u32 gpu_id;
    u32 mask;
};

static DEFINE_SPINLOCK(nv_rs_fast_nonstall_lock);
static struct nv_rs_fast_nonstall_entry nv_rs_fast_nonstall_entries[NV_RS_FAST_NONSTALL_MAX];
static struct nv_rs_fast_nonstall_gpu nv_rs_fast_nonstall_gpus[NV_RS_RMAPI_MAX_GPUS];
static u32 nv_rs_fast_nonstall_count;
static u32 nv_rs_fast_nonstall_gpu_count;
static bool nv_rs_fast_nonstall_has_async;
static bool nv_rs_fast_nonstall_overflow;
static bool nv_rs_fast_nonstall_ready;
static struct nv_rs_fast_nonstall_unposted nv_rs_fast_nonstall_unposted[NV_RS_RMAPI_MAX_GPUS];
static u32 nv_rs_fast_nonstall_unposted_count;
static u32 nv_rs_fast_nonstall_unposted_all;

static void nv_rs_fast_nonstall_mark_unposted_locked(u32 gpu_id, u32 mask)
{
    u32 i;

    if (!mask)
        return;
    for (i = 0; i < nv_rs_fast_nonstall_unposted_count; i++) {
        if (nv_rs_fast_nonstall_unposted[i].gpu_id == gpu_id) {
            nv_rs_fast_nonstall_unposted[i].mask |= mask;
            return;
        }
    }
    if (nv_rs_fast_nonstall_unposted_count < NV_RS_RMAPI_MAX_GPUS) {
        nv_rs_fast_nonstall_unposted[nv_rs_fast_nonstall_unposted_count].gpu_id = gpu_id;
        nv_rs_fast_nonstall_unposted[nv_rs_fast_nonstall_unposted_count].mask = mask;
        nv_rs_fast_nonstall_unposted_count++;
    } else {
        nv_rs_fast_nonstall_unposted_all |= mask;
    }
}

void nv_rs_rmapi_nonstall_fast_sync(const struct nv_rs_fast_nonstall_entry *entries,
                                    u32 count,
                                    const struct nv_rs_fast_nonstall_gpu *gpus,
                                    u32 gpu_count,
                                    bool has_async,
                                    bool overflow);
void nv_rs_rmapi_nonstall_fast_sync(const struct nv_rs_fast_nonstall_entry *entries,
                                    u32 count,
                                    const struct nv_rs_fast_nonstall_gpu *gpus,
                                    u32 gpu_count,
                                    bool has_async,
                                    bool overflow)
{
    unsigned long flags;
    u32 n_ent = count > NV_RS_FAST_NONSTALL_MAX ? NV_RS_FAST_NONSTALL_MAX : count;
    u32 n_gpu = gpu_count > NV_RS_RMAPI_MAX_GPUS ? NV_RS_RMAPI_MAX_GPUS : gpu_count;

    spin_lock_irqsave(&nv_rs_fast_nonstall_lock, flags);
    nv_rs_fast_nonstall_has_async = has_async;
    if (overflow || count > NV_RS_FAST_NONSTALL_MAX || gpu_count > NV_RS_RMAPI_MAX_GPUS) {
        nv_rs_fast_nonstall_overflow = true;
        nv_rs_fast_nonstall_count = 0;
        nv_rs_fast_nonstall_gpu_count = 0;
    } else {
        u32 i;

        nv_rs_fast_nonstall_overflow = false;
        for (i = 0; i < n_ent; i++)
            nv_rs_fast_nonstall_entries[i] = entries[i];
        for (i = 0; i < n_gpu; i++)
            nv_rs_fast_nonstall_gpus[i] = gpus[i];
        nv_rs_fast_nonstall_count = n_ent;
        nv_rs_fast_nonstall_gpu_count = n_gpu;
    }
    nv_rs_fast_nonstall_ready = true;
    spin_unlock_irqrestore(&nv_rs_fast_nonstall_lock, flags);
}

static void nv_rs_rmapi_fast_nonstall_purge_owner(u64 owner)
{
    unsigned long flags;
    u32 i = 0;

    spin_lock_irqsave(&nv_rs_fast_nonstall_lock, flags);
    while (i < nv_rs_fast_nonstall_count) {
        if (nv_rs_fast_nonstall_entries[i].owner == owner) {
            nv_rs_fast_nonstall_entries[i] =
                nv_rs_fast_nonstall_entries[--nv_rs_fast_nonstall_count];
        } else {
            i++;
        }
    }
    spin_unlock_irqrestore(&nv_rs_fast_nonstall_lock, flags);
}

static void nv_rs_rmapi_fast_nonstall_reset(void)
{
    unsigned long flags;

    spin_lock_irqsave(&nv_rs_fast_nonstall_lock, flags);
    nv_rs_fast_nonstall_count = 0;
    nv_rs_fast_nonstall_gpu_count = 0;
    nv_rs_fast_nonstall_has_async = false;
    nv_rs_fast_nonstall_overflow = false;
    nv_rs_fast_nonstall_ready = false;
    nv_rs_fast_nonstall_unposted_count = 0;
    nv_rs_fast_nonstall_unposted_all = 0;
    spin_unlock_irqrestore(&nv_rs_fast_nonstall_lock, flags);
}

/* Marks the C fast-post snapshot temporarily not-ready before mutating Rust event/action
 * state so any concurrent hardirq falls back to the IRQ thread under `nv_rs_rmapi_lock`. */
void nv_rs_rmapi_nonstall_fast_invalidate(void);
void nv_rs_rmapi_nonstall_fast_invalidate(void)
{
    unsigned long flags;

    spin_lock_irqsave(&nv_rs_fast_nonstall_lock, flags);
    nv_rs_fast_nonstall_ready = false;
    spin_unlock_irqrestore(&nv_rs_fast_nonstall_lock, flags);
}

/* Lockless hardirq-safe fast non-stall posting (mirroring stock `unix_intr.c:312-318`).
 * Always posts matching OS-event files in hardirq for the full fired `mask` unless the
 * table is unready/overflowed, returning only the subset of `mask` bits that still
 * require IRQ-thread work (async SEMSURF/MemMapper waiters, KCBs, or overflow). */
u32 nv_rs_rmapi_fast_post_nonstall(u32 gpu_id, u32 mask);
u32 nv_rs_rmapi_fast_post_nonstall(u32 gpu_id, u32 mask)
{
    u64 owners[NV_RS_FAST_NONSTALL_MAX];
    unsigned long flags;
    u32 i, remaining = 0, n_post = 0;

    if (!mask)
        return 0;
    /* Pin any matched `nv_rs_rmapi_file` contexts via RCU so we can drop the global
     * snapshot spinlock before calling `wake_up_interruptible_poll`, avoiding cross-GPU
     * lock contention while waiters are woken. `nv_rs_rmapi_release` purges
     * `context->owner` under `nv_rs_fast_nonstall_lock` before `kfree_rcu`. */
    rcu_read_lock();
    spin_lock_irqsave(&nv_rs_fast_nonstall_lock, flags);
    if (unlikely(!nv_rs_fast_nonstall_ready || nv_rs_fast_nonstall_overflow)) {
        nv_rs_fast_nonstall_mark_unposted_locked(gpu_id, mask);
        spin_unlock_irqrestore(&nv_rs_fast_nonstall_lock, flags);
        rcu_read_unlock();
        return mask;
    }
    for (i = 0; i < nv_rs_fast_nonstall_count; i++) {
        if (nv_rs_fast_nonstall_entries[i].gpu_id == gpu_id &&
            (nv_rs_fast_nonstall_entries[i].slot_mask & mask) != 0 &&
            n_post < NV_RS_FAST_NONSTALL_MAX) {
            owners[n_post++] = nv_rs_fast_nonstall_entries[i].owner;
        }
    }
    if (nv_rs_fast_nonstall_has_async) {
        remaining = mask;
    } else {
        for (i = 0; i < nv_rs_fast_nonstall_gpu_count; i++) {
            if (nv_rs_fast_nonstall_gpus[i].gpu_id == gpu_id) {
                remaining = mask & nv_rs_fast_nonstall_gpus[i].fallback_mask;
                break;
            }
        }
    }
    spin_unlock_irqrestore(&nv_rs_fast_nonstall_lock, flags);
    for (i = 0; i < n_post; i++)
        nv_rs_rmapi_file_post(owners[i]);
    rcu_read_unlock();
    return remaining;
}

/* Returns and clears the subset of `mask` slots on `gpu_id` whose OS-events were NOT
 * fast-posted in hardirq, preventing both double-posting and lost wakeups across
 * unready/overflow -> ready transitions. */
u32 nv_rs_rmapi_nonstall_fast_take_unposted(u32 gpu_id, u32 mask);
u32 nv_rs_rmapi_nonstall_fast_take_unposted(u32 gpu_id, u32 mask)
{
    unsigned long flags;
    u32 i, unposted = 0;

    if (!mask)
        return 0;
    spin_lock_irqsave(&nv_rs_fast_nonstall_lock, flags);
    if (unlikely(nv_rs_fast_nonstall_unposted_all != 0)) {
        unposted |= nv_rs_fast_nonstall_unposted_all & mask;
        nv_rs_fast_nonstall_unposted_all &= ~mask;
    }
    for (i = 0; i < nv_rs_fast_nonstall_unposted_count; i++) {
        if (nv_rs_fast_nonstall_unposted[i].gpu_id == gpu_id) {
            unposted |= nv_rs_fast_nonstall_unposted[i].mask & mask;
            nv_rs_fast_nonstall_unposted[i].mask &= ~mask;
            if (nv_rs_fast_nonstall_unposted[i].mask == 0) {
                nv_rs_fast_nonstall_unposted[i] =
                    nv_rs_fast_nonstall_unposted[--nv_rs_fast_nonstall_unposted_count];
            }
            break;
        }
    }
    spin_unlock_irqrestore(&nv_rs_fast_nonstall_lock, flags);
    return unposted;
}
#endif

static __poll_t nv_rs_rmapi_poll(struct file *file, poll_table *wait)
{
    struct nv_rs_rmapi_file *context = file->private_data;
    unsigned long flags;
    bool has_data;
    if (!(file->f_flags & O_NONBLOCK) && wait) {
        poll_wait(file, &context->wait, wait);
        /* Order waitqueue insertion before the pending checks below on all kernels
         * (Linux v6.0..v6.12 poll_wait lacks a full barrier before upstream cacd9ae4bf80). */
        smp_mb();
    }
    spin_lock_irqsave(&context->event_lock, flags);
    has_data = !list_empty(&context->event_queue);
    spin_unlock_irqrestore(&context->event_lock, flags);
    if (has_data) {
        clear_bit(0, &context->events);
        return EPOLLPRI | EPOLLIN;
    }
    /* Fast-skip atomic LOCK BTR when no dataless event is pending (memory-ordered after poll_wait). */
    if (!test_bit(0, &context->events))
        return 0;
    /* Report a posted dataless event once, matching stock `nvidia_poll`. */
    if (test_and_clear_bit(0, &context->events))
        return EPOLLPRI | EPOLLIN;
    return 0;
}

static const struct file_operations nv_rs_rmapi_operations = {
    .owner = THIS_MODULE, .open = nv_rs_rmapi_open, .release = nv_rs_rmapi_release,
    .unlocked_ioctl = nv_rs_rmapi_ioctl,
#ifdef CONFIG_COMPAT
    .compat_ioctl = nv_rs_rmapi_compat_ioctl,
#endif
    .mmap = nv_rs_rmapi_mmap, .poll = nv_rs_rmapi_poll,
    /* Match stock 580.178.04 nvidia_fops: omit .llseek (NULL -> -ESPIPE on all kernels). */
};
static const struct file_operations nv_rs_rmapi_gpu_operations = {
    .owner = THIS_MODULE, .open = nv_rs_rmapi_gpu_open_file, .release = nv_rs_rmapi_release,
    .unlocked_ioctl = nv_rs_rmapi_ioctl,
#ifdef CONFIG_COMPAT
    .compat_ioctl = nv_rs_rmapi_compat_ioctl,
#endif
    .mmap = nv_rs_rmapi_mmap, .poll = nv_rs_rmapi_poll,
    /* Match stock 580.178.04 nvidia_fops: omit .llseek (NULL -> -ESPIPE on all kernels). */
};
static const struct file_operations nv_rs_rmapi_gpu_cdev_operations = {
    .owner = THIS_MODULE, .open = nv_rs_rmapi_gpu_cdev_open, .release = nv_rs_rmapi_release,
    .unlocked_ioctl = nv_rs_rmapi_ioctl,
#ifdef CONFIG_COMPAT
    .compat_ioctl = nv_rs_rmapi_compat_ioctl,
#endif
    .mmap = nv_rs_rmapi_mmap, .poll = nv_rs_rmapi_poll,
};
static struct miscdevice nv_rs_rmapi_device = {
    .minor = MISC_DYNAMIC_MINOR, .name = "nvidia-rs-rmapi-ctl",
    .fops = &nv_rs_rmapi_operations, .mode = 0666,
};

/* NV_IS_CONSOLE_MAPPED (nv.h): a console at the start of the FB BAR (OS BAR 1) or at IMEM BAR (OS BAR 3) + 16 MiB. */
static bool nv_rs_rmapi_console_mapped(struct pci_dev *pdev, u64 addr)
{
    return (pci_resource_len(pdev, nv_rs_pci_bar_index(pdev, 1)) != 0 && addr == pci_resource_start(pdev, nv_rs_pci_bar_index(pdev, 1))) ||
           (pci_resource_len(pdev, nv_rs_pci_bar_index(pdev, 2)) != 0 && addr == pci_resource_start(pdev, nv_rs_pci_bar_index(pdev, 2)) + 0x1000000);
}

/* Bit 0 of nv_rs_rmapi_gpu.reserved: the GPU is the primary device (PDB_PROP_GPU_PRIMARY_DEVICE, the BOOT_MASTER
 * bit of NV0000_CTRL_GPU_ID_INFO). Stock sets it from nv->primary_vga (nv-pci.c: the ROM resource carries
 * IORESOURCE_ROM_SHADOW, i.e. the boot VGA device on x86) or a firmware framebuffer console on the GPU
 * (rm_get_uefi_console_status -> nv_get_screen_info). Of nv_get_screen_info, two of its three sources are taken:
 * the firmware's screen_info where the kernel exports it (NV_CHECK_EXPORT_SYMBOL(screen_info); sysfb_primary_display
 * .screen on kernels that no longer export screen_info itself, NV_RS_FIRMWARE_SCREEN: a framebuffer console,
 * orig_video_isVGA > 1, whose base is NV_IS_CONSOLE_MAPPED on this GPU, whichever driver now owns it: efifb,
 * simplefb or simpledrm), then the resource tree: the first child resource of the FB or IMEM BAR, at a console address,
 * whose name ends in "fb" (efifb, vesafb, BOOTFB of the simple-framebuffer device). The registered fbdev list
 * (num_registered_fb, CONFIG_FB) that stock reads first is not. */
bool nv_rs_rmapi_primary_vga(struct pci_dev *pdev)
{
    return (pci_resource_flags(pdev, PCI_ROM_RESOURCE) & IORESOURCE_ROM_SHADOW) == IORESOURCE_ROM_SHADOW;
}

/* nv_get_screen_info (615.71.09 nv.c:6484) without its first source: the firmware's screen_info when its console is
 * NV_IS_CONSOLE_MAPPED on this GPU (size lfb_height * lfb_linelength, returned even when 0), otherwise the first child
 * resource of the FB or IMEM BAR (615 nv.c:6620ff looks at that one only) that is NV_IS_CONSOLE_MAPPED and whose name
 * ends in "fb" (resource_size). */
u64 nv_rs_rmapi_console_size(struct pci_dev *pdev)
{
    const int bars[2] = { nv_rs_pci_bar_index(pdev, 1), nv_rs_pci_bar_index(pdev, 2) };
    int i;
#ifdef NV_RS_FIRMWARE_SCREEN
    {
        const struct screen_info *si = NV_RS_FIRMWARE_SCREEN;
        if (si->orig_video_isVGA > 1) {
            u64 base = si->lfb_base;
#if defined(VIDEO_CAPABILITY_64BIT_BASE)
            if (si->capabilities & VIDEO_CAPABILITY_64BIT_BASE)
                base |= (u64)si->ext_lfb_base << 32;
#endif
            if (nv_rs_rmapi_console_mapped(pdev, base))
                return (u64)si->lfb_height * (u64)si->lfb_linelength;
        }
    }
#endif
    for (i = 0; i < 2; i++) {
        const struct resource *res = pdev->resource[bars[i]].child;
        size_t len;
        if (!res || !res->name || !nv_rs_rmapi_console_mapped(pdev, res->start))
            continue;
        len = strlen(res->name);
        if (len > 2 && !strcasecmp(res->name + len - 2, "fb"))
            return resource_size(res);
    }
    return 0;
}

/* rm_get_uefi_console_status (osapi.c:5632) is fbSize != 0. */
static u8 nv_rs_rmapi_primary_device(struct pci_dev *pdev)
{
    return nv_rs_rmapi_primary_vga(pdev) || nv_rs_rmapi_console_size(pdev) != 0;
}

/* Lists the GPU on the control node and creates its device node
 * /dev/nvidia-rs-rmapi-gpu<minor>. Returns the minor number or a negative errno. */
int nv_rs_rmapi_node_gpu_add_desc(const struct nv_rs_rmapi_gpu_desc *desc)
{
    struct nv_rs_rmapi_gpu gpu;
    struct nv_rs_rmapi_gpu_node *node;
    int minor, result;
    if (!nv_rs_rmapi_state)
        return -ENODEV;
    if (!desc)
        return -EINVAL;
    gpu = (struct nv_rs_rmapi_gpu){
        .domain = desc->domain, .bus = desc->bus,
        .slot = desc->slot, .function = desc->function,
        .reserved = (desc->primary & 0x1)
            | (nv_rs_dev_has_translating_iommu(desc->dev) ? 0x2 : 0),
        .vendor = desc->vendor, .device = desc->device, .irq = desc->irq,
        .bar0 = desc->bar0, .bar0_size = desc->bar0_size,
        .bar1 = desc->bar1, .bar1_size = desc->bar1_size,
        .bar2 = desc->bar2, .bar2_size = desc->bar2_size,
        .subsystem_vendor = desc->subsystem_vendor, .subsystem = desc->subsystem,
        .revision = desc->revision, .boot0 = desc->boot0,
        .pci_class = desc->pci_class,
    };
    nv_rs_rmapi_lock_acquire();
    minor = nv_rs_rmapi_gpu_add(nv_rs_rmapi_state, &gpu);
    if (minor >= NV_RS_RMAPI_MAX_GPUS || (minor >= 0 && nv_rs_rmapi_gpu_nodes[minor].live)) {
        nv_rs_rmapi_gpu_remove(nv_rs_rmapi_state, gpu.domain, gpu.bus, gpu.slot);
        minor = -ENOSPC;
    }
    mutex_unlock(&nv_rs_rmapi_lock);
    if (minor < 0)
        return minor;
    /* Registered outside the lock: an open may arrive at once and takes the lock. */
    node = &nv_rs_rmapi_gpu_nodes[minor];
    memset(&node->misc, 0, sizeof(node->misc));
    snprintf(node->name, sizeof(node->name), "nvidia-rs-rmapi-gpu%d", minor);
    node->misc.minor = MISC_DYNAMIC_MINOR;
    node->misc.name = node->name;
    node->misc.fops = &nv_rs_rmapi_gpu_operations;
    node->misc.mode = 0666;
    nv_rs_rmapi_lock_acquire();
    node->read32 = desc->read32;
    node->release = desc->release;
    node->cookie = desc->cookie;
    node->minor_index = minor;
    {
        unsigned long flags;
        u32 gpu_id = (((u32)gpu.domain & 0xffffU) << 16) | ((u32)gpu.bus << 8) | (u32)gpu.slot;
#ifdef CONFIG_PCI
        struct pci_dev *pdev = (desc->dev && dev_is_pci(desc->dev)) ? to_pci_dev(desc->dev) : NULL;
#else
        struct pci_dev *pdev = NULL;
#endif
        node->generation = nv_rs_gpu_slot_activate((u32)minor, gpu_id,
                                                   gpu.bar0, gpu.bar0_size,
                                                   gpu.bar1, gpu.bar1_size);
        spin_lock_irqsave(&nv_rs_rmapi_gpu_dev_lock, flags);
        node->dev = desc->dev;
        node->pdev = pdev;
        node->gpu_id = gpu_id;
        node->boot0 = desc->boot0;
        node->dma_bits = desc->dma_bits ? desc->dma_bits
                                        : nv_rs_uvm_dma_bits_for_boot0(desc->boot0);
        node->device_id = desc->device;
        node->irq = desc->irq;
        node->is_platform = desc->dev && !pdev;
        atomic_set(&node->idle_pstate_mode, 0);
        atomic64_set(&node->idle_pstate_transitions, 0);
        atomic64_set(&node->idle_pstate_total_secs, 0);
        atomic64_set(&node->power_cap_mw, 0);
        atomic_set(&node->tensor_fp32_rate, 0);
        atomic_set(&node->gcx_support, 0);
        /* GP100/GP104 use a dedicated BAR1 root in the opt-in legacy runtime. */
        node->pascal_userd_gpu = (desc->boot0 >> 20 & 0x1ff) == 0x130 ||
                                (desc->boot0 >> 20 & 0x1ff) == 0x134;
        node->userd_runtime_live = false;
        node->userd_pm_lost = false;
        node->dyn_bar1_runtime_live = false;
        node->dyn_bar1_pm_lost = false;
        node->live = true;
        spin_unlock_irqrestore(&nv_rs_rmapi_gpu_dev_lock, flags);
    }
    mutex_unlock(&nv_rs_rmapi_lock);
    result = misc_register(&node->misc);
    if (result) {
        unsigned long flags;
        nv_rs_rmapi_lock_acquire();
        node->read32 = NULL;
        node->release = NULL;
        node->cookie = NULL;
        spin_lock_irqsave(&nv_rs_rmapi_gpu_dev_lock, flags);
        node->live = false;
        node->userd_runtime_live = false;
        node->dyn_bar1_runtime_live = false;
        node->dyn_bar1_pm_lost = false;
        node->dev = NULL;
        node->pdev = NULL;
        spin_unlock_irqrestore(&nv_rs_rmapi_gpu_dev_lock, flags);
        node->generation = nv_rs_gpu_slot_deactivate((u32)minor);
        nv_rs_rmapi_gpu_remove(nv_rs_rmapi_state, gpu.domain, gpu.bus, gpu.slot);
        mutex_unlock(&nv_rs_rmapi_lock);
        return result;
    }
    if (nv_rs_compat_gpu_registered && nv_rs_compat_class) {
        struct device *cdev_dev = device_create(nv_rs_compat_class, desc->dev,
                                                MKDEV(NV_RS_COMPAT_MAJOR, (unsigned int)minor),
                                                NULL, "nvidia%d", minor);
        if (IS_ERR(cdev_dev))
            pr_warn("nvidia_rs: compat /dev/nvidia%d device_create failed (%ld)\n",
                    minor, PTR_ERR(cdev_dev));
    }
    nv_rs_modeset_register_gpu(((gpu.domain & 0xffffU) << 16) | ((u32)gpu.bus << 8) | (u32)gpu.slot,
                               gpu.domain, gpu.bus, gpu.slot, gpu.function, desc->dev);
#ifdef CONFIG_PROC_FS
    if (nv_rs_proc_gpus) {
        snprintf(node->bdf, sizeof(node->bdf), "%04x:%02x:%02x.%u",
                 gpu.domain, gpu.bus, gpu.slot, gpu.function);
        node->proc_dir = proc_mkdir(node->bdf, nv_rs_proc_gpus);
        if (node->proc_dir) {
            proc_create_single_data("information", 0444, node->proc_dir,
                                    nv_rs_proc_gpu_info_show, node);
            proc_create_single_data("power", 0444, node->proc_dir,
                                    nv_rs_proc_gpu_power_show, node);
            proc_create_single_data("registry", 0444, node->proc_dir,
                                    nv_rs_proc_gpu_registry_show, node);
        }
    }
    /* Stock creates capabilities/gpu<minor>/mig for every GPU; the gi/ci files appear only
     * once MIG is enabled, which no Volta can do. Its own tree, so a failed gpus/ directory
     * must not skip it. */
    if (nv_rs_proc_caps) {
        char caps_name[16];

        snprintf(caps_name, sizeof(caps_name), "gpu%d", node->minor_index);
        node->caps_dir = proc_mkdir(caps_name, nv_rs_proc_caps);
        if (node->caps_dir)
            proc_mkdir("mig", node->caps_dir);
    }
#endif
    return minor;
}

/* The live node of gpu_id, or NULL. The caller holds nv_rs_rmapi_gpu_dev_lock. */
static struct nv_rs_rmapi_gpu_node *nv_rs_rmapi_live_gpu_node_locked(u32 gpu_id)
{
    int i;

    for (i = 0; i < NV_RS_RMAPI_MAX_GPUS; i++) {
        if (nv_rs_rmapi_gpu_nodes[i].live && nv_rs_rmapi_gpu_nodes[i].gpu_id == gpu_id)
            return &nv_rs_rmapi_gpu_nodes[i];
    }
    return NULL;
}

void nv_rs_rmapi_update_power_telemetry(u32 gpu_id, u8 idle_mode, u64 transitions,
                                        u64 idle_secs, u32 power_cap_mw)
{
    struct nv_rs_rmapi_gpu_node *node;
    unsigned long flags;

    spin_lock_irqsave(&nv_rs_rmapi_gpu_dev_lock, flags);
    node = nv_rs_rmapi_live_gpu_node_locked(gpu_id);
    if (node) {
        atomic_set(&node->idle_pstate_mode, idle_mode ? 1 : 0);
        atomic64_set(&node->idle_pstate_transitions, (s64)transitions);
        atomic64_set(&node->idle_pstate_total_secs, (s64)idle_secs);
        atomic64_set(&node->power_cap_mw, (s64)power_cap_mw);
    }
    spin_unlock_irqrestore(&nv_rs_rmapi_gpu_dev_lock, flags);
}

void nv_rs_rmapi_set_power_cap_mw(u32 gpu_id, u32 power_cap_mw)
{
    struct nv_rs_rmapi_gpu_node *node;
    unsigned long flags;

    spin_lock_irqsave(&nv_rs_rmapi_gpu_dev_lock, flags);
    node = nv_rs_rmapi_live_gpu_node_locked(gpu_id);
    if (node)
        atomic64_set(&node->power_cap_mw, (s64)power_cap_mw);
    spin_unlock_irqrestore(&nv_rs_rmapi_gpu_dev_lock, flags);
}

void nv_rs_rmapi_set_tensor_fp32_rate(u32 gpu_id, u8 rate)
{
    struct nv_rs_rmapi_gpu_node *node;
    unsigned long flags;

    if (rate > 2)
        rate = 0;
    spin_lock_irqsave(&nv_rs_rmapi_gpu_dev_lock, flags);
    node = nv_rs_rmapi_live_gpu_node_locked(gpu_id);
    if (node)
        atomic_set(&node->tensor_fp32_rate, (int)rate);
    spin_unlock_irqrestore(&nv_rs_rmapi_gpu_dev_lock, flags);
}

void nv_rs_rmapi_set_gcx_support(u32 gpu_id, bool gc6, bool gcoff)
{
    struct nv_rs_rmapi_gpu_node *node;
    unsigned long flags;

    spin_lock_irqsave(&nv_rs_rmapi_gpu_dev_lock, flags);
    node = nv_rs_rmapi_live_gpu_node_locked(gpu_id);
    if (node)
        atomic_set(&node->gcx_support,
                   (gc6 ? NV_RS_RMAPI_GCX_GC6 : 0) | (gcoff ? NV_RS_RMAPI_GCX_GCOFF : 0));
    spin_unlock_irqrestore(&nv_rs_rmapi_gpu_dev_lock, flags);
}

int nv_rs_rmapi_node_gpu_add(struct pci_dev *pdev, u32 boot0)
{
    struct nv_rs_rmapi_gpu_desc desc = {
        .dev = &pdev->dev,
        .domain = pci_domain_nr(pdev->bus),
        .bus = pdev->bus->number,
        .slot = PCI_SLOT(pdev->devfn),
        .function = PCI_FUNC(pdev->devfn),
        .vendor = pdev->vendor,
        .device = pdev->device,
        .subsystem_vendor = pdev->subsystem_vendor,
        .subsystem = pdev->subsystem_device,
        .revision = pdev->revision,
        .pci_class = pdev->class,
        .irq = pdev->irq,
        .bar0 = pci_resource_start(pdev, 0),
        .bar0_size = pci_resource_len(pdev, 0),
        .bar1 = pci_resource_start(pdev, nv_rs_pci_bar_index(pdev, 1)),
        .bar1_size = pci_resource_len(pdev, nv_rs_pci_bar_index(pdev, 1)),
        .bar2 = pci_resource_start(pdev, nv_rs_pci_bar_index(pdev, 2)),
        .bar2_size = pci_resource_len(pdev, nv_rs_pci_bar_index(pdev, 2)),
        .boot0 = boot0,
        .primary = nv_rs_rmapi_primary_device(pdev),
    };
    return nv_rs_rmapi_node_gpu_add_desc(&desc);
}

int nv_rs_rmapi_node_gpu_reader_by_bdf(u32 domain, u8 bus, u8 slot,
                                       int (*read32)(void *cookie, u64 offset, u32 *value),
                                       void (*release)(void *cookie), void *cookie)
{
    int minor;
    if (!nv_rs_rmapi_state)
        return -ENODEV;
    nv_rs_rmapi_lock_acquire();
    minor = nv_rs_rmapi_gpu_minor(nv_rs_rmapi_state, domain, bus, slot);
    if (minor >= 0 && minor < NV_RS_RMAPI_MAX_GPUS && nv_rs_rmapi_gpu_nodes[minor].live) {
        nv_rs_rmapi_gpu_nodes[minor].read32 = read32;
        nv_rs_rmapi_gpu_nodes[minor].release = release;
        nv_rs_rmapi_gpu_nodes[minor].cookie = cookie;
        minor = 0;
    } else {
        minor = -ENOENT;
    }
    mutex_unlock(&nv_rs_rmapi_lock);
    return minor;
}

int nv_rs_rmapi_node_gpu_reader(struct pci_dev *pdev,
                                int (*read32)(void *cookie, u64 offset, u32 *value),
                                void (*release)(void *cookie), void *cookie)
{
    return nv_rs_rmapi_node_gpu_reader_by_bdf(pci_domain_nr(pdev->bus),
                                              pdev->bus->number,
                                              PCI_SLOT(pdev->devfn),
                                              read32, release, cookie);
}

int nv_rs_rmapi_node_gpu_runtime(struct pci_dev *pdev, struct nv_rs_gpu_owner *owner)
{
    int minor;
    if (!nv_rs_rmapi_state)
        return -ENODEV;
    nv_rs_rmapi_lock_acquire();
    minor = nv_rs_rmapi_gpu_minor(nv_rs_rmapi_state, pci_domain_nr(pdev->bus),
                                  pdev->bus->number, PCI_SLOT(pdev->devfn));
    if (minor >= 0 && minor < NV_RS_RMAPI_MAX_GPUS && nv_rs_rmapi_gpu_nodes[minor].live) {
        unsigned long flags;
        spin_lock_irqsave(&nv_rs_rmapi_gpu_dev_lock, flags);
        nv_rs_rmapi_gpu_nodes[minor].owner = owner;
        spin_unlock_irqrestore(&nv_rs_rmapi_gpu_dev_lock, flags);
        minor = 0;
    } else {
        minor = -ENOENT;
    }
    mutex_unlock(&nv_rs_rmapi_lock);
    return minor;
}

static bool nv_rs_rmapi_node_start_idle(int minor)
{
    return atomic_read(&nv_rs_rmapi_gpu_nodes[minor].runtime_start_users) == 0;
}

/* The GPU is leaving. Files of its device node may still be open: they keep
 * working as files (their clients are freed at release), but the GPU is gone from the
 * table, its devices are freed here and new opens fail. */
#ifndef NV_RS_PCI_TEST_EDU
static void nv_rs_pgraph_rc_drain_gpu(u32 gpu_id, bool flush);
#endif

/* pdev is NULL for a platform GPU, which exports no dma-buf (it has no GSP-RM). */
static void nv_rs_rmapi_node_gpu_remove_dev(u32 domain, u8 bus, u8 slot, struct pci_dev *pdev)
{
    u32 remove_gpu_id = (((u32)domain & 0xffffU) << 16) |
                        ((u32)bus << 8) | (u32)slot;
    void (*release)(void *cookie) = NULL;
    void *cookie = NULL;
    struct nv_rs_gpu_owner *owner = NULL;
    struct device *dev = NULL;
    struct nv_rs_dmabuf_removal dmabuf_removal;
    u32 generation = 0;
#ifdef CONFIG_PROC_FS
    struct proc_dir_entry *caps_dir = NULL;
#endif
    int minor;
    int stop_err = 0;
    if (!nv_rs_rmapi_state)
        return;
    /* Revoke the dma-bufs over this GPU before the device and BAR1 go, and refuse new ones until
     * it is gone. The importers are waited for without nv_rs_rmapi_lock; the pins, and those of
     * dma-bufs released meanwhile, are dropped under it. */
    if (pdev) {
        nv_rs_dmabuf_revoke_pdev(pdev, &dmabuf_removal);
        nv_rs_dmabuf_flush_unpins();
    }
    /* Notify modeset/DRM consumers BEFORE tearing down GSP/DMA/RM state so
     * drm_atomic_helper_shutdown() and display channels can complete cleanly. */
    nv_rs_modeset_unregister_gpu(remove_gpu_id);
    nv_rs_rmapi_lock_acquire();
    if (pdev)
        nv_rs_dmabuf_drop_pdev_pins(pdev);
    minor = nv_rs_rmapi_gpu_minor(nv_rs_rmapi_state, domain, bus, slot);
    nv_rs_rmapi_gpu_remove(nv_rs_rmapi_state, domain, bus, slot);
    if (minor >= 0 && minor < NV_RS_RMAPI_MAX_GPUS && nv_rs_rmapi_gpu_nodes[minor].live) {
        unsigned long flags;
        spin_lock_irqsave(&nv_rs_rmapi_gpu_dev_lock, flags);
        nv_rs_rmapi_gpu_nodes[minor].live = false;
        dev = nv_rs_rmapi_gpu_nodes[minor].dev ? get_device(nv_rs_rmapi_gpu_nodes[minor].dev) : NULL;
        nv_rs_rmapi_gpu_nodes[minor].dev = NULL;
        nv_rs_rmapi_gpu_nodes[minor].pdev = NULL;
        owner = nv_rs_rmapi_gpu_nodes[minor].owner;
        nv_rs_rmapi_gpu_nodes[minor].owner = NULL;
        spin_unlock_irqrestore(&nv_rs_rmapi_gpu_dev_lock, flags);
        generation = nv_rs_rmapi_gpu_nodes[minor].generation;
        nv_rs_rmapi_gpu_nodes[minor].generation = nv_rs_gpu_slot_deactivate((u32)minor);
        release = nv_rs_rmapi_gpu_nodes[minor].release;
        cookie = nv_rs_rmapi_gpu_nodes[minor].cookie;
        nv_rs_rmapi_gpu_nodes[minor].read32 = NULL;
        nv_rs_rmapi_gpu_nodes[minor].release = NULL;
        nv_rs_rmapi_gpu_nodes[minor].cookie = NULL;
#ifdef CONFIG_PROC_FS
        /* Taken with the lock: a replacement GPU may already own this minor by the time the
         * proc entry goes away, so never read the slot back after dropping the lock. */
        caps_dir = nv_rs_rmapi_gpu_nodes[minor].caps_dir;
        nv_rs_rmapi_gpu_nodes[minor].caps_dir = NULL;
#endif
    } else {
        /* Unreachable under normal platform_driver remove (runs once), yet still reclaim any
         * probe ref/cookie if called on an already-deactivated slot so release() never leaks. */
        if (minor >= 0 && minor < NV_RS_RMAPI_MAX_GPUS) {
            release = nv_rs_rmapi_gpu_nodes[minor].release;
            cookie = nv_rs_rmapi_gpu_nodes[minor].cookie;
            nv_rs_rmapi_gpu_nodes[minor].read32 = NULL;
            nv_rs_rmapi_gpu_nodes[minor].release = NULL;
            nv_rs_rmapi_gpu_nodes[minor].cookie = NULL;
        }
        minor = -1;
    }
    mutex_unlock(&nv_rs_rmapi_lock);
    if (minor >= 0) {
        nv_rs_rmapi_revoke_gpu_userd(minor, generation);
        nv_rs_rmapi_revoke_gpu_plat_io(minor, generation);
        nv_rs_rmapi_revoke_gpu_dyn_bar1(minor, generation, remove_gpu_id);
        wait_event(nv_rs_rmapi_owner_wq, nv_rs_rmapi_node_start_idle(minor));
    }
#ifndef NV_RS_PCI_TEST_EDU
    nv_rs_pgraph_rc_drain_gpu(remove_gpu_id, false);
#endif
    if (owner) {
        stop_err = nv_rs_gpu_owner_runtime_stop(owner);
        if (stop_err && dev)
            dev_warn(dev, "runtime worker teardown reported error during remove (%d)\n",
                     stop_err);
    }
#ifndef NV_RS_PCI_TEST_EDU
    nv_rs_pgraph_rc_drain_gpu(remove_gpu_id, true);
#endif
    if (stop_err == 0) {
        nv_rs_rmapi_lock_acquire();
        nv_rs_rmapi_hbm_slot_reclaim(nv_rs_rmapi_state, remove_gpu_id);
        mutex_unlock(&nv_rs_rmapi_lock);
    }
    if (dev) {
#ifndef NV_RS_PCI_TEST_EDU
        if (!pdev)
#endif
        {
            nv_rs_rmapi_allocs_unmap_dev(dev);
            nv_rs_uvm_unmap_gpu_dev(dev);
        }
        put_device(dev);
    }
    if (minor >= 0) {
#ifdef CONFIG_PROC_FS
        if (nv_rs_rmapi_gpu_nodes[minor].proc_dir) {
            proc_remove(nv_rs_rmapi_gpu_nodes[minor].proc_dir);
            nv_rs_rmapi_gpu_nodes[minor].proc_dir = NULL;
        }
        if (caps_dir)
            proc_remove(caps_dir);
#endif
        if (nv_rs_compat_gpu_registered && nv_rs_compat_class)
            device_destroy(nv_rs_compat_class, MKDEV(NV_RS_COMPAT_MAJOR, (unsigned int)minor));
        misc_deregister(&nv_rs_rmapi_gpu_nodes[minor].misc);
    }
    if (release)
        release(cookie);
    if (pdev)
        nv_rs_dmabuf_removal_done(&dmabuf_removal);
}

void nv_rs_rmapi_node_gpu_remove_by_bdf(u32 domain, u8 bus, u8 slot)
{
    nv_rs_rmapi_node_gpu_remove_dev(domain, bus, slot, NULL);
}

void nv_rs_rmapi_unmap_pci_dma(struct nv_rs_pci *pci)
{
    struct device *dev = nv_rs_pci_device(pci);

    nv_rs_rmapi_allocs_unmap_dev(dev);
    nv_rs_uvm_unmap_gpu_dev(dev);
}

#ifndef NV_RS_PCI_TEST_EDU
void nv_rs_rmapi_retire_pci_dma(struct nv_rs_pci *pci)
{
    struct device *dev = nv_rs_pci_device(pci);

    nv_rs_rmapi_allocs_unmap_dev(dev);
    nv_rs_uvm_retire_pci_dma(dev);
}
#endif

void nv_rs_rmapi_node_gpu_remove(struct pci_dev *pdev)
{
    nv_rs_rmapi_node_gpu_remove_dev(pci_domain_nr(pdev->bus), pdev->bus->number,
                                    PCI_SLOT(pdev->devfn), pdev);
}

int nv_rs_rmapi_kernel_open_gpu(u32 gpu_id);
int nv_rs_rmapi_kernel_open_gpu(u32 gpu_id)
{
    u32 domain = (gpu_id >> 16) & 0xffffU;
    u8 bus = (u8)((gpu_id >> 8) & 0xffU);
    u8 slot = (u8)(gpu_id & 0xffU);
    struct nv_rs_gpu_owner *owner = NULL;
    struct nv_rs_rmapi_gpu_node *node;
    int minor, result;

    if (!nv_rs_rmapi_state)
        return -ENODEV;
    nv_rs_rmapi_lock_acquire();
    minor = nv_rs_rmapi_gpu_minor(nv_rs_rmapi_state, domain, bus, slot);
    if (minor >= 0 && minor < NV_RS_RMAPI_MAX_GPUS && nv_rs_rmapi_gpu_nodes[minor].live) {
        owner = nv_rs_rmapi_gpu_nodes[minor].owner;
        if (owner)
            atomic_inc(&nv_rs_rmapi_gpu_nodes[minor].runtime_start_users);
    } else {
        minor = -ENODEV;
    }
    mutex_unlock(&nv_rs_rmapi_lock);
    if (minor < 0)
        return minor;
    if (owner && nv_rs_runtime_engines()) {
        result = nv_rs_gpu_owner_runtime_start(owner);
        if (atomic_dec_and_test(&nv_rs_rmapi_gpu_nodes[minor].runtime_start_users))
            wake_up_all(&nv_rs_rmapi_owner_wq);
        if (result)
            return result;
    } else if (owner) {
        if (atomic_dec_and_test(&nv_rs_rmapi_gpu_nodes[minor].runtime_start_users))
            wake_up_all(&nv_rs_rmapi_owner_wq);
    }
    nv_rs_rmapi_lock_acquire();
    node = &nv_rs_rmapi_gpu_nodes[minor];
    result = node->live ? nv_rs_rmapi_gpu_open(nv_rs_rmapi_state, (u32)minor) : -ENODEV;
    if (!result)
        nv_rs_rmapi_read_attach_registers(node, (u32)minor);
    mutex_unlock(&nv_rs_rmapi_lock);
    return result;
}

void nv_rs_rmapi_kernel_close_gpu(u32 gpu_id);
void nv_rs_rmapi_kernel_close_gpu(u32 gpu_id)
{
    u32 domain = (gpu_id >> 16) & 0xffffU;
    u8 bus = (u8)((gpu_id >> 8) & 0xffU);
    u8 slot = (u8)(gpu_id & 0xffU);
    int minor;

    if (!nv_rs_rmapi_state)
        return;
    nv_rs_rmapi_lock_acquire();
    minor = nv_rs_rmapi_gpu_minor(nv_rs_rmapi_state, domain, bus, slot);
    if (minor >= 0 && minor < NV_RS_RMAPI_MAX_GPUS)
        nv_rs_rmapi_gpu_release(nv_rs_rmapi_state, (u32)minor);
    mutex_unlock(&nv_rs_rmapi_lock);
}

#ifndef NV_RS_PCI_TEST_EDU
static bool nv_rs_pgraph_rc_inflight_is_stale(void);
#else
static inline bool nv_rs_pgraph_rc_inflight_is_stale(void)
{
    return false;
}
#endif

static u32 nv_rs_rmapi_handle_rc_fault_ex(u32 gpu_id, bool deferred, u64 runtime_gen, u64 inst_ptr,
                                          u64 fault_info, u32 xid_code, u32 warp_esr,
                                          bool *retry_out)
{
    u32 chid = 0;
    u32 tsg_id = 0;
    u32 diag[3] = {0, 0, 0};
    u32 notified = 0;
    bool stale = false;
    bool retry = false;
    char bdf[32];

    if (retry_out)
        *retry_out = false;
    if (!nv_rs_rmapi_state || !inst_ptr)
        return 0;
    snprintf(bdf, sizeof(bdf), "%04x:%02x:%02x.0",
             (gpu_id >> 16) & 0xffffu, (gpu_id >> 8) & 0xffu, gpu_id & 0xffu);
    nv_rs_rmapi_lock_acquire();
    if (deferred) {
        if (nv_rs_pgraph_rc_inflight_is_stale()) {
            stale = true;
        } else {
            notified = nv_rs_rmapi_rc_recover_pgraph_fault(gpu_id, runtime_gen, inst_ptr, xid_code,
                                                           &chid, &tsg_id, diag, &stale, &retry);
        }
    } else {
        notified = nv_rs_rmapi_rc_recover_fault(gpu_id, inst_ptr, xid_code, &chid, &tsg_id, diag);
    }
    mutex_unlock(&nv_rs_rmapi_lock);
    if (stale)
        return 0;
    if (retry) {
        if (retry_out)
            *retry_out = true;
        return 0;
    }
    if (deferred) {
        /* Deferred PGRAPH recovery runs on system_unbound_wq; omit current->pid/comm so the
         * worker thread is never misattributed as the faulting userspace client. */
        pr_err("NVRM: Xid (PCI:%s): %u, Channel %08x, TSG %u, ExDetail 0x%llx warp_esr=0x%x (inst=0x%llx notified=%u gr_st=0x%x ctx=0x%x eng=0x%x)\n",
               bdf, xid_code, chid, tsg_id, (unsigned long long)fault_info, warp_esr,
               (unsigned long long)inst_ptr, notified, diag[0], diag[1], diag[2]);
    } else if (xid_code == 13u) {
        pr_err("NVRM: Xid (PCI:%s): %u, pid=%d, name=%s, Channel %08x, TSG %u, ExDetail 0x%llx warp_esr=0x%x (inst=0x%llx notified=%u gr_st=0x%x ctx=0x%x eng=0x%x)\n",
               bdf, xid_code, task_pid_nr(current), current->comm,
               chid, tsg_id, (unsigned long long)fault_info, warp_esr,
               (unsigned long long)inst_ptr, notified, diag[0], diag[1], diag[2]);
    } else {
        pr_err("NVRM: Xid (PCI:%s): %u, pid=%d, name=%s, Channel %08x, TSG %u, FaultVA 0x%llx (inst=0x%llx notified=%u gr_st=0x%x ctx=0x%x eng=0x%x)\n",
               bdf, xid_code, task_pid_nr(current), current->comm,
               chid, tsg_id, (unsigned long long)fault_info,
               (unsigned long long)inst_ptr, notified, diag[0], diag[1], diag[2]);
    }
    return notified;
}

u32 nv_rs_rmapi_handle_rc_fault(u32 gpu_id, u64 inst_ptr, u64 fault_va, u32 xid_code)
{
    return nv_rs_rmapi_handle_rc_fault_ex(gpu_id, false, 0, inst_ptr, fault_va, xid_code, 0, NULL);
}

void nv_rs_gv100_irq_diag_log(u32 gpu_id, u32 kind, u32 a, u32 b, u32 c, u32 d)
{
    u32 dom = (gpu_id >> 16) & 0xffffu;
    u32 bus = (gpu_id >> 8) & 0xffu;
    u32 dev = gpu_id & 0xffu;

    switch (kind) {
    case 1u:
        pr_err_ratelimited(
            "nvidia_rs: GV100 IRQ storm quarantine (PCI:%04x:%02x:%02x.0): stuck_mask=0x%x active_mask=0x%x err=0x%x pmc0=0x%x\n",
            dom, bus, dev, a, b, c, d);
        break;
    case 2u:
        pr_err_ratelimited(
            "NVRM: Xid (PCI:%04x:%02x:%02x.0): 32, PBDMA error pbdma_mask=0x%x intr0=0x%x intr1=0x%x pfifo=0x%x\n",
            dom, bus, dev, a, b, c, d);
        break;
    case 3u:
        pr_err_ratelimited(
            "nvidia_rs: GV100 PFIFO error (PCI:%04x:%02x:%02x.0): fifo=0x%x sched=0x%x bind=0x%x chsw_lb=0x%x\n",
            dom, bus, dev, a, b, c, d);
        break;
    case 4u:
        pr_warn_ratelimited(
            "nvidia_rs: GV100 PGRAPH event (PCI:%04x:%02x:%02x.0): gr_intr=0x%x ex=0x%x detail=0x%x sm_global_esr=0x%x\n",
            dom, bus, dev, a, b, c, d);
        break;
    case 5u:
        pr_err_ratelimited(
            "nvidia_rs: GV100 replayable fault service error (PCI:%04x:%02x:%02x.0): status=0x%x get=0x%x put=0x%x max_entries=%u\n",
            dom, bus, dev, a, b, c, d);
        break;
    default:
        break;
    }
}

#ifndef NV_RS_PCI_TEST_EDU
#define NV_RS_PGRAPH_RC_GPU_RING_CAP 64u
#define NV_RS_PGRAPH_RC_MAX_QUIESCE_RETRIES 3u

struct nv_rs_pgraph_rc_req {
    u32 gpu_id;
    u64 runtime_gen;
    u64 inst_ptr;
    u32 xid_code;
    u32 ex_mask;
    u32 detail;
    u32 warp_esr;
    u8 retries;
};

struct nv_rs_pgraph_rc_gpu_queue {
    u32 gpu_id;
    u64 epoch;
    struct nv_rs_pgraph_rc_req ring[NV_RS_PGRAPH_RC_GPU_RING_CAP];
    u32 head;
    u32 count;
    u32 reserved;
    bool poll_retry_needed;
    struct nv_rs_pgraph_rc_req diag_req;
    bool diag_valid;
    u32 dropped_count;
    struct nv_rs_pgraph_rc_req dropped_sample;
};

static DEFINE_SPINLOCK(nv_rs_pgraph_rc_lock);
static DECLARE_WAIT_QUEUE_HEAD(nv_rs_pgraph_rc_wq);
static struct nv_rs_pgraph_rc_gpu_queue nv_rs_pgraph_rc_gpus[NV_RS_RMAPI_MAX_GPUS];
static u64 nv_rs_pgraph_rc_next_epoch;
static u32 nv_rs_pgraph_rc_gpu_cursor;
static bool nv_rs_pgraph_rc_inflight;
static u32 nv_rs_pgraph_rc_inflight_gpu_id;
static u64 nv_rs_pgraph_rc_inflight_inst_ptr;
static bool nv_rs_pgraph_rc_inflight_stale;
static bool nv_rs_pgraph_rc_stopping;

static bool nv_rs_pgraph_rc_inflight_is_stale(void)
{
    unsigned long flags;
    bool stale;

    spin_lock_irqsave(&nv_rs_pgraph_rc_lock, flags);
    stale = nv_rs_pgraph_rc_inflight_stale;
    spin_unlock_irqrestore(&nv_rs_pgraph_rc_lock, flags);
    return stale;
}

static void nv_rs_pgraph_rc_work_fn(struct work_struct *work);
static DECLARE_WORK(nv_rs_pgraph_rc_work, nv_rs_pgraph_rc_work_fn);

static void nv_rs_pgraph_rc_merge_slot(struct nv_rs_pgraph_rc_req *slot,
                                       u32 ex_mask, u32 detail, u32 warp_esr)
{
    slot->ex_mask |= ex_mask;
    if (!slot->detail)
        slot->detail = detail;
    if (!slot->warp_esr)
        slot->warp_esr = warp_esr;
}

static void nv_rs_pgraph_rc_fill_req(struct nv_rs_pgraph_rc_req *dst,
                                     u32 gpu_id, u64 runtime_gen, u64 inst_ptr,
                                     u32 xid_code, u32 ex_mask, u32 detail, u32 warp_esr,
                                     u8 retries)
{
    dst->gpu_id = gpu_id;
    dst->runtime_gen = runtime_gen;
    dst->inst_ptr = inst_ptr;
    dst->xid_code = xid_code;
    dst->ex_mask = ex_mask;
    dst->detail = detail;
    dst->warp_esr = warp_esr;
    dst->retries = retries;
}

static void nv_rs_pgraph_rc_clear_gpu_locked(struct nv_rs_pgraph_rc_gpu_queue *q)
{
    q->gpu_id = 0;
    q->epoch = ++nv_rs_pgraph_rc_next_epoch;
    q->head = 0;
    q->count = 0;
    q->reserved = 0;
    q->poll_retry_needed = false;
    q->diag_valid = false;
    q->dropped_count = 0;
}

static void nv_rs_pgraph_rc_reset_all_locked(void)
{
    u32 i;

    for (i = 0; i < NV_RS_RMAPI_MAX_GPUS; i++)
        nv_rs_pgraph_rc_clear_gpu_locked(&nv_rs_pgraph_rc_gpus[i]);
    nv_rs_pgraph_rc_gpu_cursor = 0;
    nv_rs_pgraph_rc_inflight = false;
    nv_rs_pgraph_rc_inflight_gpu_id = 0;
    nv_rs_pgraph_rc_inflight_inst_ptr = 0;
    nv_rs_pgraph_rc_inflight_stale = false;
}

static struct nv_rs_pgraph_rc_gpu_queue *nv_rs_pgraph_rc_find_or_alloc_gpu_locked(u32 gpu_id)
{
    struct nv_rs_pgraph_rc_gpu_queue *free_q = NULL;
    u32 i;

    for (i = 0; i < NV_RS_RMAPI_MAX_GPUS; i++) {
        struct nv_rs_pgraph_rc_gpu_queue *q = &nv_rs_pgraph_rc_gpus[i];
        if (q->gpu_id == gpu_id)
            return q;
        if (!free_q && q->gpu_id == 0)
            free_q = q;
    }
    if (free_q) {
        free_q->gpu_id = gpu_id;
        free_q->epoch = ++nv_rs_pgraph_rc_next_epoch;
    }
    return free_q;
}

static bool nv_rs_pgraph_rc_gpu_idle_locked(const struct nv_rs_pgraph_rc_gpu_queue *q)
{
    return q->count == 0 && q->reserved == 0 && !q->diag_valid &&
           q->dropped_count == 0 && !q->poll_retry_needed;
}

u64 nv_rs_rmapi_pgraph_rc_reserve_slot(u32 gpu_id, bool mark_poll_retry)
{
    unsigned long flags;
    struct nv_rs_pgraph_rc_gpu_queue *q;
    u64 epoch = 0;

    if (!gpu_id)
        return 0;
    spin_lock_irqsave(&nv_rs_pgraph_rc_lock, flags);
    if (!nv_rs_pgraph_rc_stopping) {
        q = nv_rs_pgraph_rc_find_or_alloc_gpu_locked(gpu_id);
        if (q) {
            if ((q->count + q->reserved) < NV_RS_PGRAPH_RC_GPU_RING_CAP) {
                q->reserved++;
                epoch = q->epoch;
            } else if (mark_poll_retry) {
                q->poll_retry_needed = true;
                queue_work(NV_RS_SYSTEM_DFL_WQ, &nv_rs_pgraph_rc_work);
            }
        }
    }
    spin_unlock_irqrestore(&nv_rs_pgraph_rc_lock, flags);
    return epoch;
}

void nv_rs_rmapi_pgraph_rc_release_slots(u32 gpu_id, u64 reservation_epoch, u32 slots)
{
    unsigned long flags;
    u32 i;

    if (!gpu_id || !reservation_epoch || !slots)
        return;
    spin_lock_irqsave(&nv_rs_pgraph_rc_lock, flags);
    for (i = 0; i < NV_RS_RMAPI_MAX_GPUS; i++) {
        struct nv_rs_pgraph_rc_gpu_queue *q = &nv_rs_pgraph_rc_gpus[i];
        if (q->gpu_id == gpu_id && q->epoch == reservation_epoch) {
            q->reserved = q->reserved > slots ? (q->reserved - slots) : 0u;
            if (!nv_rs_pgraph_rc_stopping && q->poll_retry_needed &&
                (q->count + q->reserved) < NV_RS_PGRAPH_RC_GPU_RING_CAP) {
                queue_work(NV_RS_SYSTEM_DFL_WQ, &nv_rs_pgraph_rc_work);
            }
            if (nv_rs_pgraph_rc_gpu_idle_locked(q))
                q->gpu_id = 0;
            break;
        }
    }
    spin_unlock_irqrestore(&nv_rs_pgraph_rc_lock, flags);
}

void nv_rs_rmapi_pgraph_rc_request_poll(u32 gpu_id)
{
    unsigned long flags;
    struct nv_rs_pgraph_rc_gpu_queue *q;

    if (!gpu_id)
        return;
    spin_lock_irqsave(&nv_rs_pgraph_rc_lock, flags);
    if (!nv_rs_pgraph_rc_stopping) {
        q = nv_rs_pgraph_rc_find_or_alloc_gpu_locked(gpu_id);
        if (q) {
            q->poll_retry_needed = true;
            queue_work(NV_RS_SYSTEM_DFL_WQ, &nv_rs_pgraph_rc_work);
        }
    }
    spin_unlock_irqrestore(&nv_rs_pgraph_rc_lock, flags);
}

static bool nv_rs_pgraph_rc_gpu_inflight(u32 gpu_id)
{
    unsigned long flags;
    bool busy;

    spin_lock_irqsave(&nv_rs_pgraph_rc_lock, flags);
    busy = nv_rs_pgraph_rc_inflight && nv_rs_pgraph_rc_inflight_gpu_id == gpu_id;
    spin_unlock_irqrestore(&nv_rs_pgraph_rc_lock, flags);
    return busy;
}

static bool nv_rs_pgraph_rc_requeue_retry(const struct nv_rs_pgraph_rc_req *req, u64 req_epoch)
{
    unsigned long flags;
    struct nv_rs_pgraph_rc_gpu_queue *q = NULL;
    u32 i;
    bool queued = false;

    spin_lock_irqsave(&nv_rs_pgraph_rc_lock, flags);
    if (nv_rs_pgraph_rc_stopping) {
        spin_unlock_irqrestore(&nv_rs_pgraph_rc_lock, flags);
        return true;
    }
    for (i = 0; i < NV_RS_RMAPI_MAX_GPUS; i++) {
        if (nv_rs_pgraph_rc_gpus[i].gpu_id == req->gpu_id &&
            nv_rs_pgraph_rc_gpus[i].epoch == req_epoch) {
            q = &nv_rs_pgraph_rc_gpus[i];
            break;
        }
    }
    if (!q) {
        /* Queue was purged/deactivated while this retry slept; discard cleanly without
         * touching a reactivated GPU runtime's reservation count. */
        spin_unlock_irqrestore(&nv_rs_pgraph_rc_lock, flags);
        return true;
    }
    /* Consume the worker's retained slot reservation before re-inserting so
     * distinct producers cannot steal retry capacity across msleep(). */
    if (q->reserved > 0)
        q->reserved--;
    if (nv_rs_pgraph_rc_inflight_stale) {
        /* Channel instance was freed while this retry slept: drop the reservation
         * without re-inserting so a recycled instance cannot inherit this fault. */
        if (nv_rs_pgraph_rc_gpu_idle_locked(q))
            q->gpu_id = 0;
        spin_unlock_irqrestore(&nv_rs_pgraph_rc_lock, flags);
        return true;
    }
    for (i = 0; i < q->count; i++) {
        u32 idx = (q->head + i) % NV_RS_PGRAPH_RC_GPU_RING_CAP;
        struct nv_rs_pgraph_rc_req *slot = &q->ring[idx];
        if (slot->runtime_gen == req->runtime_gen && slot->inst_ptr == req->inst_ptr &&
            slot->xid_code == req->xid_code) {
            nv_rs_pgraph_rc_merge_slot(slot, req->ex_mask, req->detail, req->warp_esr);
            if (req->retries > slot->retries)
                slot->retries = req->retries;
            queued = true;
            break;
        }
    }
    if (!queued && (q->count + q->reserved) < NV_RS_PGRAPH_RC_GPU_RING_CAP) {
        u32 tail = (q->head + q->count) % NV_RS_PGRAPH_RC_GPU_RING_CAP;
        q->ring[tail] = *req;
        q->count++;
        queued = true;
    }
    if (queued)
        queue_work(NV_RS_SYSTEM_DFL_WQ, &nv_rs_pgraph_rc_work);
    else if (nv_rs_pgraph_rc_gpu_idle_locked(q))
        q->gpu_id = 0;
    spin_unlock_irqrestore(&nv_rs_pgraph_rc_lock, flags);
    return queued;
}

static void nv_rs_pgraph_rc_work_fn(struct work_struct *work)
{
    (void)work;
    for (;;) {
        struct nv_rs_pgraph_rc_req req;
        struct nv_rs_pgraph_rc_req diag_req;
        struct nv_rs_pgraph_rc_req drop_sample;
        unsigned long flags;
        bool have_req = false;
        bool have_diag = false;
        bool retry_needed = false;
        u64 req_epoch = 0;
        u32 poll_gpu_id = 0;
        u32 dropped = 0;
        u32 i;

        spin_lock_irqsave(&nv_rs_pgraph_rc_lock, flags);
        if (!nv_rs_pgraph_rc_stopping) {
            /* Round-robin across per-GPU preallocated FIFO rings so no GPU can
             * starve another GPU or exhaust another GPU's admission capacity. */
            for (i = 0; i < NV_RS_RMAPI_MAX_GPUS; i++) {
                u32 idx = (nv_rs_pgraph_rc_gpu_cursor + i) % NV_RS_RMAPI_MAX_GPUS;
                struct nv_rs_pgraph_rc_gpu_queue *q = &nv_rs_pgraph_rc_gpus[idx];
                bool can_poll;
                if (q->gpu_id == 0)
                    continue;
                can_poll = q->poll_retry_needed &&
                           (q->count + q->reserved) < NV_RS_PGRAPH_RC_GPU_RING_CAP;
                if (q->count > 0 || q->diag_valid || q->dropped_count > 0 || can_poll) {
                    if (q->count > 0) {
                        req = q->ring[q->head];
                        q->head = (q->head + 1u) % NV_RS_PGRAPH_RC_GPU_RING_CAP;
                        q->count--;
                        /* Retain 1 epoch-scoped slot reservation while `req` is in-flight so
                         * a bounded IRQ-quiesce retry can never lose its ring slot and a
                         * stale worker from a deactivated runtime cannot touch a reactivated one. */
                        q->reserved++;
                        req_epoch = q->epoch;
                        have_req = true;
                    }
                    if (q->diag_valid) {
                        diag_req = q->diag_req;
                        q->diag_valid = false;
                        have_diag = true;
                    }
                    if (q->dropped_count > 0) {
                        dropped = q->dropped_count;
                        drop_sample = q->dropped_sample;
                        q->dropped_count = 0;
                    }
                    if (q->poll_retry_needed &&
                        (q->count + q->reserved) < NV_RS_PGRAPH_RC_GPU_RING_CAP) {
                        poll_gpu_id = q->gpu_id;
                        q->poll_retry_needed = false;
                    }
                    if (have_req) {
                        nv_rs_pgraph_rc_inflight = true;
                        nv_rs_pgraph_rc_inflight_gpu_id = req.gpu_id;
                        nv_rs_pgraph_rc_inflight_inst_ptr = req.inst_ptr;
                        nv_rs_pgraph_rc_inflight_stale = false;
                    } else if (poll_gpu_id != 0) {
                        nv_rs_pgraph_rc_inflight = true;
                        nv_rs_pgraph_rc_inflight_gpu_id = poll_gpu_id;
                        nv_rs_pgraph_rc_inflight_inst_ptr = 0;
                        nv_rs_pgraph_rc_inflight_stale = false;
                    }
                    if (nv_rs_pgraph_rc_gpu_idle_locked(q))
                        q->gpu_id = 0;
                    nv_rs_pgraph_rc_gpu_cursor = (idx + 1u) % NV_RS_RMAPI_MAX_GPUS;
                    break;
                }
            }
        }
        spin_unlock_irqrestore(&nv_rs_pgraph_rc_lock, flags);

        if (have_diag) {
            pr_err_ratelimited(
                "NVRM: Xid (PCI:%04x:%02x:%02x.0): %u, PGRAPH fatal exception without valid FECS_CURRENT_CTX (ex=0x%x detail=0x%x warp_esr=0x%x)\n",
                (diag_req.gpu_id >> 16) & 0xffffu, (diag_req.gpu_id >> 8) & 0xffu,
                diag_req.gpu_id & 0xffu, diag_req.xid_code, diag_req.ex_mask,
                diag_req.detail, diag_req.warp_esr);
        }
        if (dropped > 0) {
            pr_err_ratelimited(
                "NVRM: Xid (PCI:%04x:%02x:%02x.0): %u, PGRAPH RC per-GPU ring saturated (%u dropped; latest inst=0x%llx ex=0x%x detail=0x%x warp_esr=0x%x)\n",
                (drop_sample.gpu_id >> 16) & 0xffffu, (drop_sample.gpu_id >> 8) & 0xffu,
                drop_sample.gpu_id & 0xffu, drop_sample.xid_code, dropped,
                (unsigned long long)drop_sample.inst_ptr, drop_sample.ex_mask,
                drop_sample.detail, drop_sample.warp_esr);
        }
        if (!have_req && poll_gpu_id == 0) {
            if (!have_diag && dropped == 0)
                break;
            continue;
        }
        if (have_req) {
            bool worker_slot_released = false;
            nv_rs_rmapi_handle_rc_fault_ex(req.gpu_id, true, req.runtime_gen, req.inst_ptr,
                                           ((u64)req.ex_mask << 32) | (u64)req.detail,
                                           req.xid_code, req.warp_esr, &retry_needed);
            if (retry_needed) {
                if (req.retries < NV_RS_PGRAPH_RC_MAX_QUIESCE_RETRIES) {
                    req.retries++;
                    msleep(5);
                    worker_slot_released = true;
                    if (!nv_rs_pgraph_rc_requeue_retry(&req, req_epoch)) {
                        pr_err("NVRM: Xid (PCI:%04x:%02x:%02x.0): %u, PGRAPH RC retry reinsertion aborted during teardown/saturation (retries=%u inst=0x%llx ex=0x%x detail=0x%x warp_esr=0x%x)\n",
                               (req.gpu_id >> 16) & 0xffffu, (req.gpu_id >> 8) & 0xffu,
                               req.gpu_id & 0xffu, req.xid_code, (u32)req.retries,
                               (unsigned long long)req.inst_ptr, req.ex_mask, req.detail,
                               req.warp_esr);
                    }
                } else {
                    pr_err("NVRM: Xid (PCI:%04x:%02x:%02x.0): %u, PGRAPH RC IRQ quiesce failed after %u retries; channel recovery aborted (inst=0x%llx ex=0x%x detail=0x%x warp_esr=0x%x)\n",
                           (req.gpu_id >> 16) & 0xffffu, (req.gpu_id >> 8) & 0xffu,
                           req.gpu_id & 0xffu, req.xid_code, (u32)req.retries,
                           (unsigned long long)req.inst_ptr, req.ex_mask, req.detail, req.warp_esr);
                }
            }
            if (!worker_slot_released)
                nv_rs_rmapi_pgraph_rc_release_slots(req.gpu_id, req_epoch, 1u);
        }
        if (poll_gpu_id != 0 && nv_rs_rmapi_state) {
            nv_rs_rmapi_lock_acquire();
            nv_rs_rmapi_service_interrupts_for_gpu(poll_gpu_id);
            mutex_unlock(&nv_rs_rmapi_lock);
        }
        spin_lock_irqsave(&nv_rs_pgraph_rc_lock, flags);
        nv_rs_pgraph_rc_inflight = false;
        nv_rs_pgraph_rc_inflight_gpu_id = 0;
        nv_rs_pgraph_rc_inflight_inst_ptr = 0;
        nv_rs_pgraph_rc_inflight_stale = false;
        spin_unlock_irqrestore(&nv_rs_pgraph_rc_lock, flags);
        wake_up_all(&nv_rs_pgraph_rc_wq);
    }
}

static void nv_rs_pgraph_rc_drain_gpu(u32 gpu_id, bool wait_inflight)
{
    unsigned long flags;
    u32 i;

    spin_lock_irqsave(&nv_rs_pgraph_rc_lock, flags);
    for (i = 0; i < NV_RS_RMAPI_MAX_GPUS; i++) {
        if (nv_rs_pgraph_rc_gpus[i].gpu_id == gpu_id) {
            nv_rs_pgraph_rc_clear_gpu_locked(&nv_rs_pgraph_rc_gpus[i]);
            break;
        }
    }
    spin_unlock_irqrestore(&nv_rs_pgraph_rc_lock, flags);

    if (wait_inflight)
        wait_event(nv_rs_pgraph_rc_wq, !nv_rs_pgraph_rc_gpu_inflight(gpu_id));
}

void nv_rs_rmapi_purge_pgraph_rc_gpu(u32 gpu_id)
{
    nv_rs_pgraph_rc_drain_gpu(gpu_id, false);
}

void nv_rs_rmapi_cancel_pgraph_rc_faults_for_inst(u32 gpu_id, u64 inst_ptr)
{
    unsigned long flags;
    u32 i;

    if (!gpu_id || !inst_ptr)
        return;

    spin_lock_irqsave(&nv_rs_pgraph_rc_lock, flags);
    for (i = 0; i < NV_RS_RMAPI_MAX_GPUS; i++) {
        struct nv_rs_pgraph_rc_gpu_queue *q = &nv_rs_pgraph_rc_gpus[i];
        u32 j;
        if (q->gpu_id != gpu_id)
            continue;
        for (j = 0; j < q->count; j++) {
            u32 idx = (q->head + j) % NV_RS_PGRAPH_RC_GPU_RING_CAP;
            if (q->ring[idx].inst_ptr == inst_ptr)
                q->ring[idx].inst_ptr = 0;
        }
        break;
    }
    if (nv_rs_pgraph_rc_inflight &&
        nv_rs_pgraph_rc_inflight_gpu_id == gpu_id &&
        nv_rs_pgraph_rc_inflight_inst_ptr == inst_ptr) {
        nv_rs_pgraph_rc_inflight_stale = true;
    }
    spin_unlock_irqrestore(&nv_rs_pgraph_rc_lock, flags);
}

void nv_rs_rmapi_schedule_pgraph_rc_fault(u32 gpu_id, u64 runtime_gen, u64 inst_ptr,
                                          u32 xid_code, u32 ex_mask, u32 detail, u32 warp_esr,
                                          u64 reservation_epoch)
{
    unsigned long flags;
    struct nv_rs_pgraph_rc_gpu_queue *q;
    u32 i;
    bool queued = false;

    if (!gpu_id)
        return;

    spin_lock_irqsave(&nv_rs_pgraph_rc_lock, flags);
    if (!nv_rs_pgraph_rc_stopping) {
        q = nv_rs_pgraph_rc_find_or_alloc_gpu_locked(gpu_id);
        if (!q) {
            spin_unlock_irqrestore(&nv_rs_pgraph_rc_lock, flags);
            return;
        }
        if (reservation_epoch != 0) {
            if (q->epoch != reservation_epoch) {
                if (nv_rs_pgraph_rc_gpu_idle_locked(q))
                    q->gpu_id = 0;
                spin_unlock_irqrestore(&nv_rs_pgraph_rc_lock, flags);
                return;
            }
            if (q->reserved > 0)
                q->reserved--;
        }
        if (!xid_code) {
            if (q->poll_retry_needed &&
                (q->count + q->reserved) < NV_RS_PGRAPH_RC_GPU_RING_CAP)
                queue_work(NV_RS_SYSTEM_DFL_WQ, &nv_rs_pgraph_rc_work);
            if (nv_rs_pgraph_rc_gpu_idle_locked(q))
                q->gpu_id = 0;
            spin_unlock_irqrestore(&nv_rs_pgraph_rc_lock, flags);
            return;
        }
        /* Diagnostic-only records (no valid FECS_CURRENT_CTX) use the GPU's dedicated
         * slot so they never consume actionable recovery capacity or overwrite another GPU. */
        if (inst_ptr == 0) {
            if (q->diag_valid && q->diag_req.runtime_gen == runtime_gen &&
                q->diag_req.xid_code == xid_code) {
                nv_rs_pgraph_rc_merge_slot(&q->diag_req, ex_mask, detail, warp_esr);
            } else {
                nv_rs_pgraph_rc_fill_req(&q->diag_req, gpu_id, runtime_gen, 0, xid_code,
                                         ex_mask, detail, warp_esr, 0);
                q->diag_valid = true;
            }
            queue_work(NV_RS_SYSTEM_DFL_WQ, &nv_rs_pgraph_rc_work);
            spin_unlock_irqrestore(&nv_rs_pgraph_rc_lock, flags);
            return;
        }
        for (i = 0; i < q->count; i++) {
            u32 idx = (q->head + i) % NV_RS_PGRAPH_RC_GPU_RING_CAP;
            struct nv_rs_pgraph_rc_req *slot = &q->ring[idx];
            if (slot->runtime_gen == runtime_gen && slot->inst_ptr == inst_ptr &&
                slot->xid_code == xid_code) {
                nv_rs_pgraph_rc_merge_slot(slot, ex_mask, detail, warp_esr);
                queued = true;
                break;
            }
        }
        if (!queued && (q->count + q->reserved) < NV_RS_PGRAPH_RC_GPU_RING_CAP) {
            u32 tail = (q->head + q->count) % NV_RS_PGRAPH_RC_GPU_RING_CAP;
            nv_rs_pgraph_rc_fill_req(&q->ring[tail], gpu_id, runtime_gen,
                                     inst_ptr, xid_code, ex_mask, detail, warp_esr, 0);
            q->count++;
            queued = true;
        }
        if (!queued) {
            q->dropped_count++;
            nv_rs_pgraph_rc_fill_req(&q->dropped_sample, gpu_id, runtime_gen,
                                     inst_ptr, xid_code, ex_mask, detail, warp_esr, 0);
        }
        queue_work(NV_RS_SYSTEM_DFL_WQ, &nv_rs_pgraph_rc_work);
    }
    spin_unlock_irqrestore(&nv_rs_pgraph_rc_lock, flags);
}
#endif

static void nv_rs_rmapi_probe_cpu_info(void *state)
{
#if defined(CONFIG_X86) || defined(CONFIG_ARM64)
    struct nv_rs_rmapi_cpu_info info;
    u32 logical = num_online_cpus();
    u32 physical;

    memset(&info, 0, sizeof(info));
    if (logical == 0)
        logical = 1;
#ifdef CONFIG_SMP
    {
        u32 siblings = cpumask_weight(topology_sibling_cpumask(0));
        physical = siblings > 1 ? max(1U, logical / siblings) : logical;
    }
#else
    physical = logical;
#endif
    info.num_logical_cpus = logical;
    info.num_physical_cpus = physical;
    info.cores_on_die = physical;
    info.data_cache_line_bytes = (u32)cache_line_size();

#ifdef CONFIG_X86
    {
        const struct cpuinfo_x86 *c = &boot_cpu_data;
        u32 caps = 0;

        if (c->x86_vendor == X86_VENDOR_AMD)
            info.cpu_type = c->x86 >= 0x17 ? 0x38U : 0x36U; /* RYZEN / K10 */
        else if (c->x86_vendor == X86_VENDOR_INTEL)
            info.cpu_type = 0x10U; /* CORE2 */
        else
            info.cpu_type = 0U; /* UNKNOWN */

#if !defined(CONFIG_X86_64)
        /* [S] ogkm 580.178.04 cpu.c:661-662,781-790 / 620.73.04 cpu.c:807-816 (osGetCpuInfo):
         * on x86_64 (NVCPU_X86_64), NV0000_CTRL_SYSTEM_CPU_CAP_MMX (0x00000001U,
         * ctrl0000system.h:314) is cleared from pSys->cpuInfo.caps. */
        if (boot_cpu_has(X86_FEATURE_MMX))
            caps |= 0x00000001U;
#endif
        if (boot_cpu_has(X86_FEATURE_XMM))
            caps |= 0x00000002U;
        if (boot_cpu_has(X86_FEATURE_XMM2))
            caps |= 0x00000008U | 0x00000010U; /* SSE2 | SFENCE */
        if (boot_cpu_has(X86_FEATURE_PAT) || boot_cpu_has(X86_FEATURE_MTRR))
            caps |= 0x00000020U; /* WRITE_COMBINING */
        if (boot_cpu_has(X86_FEATURE_CMOV))
            caps |= 0x00000800U;
        if (boot_cpu_has(X86_FEATURE_CLFLUSH))
            caps |= 0x00001000U;
        if (boot_cpu_has(X86_FEATURE_XMM3))
            caps |= 0x00004000U;
        if (boot_cpu_has(X86_FEATURE_HT))
            caps |= 0x00010000U;
        if (boot_cpu_has(X86_FEATURE_XMM4_1))
            caps |= 0x00020000U;
        if (boot_cpu_has(X86_FEATURE_XMM4_2))
            caps |= 0x00040000U;
        if (boot_cpu_has(X86_FEATURE_AVX))
            caps |= 0x00080000U;
        if (boot_cpu_has(X86_FEATURE_ERMS))
            caps |= 0x00100000U;
        info.capabilities = caps;
        if (tsc_khz > 0)
            info.clock_mhz = tsc_khz / 1000U;
        else if (cpu_khz > 0)
            info.clock_mhz = cpu_khz / 1000U;
        if (c->x86_cache_size > 0)
            info.l2_data_cache_kb = (u32)c->x86_cache_size;
        if (c->x86_clflush_size > 0)
            info.data_cache_line_bytes = (u32)c->x86_clflush_size;
        /* [S] ogkm 580.178.04 cpu.c:1432-1443 / 620.73.04 cpu.c:1458-1469 (cpuidInfoAMD):
         * when CPUID 0x80000000 >= 0x80000006, leaf 0x80000005 ECX[7:0] sets dataCacheLineSize
         * and ECX[31:24] sets l1DataCacheSize (KB); l2_data_cache_kb keeps x86_cache_size. */
        if (c->x86_vendor == X86_VENDOR_AMD) {
            if (cpuid_eax(0x80000000U) >= 0x80000006U) {
                u32 eax, ebx, ecx, edx;

                cpuid(0x80000005U, &eax, &ebx, &ecx, &edx);
                if ((ecx & 0xffU) != 0)
                    info.data_cache_line_bytes = ecx & 0xffU;
                info.l1_data_cache_kb = ecx >> 24;
            }
        /* [S] ogkm 580.178.04 cpu.c:983-1039 / 620.73.04 cpu.c:1009-1065 (DecodePrescottCache):
         * when 4 <= CPUID(0).EAX < 0x80000000, subleaves 0..19 of CPUID(4) filter data (1) or
         * unified (3) caches; line_size = (EBX[11:0]+1) sets dataCacheLineSize and level == 1
         * (EAX[7:5]) sets l1DataCacheSize = line_size * (EBX[21:12]+1) * (EBX[31:22]+1) *
         * (ECX+1) / 1024; l2_data_cache_kb keeps x86_cache_size. */
        } else if (c->x86_vendor == X86_VENDOR_INTEL) {
            u32 max_leaf = cpuid_eax(0);

            if (max_leaf >= 4U && max_leaf < 0x80000000U) {
                int i;

                for (i = 0; i < 20; i++) {
                    u32 eax, ebx, ecx, edx;
                    u32 ctype, level, line_size, cache_kb;

                    cpuid_count(4, i, &eax, &ebx, &ecx, &edx);
                    ctype = eax & 0x1fU;
                    if (ctype == 0U)
                        break;
                    if (ctype != 1U && ctype != 3U)
                        continue;
                    level = (eax >> 5) & 0x7U;
                    line_size = (ebx & 0xfffU) + 1U;
                    cache_kb = line_size
                        * (((ebx >> 12) & 0x3ffU) + 1U)
                        * (((ebx >> 22) & 0x3ffU) + 1U)
                        * (ecx + 1U) / 1024U;
                    if (line_size > 0)
                        info.data_cache_line_bytes = line_size;
                    if (level == 1U)
                        info.l1_data_cache_kb = cache_kb;
                }
            }
        }
        strscpy((char *)info.name, c->x86_model_id, sizeof(info.name));
        info.family = (u32)c->x86;
        info.model = (u32)c->x86_model;
        info.stepping = (u8)c->x86_stepping;
    }
#elif defined(CONFIG_ARM64)
    info.cpu_type = 0xA00FF000U; /* ARMV8A_GENERIC */
    strscpy((char *)info.name, "aarch64", sizeof(info.name));
#endif
    nv_rs_rmapi_set_cpu_info(state, &info);
#else
    (void)state;
#endif
}

int nv_rs_rmapi_node_init(void)
{
    void *state;
    int result;
    if (nv_rs_rmapi_state_align() > ARCH_KMALLOC_MINALIGN ||
        nv_rs_rmapi_state_size() > 8 * 1024 * 1024)
        return -EINVAL;
    state = kvzalloc(nv_rs_rmapi_state_size(), GFP_KERNEL);
    if (!state)
        return -ENOMEM;
    nv_rs_ext_release_wq = alloc_workqueue("nv_rs_ext_rel", WQ_UNBOUND, 0);
    if (!nv_rs_ext_release_wq) {
        kvfree(state);
        return -ENOMEM;
    }
#ifdef NV_RS_PCI_TEST_EDU
#ifdef NV_RS_HAVE_VM_INSERT_PAGES
    pr_info("NV_RS_VM_PAGE_BATCH_CAPABILITY 1\n");
#else
    pr_info("NV_RS_VM_PAGE_BATCH_CAPABILITY 0\n");
#endif
#endif
    result = nv_rs_rmapi_init(state);
    if (result) {
        destroy_workqueue(nv_rs_ext_release_wq);
        nv_rs_ext_release_wq = NULL;
        kvfree(state);
        return result;
    }
    {
        unsigned long flags;
        spin_lock_irqsave(&nv_rs_gpu_nice_sched_lock, flags);
        atomic_set(&nv_rs_gpu_nice_stopping, 0);
        spin_unlock_irqrestore(&nv_rs_gpu_nice_sched_lock, flags);
    }
    (void)nv_rs_gpu_nice_set_policy(state,
                                    gpu_nice_auto ? 1 : 0,
                                    gpu_desktop_boost ? 1 : 0,
                                    1,
                                    false);
    {
        /* The chipset input of the host capabilities: the first host bridge the PCI core
         * lists (configuration ids only; nothing of a GPU is touched). */
        struct pci_dev *bridge = pci_get_class(PCI_CLASS_BRIDGE_HOST << 8, NULL);
        if (bridge) {
            nv_rs_rmapi_set_host_bridge(state, bridge->vendor, bridge->device);
            pci_dev_put(bridge);
        }
        nv_rs_rmapi_probe_cpu_info(state);
        nv_rs_rmapi_set_force_p2p(state, force_p2p);
        if (!nv_rs_rmapi_set_gsp_abi(gsp_abi))
            pr_warn("nvidia_rs: gsp_abi=%u is not 580 or 620, keeping the default GSP-RM ABI\n",
                    gsp_abi);
        /* the interface first: with driver_version=auto the reported version follows it (the profile's release);
         * the EDU guest build has no GA10x adapter and keeps the 580 interface */
#ifndef NV_RS_PCI_TEST_EDU
        {
            const char *want = nv_rs_ga10x_gsp_rm();
            u32 open_items = 0;
            int sel = nv_rs_profile_select((const u8 *)want, strlen(want), (u8 *)nv_rs_profile_version,
                                           sizeof(nv_rs_profile_version), &open_items);

            if (sel == 1 || sel == 2)
                pr_info("nvidia_rs: ga10x_gsp_rm=%s: driver profile %s\n", want, nv_rs_profile_version);
            if (sel == 2)
                pr_warn("nvidia_rs: driver profile %s: its firmware (nvidia/%s/gsp_ga10x.bin, ucodes_ga10x.bin) is not "
                        "installed; the first open of an AD10x GPU fails until it is\n",
                        nv_rs_profile_version, nv_rs_profile_version);
            if ((sel == 1 || sel == 2) && open_items)
                pr_warn("nvidia_rs: driver profile %s: %u item(s) of reports/driver-profiles/%s.md not ported yet\n",
                        nv_rs_profile_version, open_items, nv_rs_profile_version);
            else if (sel == -1)
                pr_warn("nvidia_rs: ga10x_gsp_rm=%s: no compiled-in driver profile for this release; GA10x keeps "
                        "GSP-RM firmware 580.178.04 (580.196.07 with driver_version=580.196.07), and the reported "
                        "driver version follows driver_version (auto: the booted GSP-RM release). To add a profile, follow \"Adding a "
                        "release\" in docs/DRIVER_PROFILES.md\n", want);
            else if (sel == -2)
                pr_warn("nvidia_rs: ga10x_gsp_rm=auto: no compiled-in driver profile has its firmware installed "
                        "(nvidia/<release>/gsp_ga10x.bin and ucodes_ga10x.bin); GA10x keeps GSP-RM firmware "
                        "580.178.04 (580.196.07 with driver_version=580.196.07), and the reported driver version "
                        "follows driver_version (auto: the booted GSP-RM release)\n");
        }
#endif
        nv_rs_rmapi_set_strict_version_check(strict_version_check);
        nv_rs_rmapi_set_driver_version(driver_version ? driver_version : "",
                                       driver_version ? strlen(driver_version) : 0);
#ifndef NV_RS_PCI_TEST_EDU
        if (!nv_rs_rmapi_driver_version_supported())
            pr_err("nvidia_rs: driver_version=%s is not supported by this GSP ABI; device opens will fail with -EPROTO\n",
                   driver_version ? driver_version : "auto");
#endif
    }
    nv_rs_rmapi_pending_unmap_had_busy = false;
#ifndef NV_RS_PCI_TEST_EDU
    smp_store_release(&nv_rs_rmapi_events_stopping, false);
    {
        unsigned long flags;

        spin_lock_irqsave(&nv_rs_pgraph_rc_lock, flags);
        nv_rs_pgraph_rc_stopping = false;
        nv_rs_pgraph_rc_reset_all_locked();
        spin_unlock_irqrestore(&nv_rs_pgraph_rc_lock, flags);
    }
#endif
    nv_rs_rmapi_state = state;
    nv_rs_pat_pool_init();
    result = misc_register(&nv_rs_rmapi_device);
    if (result) {
        nv_rs_pat_pool_exit();
        nv_rs_rmapi_state = NULL;
        if (nv_rs_ext_release_wq) {
            destroy_workqueue(nv_rs_ext_release_wq);
            nv_rs_ext_release_wq = NULL;
        }
        kvfree(state);
    } else {
        if (compat_chardev_major) {
            dev_t ctl_dev = MKDEV(NV_RS_COMPAT_MAJOR, NV_RS_COMPAT_CTL_MINOR);
            dev_t gpu_dev = MKDEV(NV_RS_COMPAT_MAJOR, 0);
#if defined(NV_RS_CLASS_CREATE_NO_OWNER) || (!defined(NV_RS_KBUILD_PROBED) && LINUX_VERSION_CODE >= KERNEL_VERSION(6, 4, 0))
            nv_rs_compat_class = class_create("nvidia-rs-compat");
#else
            nv_rs_compat_class = class_create(THIS_MODULE, "nvidia-rs-compat");
#endif
            if (IS_ERR(nv_rs_compat_class)) {
                pr_warn("nvidia_rs: compat class_create failed (%ld)\n",
                        PTR_ERR(nv_rs_compat_class));
                nv_rs_compat_class = NULL;
            } else {
                nv_rs_compat_class->devnode = nv_rs_compat_devnode;
                if (register_chrdev_region(ctl_dev, 1, "nvidia-ctl") == 0) {
                    cdev_init(&nv_rs_compat_ctl_cdev, &nv_rs_rmapi_operations);
                    nv_rs_compat_ctl_cdev.owner = THIS_MODULE;
                    if (cdev_add(&nv_rs_compat_ctl_cdev, ctl_dev, 1) == 0) {
                        struct device *d = device_create(nv_rs_compat_class, NULL, ctl_dev,
                                                         NULL, "nvidiactl");
                        if (!IS_ERR(d)) {
                            nv_rs_compat_ctl_registered = true;
                        } else {
                            cdev_del(&nv_rs_compat_ctl_cdev);
                            unregister_chrdev_region(ctl_dev, 1);
                        }
                    } else {
                        unregister_chrdev_region(ctl_dev, 1);
                    }
                } else {
                    pr_warn("nvidia_rs: major 195:255 already in use, skipping compat /dev/nvidiactl\n");
                }
                if (register_chrdev_region(gpu_dev, NV_RS_RMAPI_MAX_GPUS, "nvidia-gpu") == 0) {
                    cdev_init(&nv_rs_compat_gpu_cdev, &nv_rs_rmapi_gpu_operations);
                    nv_rs_compat_gpu_cdev.owner = THIS_MODULE;
                    if (cdev_add(&nv_rs_compat_gpu_cdev, gpu_dev, NV_RS_RMAPI_MAX_GPUS) == 0) {
                        nv_rs_compat_gpu_registered = true;
                    } else {
                        unregister_chrdev_region(gpu_dev, NV_RS_RMAPI_MAX_GPUS);
                    }
                } else {
                    pr_warn("nvidia_rs: major 195:0..%u already in use, skipping compat /dev/nvidia*\n",
                            NV_RS_RMAPI_MAX_GPUS - 1);
                }
            }
        } else if (nv_rs_runtime_engines()) {
            /* Claim standard major 195 when stock nvidia.ko is not loaded so NVML/Vulkan
             * userspace sees native device numbers; skip silently on -EBUSY to preserve
             * Dual-GPU coexistence when stock nvidia.ko owns major 195. Reserve both
             * regions before adding either cdev and gate fallback major-195 opens on
             * nv_rs_std_major_ready until both cdevs are published so a concurrent opener
             * never observes a partial major-195 namespace. */
            smp_store_release(&nv_rs_std_major_ready, false);
            if (register_chrdev_region(MKDEV(NV_RS_NV_MAJOR, NV_RS_NV_CTL_MINOR), 1, "nvidiactl") == 0) {
                if (register_chrdev_region(MKDEV(NV_RS_NV_MAJOR, 0), NV_RS_RMAPI_MAX_GPUS, "nvidia") == 0) {
                    cdev_init(&nv_rs_rmapi_ctl_cdev, &nv_rs_rmapi_operations);
                    nv_rs_rmapi_ctl_cdev.owner = THIS_MODULE;
                    if (cdev_add(&nv_rs_rmapi_ctl_cdev, MKDEV(NV_RS_NV_MAJOR, NV_RS_NV_CTL_MINOR), 1) == 0) {
                        cdev_init(&nv_rs_rmapi_gpu_cdev, &nv_rs_rmapi_gpu_cdev_operations);
                        nv_rs_rmapi_gpu_cdev.owner = THIS_MODULE;
                        if (cdev_add(&nv_rs_rmapi_gpu_cdev, MKDEV(NV_RS_NV_MAJOR, 0), NV_RS_RMAPI_MAX_GPUS) == 0) {
                            nv_rs_chrdev_ctl_registered = true;
                            nv_rs_chrdev_gpu_registered = true;
                            smp_store_release(&nv_rs_std_major_ready, true);
                        } else {
                            smp_store_release(&nv_rs_std_major_ready, false);
                            cdev_del(&nv_rs_rmapi_ctl_cdev);
                            unregister_chrdev_region(MKDEV(NV_RS_NV_MAJOR, 0), NV_RS_RMAPI_MAX_GPUS);
                            unregister_chrdev_region(MKDEV(NV_RS_NV_MAJOR, NV_RS_NV_CTL_MINOR), 1);
                        }
                    } else {
                        smp_store_release(&nv_rs_std_major_ready, false);
                        unregister_chrdev_region(MKDEV(NV_RS_NV_MAJOR, 0), NV_RS_RMAPI_MAX_GPUS);
                        unregister_chrdev_region(MKDEV(NV_RS_NV_MAJOR, NV_RS_NV_CTL_MINOR), 1);
                    }
                } else {
                    smp_store_release(&nv_rs_std_major_ready, false);
                    unregister_chrdev_region(MKDEV(NV_RS_NV_MAJOR, NV_RS_NV_CTL_MINOR), 1);
                }
            }
        }
        /* Stock nvidia.ko is a module named "nvidia": nvidia-modprobe (as run by libnvidia-ml, and from
         * 615 on before any open) is gated on access("/sys/module/nvidia/initstate"). Present that name
         * whenever this module owns the major-195 nodes, through the standard or the compat
         * (compat_chardev_major, Stage 1 desktop) registration. */
        if (nv_rs_rmapi_owns_standard_nodes() && THIS_MODULE->mkobj.kobj.parent) {
            if (sysfs_create_link_nowarn(THIS_MODULE->mkobj.kobj.parent,
                                         &THIS_MODULE->mkobj.kobj, "nvidia") == 0) {
                nv_rs_sysfs_nvidia_linked = true;
            }
        }
        nv_rs_proc_init();
    }
    return result;
}

bool nv_rs_rmapi_owns_standard_nodes(void)
{
    return (nv_rs_chrdev_ctl_registered && nv_rs_chrdev_gpu_registered) ||
           (nv_rs_compat_ctl_registered && nv_rs_compat_gpu_registered);
}

void nv_rs_rmapi_stop_backing_reclaim(void)
{
#ifndef NV_RS_PCI_TEST_EDU
    unsigned long flags;

    spin_lock_irqsave(&nv_rs_uvm_backing_reclaim_lock, flags);
    nv_rs_uvm_backing_reclaim_stopping = true;
    spin_unlock_irqrestore(&nv_rs_uvm_backing_reclaim_lock, flags);
    cancel_delayed_work_sync(&nv_rs_uvm_backing_reclaim_work);
#endif
}

void nv_rs_rmapi_node_exit(void)
{
    int status;

    if (!nv_rs_rmapi_state)
        return;
    smp_store_release(&nv_rs_std_major_ready, false);
#ifndef NV_RS_PCI_TEST_EDU
    smp_store_release(&nv_rs_rmapi_events_stopping, true);
    /* the GPUs (and their interrupts) are gone: no IRQ thread schedules the RM-event retry any more */
    cancel_delayed_work_sync(&nv_rs_rmapi_events_retry);
    {
        unsigned long flags;

        spin_lock_irqsave(&nv_rs_pgraph_rc_lock, flags);
        nv_rs_pgraph_rc_stopping = true;
        nv_rs_pgraph_rc_reset_all_locked();
        spin_unlock_irqrestore(&nv_rs_pgraph_rc_lock, flags);
    }
    cancel_work_sync(&nv_rs_pgraph_rc_work);
    atomic_set(&nv_rs_rusd_stopping, 1);
    cancel_delayed_work_sync(&nv_rs_rusd_work);
#endif
    nv_rs_rmapi_stop_backing_reclaim();
#ifndef NV_RS_PCI_TEST_EDU
    nv_rs_uvm_reclaim_backings();
#endif
    {
        unsigned long flags;
        spin_lock_irqsave(&nv_rs_gpu_nice_sched_lock, flags);
        atomic_set(&nv_rs_gpu_nice_stopping, 1);
        spin_unlock_irqrestore(&nv_rs_gpu_nice_sched_lock, flags);
    }
    /* Deregistration waits for no one: open files pin the module, so none exist here. The
     * PCI driver removes its GPUs' device nodes before this runs; a node that is still
     * live is removed here. */
    {
        int gpu;
        for (gpu = 0; gpu < NV_RS_RMAPI_MAX_GPUS; gpu++) {
            if (nv_rs_rmapi_gpu_nodes[gpu].live) {
                nv_rs_rmapi_gpu_nodes[gpu].live = false;
                nv_rs_rmapi_gpu_nodes[gpu].generation++;
                if (nv_rs_compat_gpu_registered && nv_rs_compat_class)
                    device_destroy(nv_rs_compat_class, MKDEV(NV_RS_COMPAT_MAJOR, (unsigned int)gpu));
                misc_deregister(&nv_rs_rmapi_gpu_nodes[gpu].misc);
                if (nv_rs_rmapi_gpu_nodes[gpu].release)
                    nv_rs_rmapi_gpu_nodes[gpu].release(nv_rs_rmapi_gpu_nodes[gpu].cookie);
                nv_rs_rmapi_gpu_nodes[gpu].read32 = NULL;
                nv_rs_rmapi_gpu_nodes[gpu].release = NULL;
            }
        }
    }
    nv_rs_proc_exit();
    nv_rs_rmapi_dyn_bar1_exit_drain();
    if (nv_rs_sysfs_nvidia_linked && THIS_MODULE->mkobj.kobj.parent) {
        sysfs_remove_link(THIS_MODULE->mkobj.kobj.parent, "nvidia");
        nv_rs_sysfs_nvidia_linked = false;
    }
    if (nv_rs_chrdev_gpu_registered) {
        cdev_del(&nv_rs_rmapi_gpu_cdev);
        unregister_chrdev_region(MKDEV(NV_RS_NV_MAJOR, 0), NV_RS_RMAPI_MAX_GPUS);
        nv_rs_chrdev_gpu_registered = false;
    }
    if (nv_rs_chrdev_ctl_registered) {
        cdev_del(&nv_rs_rmapi_ctl_cdev);
        unregister_chrdev_region(MKDEV(NV_RS_NV_MAJOR, NV_RS_NV_CTL_MINOR), 1);
        nv_rs_chrdev_ctl_registered = false;
    }
    if (nv_rs_compat_gpu_registered) {
        cdev_del(&nv_rs_compat_gpu_cdev);
        unregister_chrdev_region(MKDEV(NV_RS_COMPAT_MAJOR, 0), NV_RS_RMAPI_MAX_GPUS);
        nv_rs_compat_gpu_registered = false;
    }
    if (nv_rs_compat_ctl_registered) {
        device_destroy(nv_rs_compat_class, MKDEV(NV_RS_COMPAT_MAJOR, NV_RS_COMPAT_CTL_MINOR));
        cdev_del(&nv_rs_compat_ctl_cdev);
        unregister_chrdev_region(MKDEV(NV_RS_COMPAT_MAJOR, NV_RS_COMPAT_CTL_MINOR), 1);
        nv_rs_compat_ctl_registered = false;
    }
    if (nv_rs_compat_class) {
        class_destroy(nv_rs_compat_class);
        nv_rs_compat_class = NULL;
    }
    misc_deregister(&nv_rs_rmapi_device);
    cancel_delayed_work_sync(&nv_rs_gpu_nice_work);
    /* UVM pins that waited for the node mutex still hold memory: release them first. */
    {
        u32 lost = nv_rs_rmapi_drain_uvm_unpins();
        if (lost)
            pr_err("nvidia_rs: %u UVM pins could not be released\n", lost);
    }
    status = nv_rs_rmapi_close(nv_rs_rmapi_state, U64_MAX);
    nv_rs_rmapi_fast_nonstall_reset();
    synchronize_rcu();
    /* Always unregister the shrinker, cancel background scrubbing, and restore/free pooled PAT
     * pages before returning from module exit (even if engine retirement was unconfirmed). */
    nv_rs_pat_pool_exit();
    if (status) {
        pr_err("nvidia_rs: RMAPI node shutdown refused, engine retirement unconfirmed (%d)\n",
               status);
        return;
    }
    /* Every file is released by now, and with it every client and its memory objects: the
     * Rust registry is empty and no record exists. Anything else is a leak: report and drain. */
    {
        u64 leaked = nv_rs_alloc_reg_total_pages();
        u64 reserved = nv_rs_alloc_reg_reserved_pages();
        void *rem;
        u64 charge;
        if (leaked || reserved)
            pr_err("nvidia_rs: rmapi memory: %llu pages still allocated, %llu still reserved, at node exit\n",
                   leaked, reserved);
        WARN_ON_ONCE(nv_rs_pool_claims[NV_RS_POOL_WB] || nv_rs_pool_claims[NV_RS_POOL_PAT] ||
                     nv_rs_pool_credit[NV_RS_POOL_WB] || nv_rs_pool_credit[NV_RS_POOL_PAT] ||
                     nv_rs_alloc_reg_pool_claim());
        memset(nv_rs_pool_claims, 0, sizeof(nv_rs_pool_claims));
        memset(nv_rs_pool_credit, 0, sizeof(nv_rs_pool_credit));
        while ((rem = nv_rs_alloc_reg_pop_any(&charge)) != NULL)
            nv_rs_rmapi_alloc_destroy(rem, charge);
        nv_rs_rmapi_total_atomic_pins = 0;
        nv_rs_rmapi_total_pending_dma_unmaps = 0;
        nv_rs_rmapi_pending_unmap_had_busy = false;
        INIT_LIST_HEAD(&nv_rs_rmapi_pending_unmap_list);
        nv_rs_alloc_reg_release_storage();
        nv_rs_rmapi_shared_release_storage();
    }
    if (nv_rs_ext_release_wq) {
        destroy_workqueue(nv_rs_ext_release_wq);
        nv_rs_ext_release_wq = NULL;
    }
    /* every dma-buf is released (each holds the module); drop the pins the last ones handed back */
    nv_rs_dmabuf_flush_unpins();
    nv_rs_rmapi_trim_page_pools(0);
    mutex_lock(&nv_rs_sysmem_pool_lock);
    nv_rs_sysmem_pool_release_storage();
    mutex_unlock(&nv_rs_sysmem_pool_lock);
    kvfree(nv_rs_rmapi_state);
    nv_rs_rmapi_state = NULL;
    if (atomic64_read(&nv_rs_rmapi_kvalloc_live) != 0)
        pr_err("nvidia_rs: rmapi slab: %lld dynamic allocations still live at node exit\n",
               (long long)atomic64_read(&nv_rs_rmapi_kvalloc_live));
}
