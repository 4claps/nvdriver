"""Compiled-C regression tests for nvidia_rs_drm SEMSURF/PRIME fence & wait refcount lifetimes."""

import ctypes
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest


DRM_SOURCE = Path(__file__).resolve().parents[2] / "kernel-open/nvidia-drm/nvidia_rs_drm.c"
MODESET_SOURCE = Path(__file__).resolve().parents[2] / "kernel-open/nvidia-modeset/nvidia_rs_modeset.c"


def extract_function(source: str, signature_prefix: str) -> str:
    """Extract a complete C function definition starting with signature_prefix."""
    pos = 0
    while True:
        start = source.index(signature_prefix, pos)
        open_paren = source.index("(", start)
        depth = 0
        close_paren = -1
        for i in range(open_paren, len(source)):
            ch = source[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    close_paren = i
                    break
        if close_paren < 0:
            raise ValueError(f"Unmatched '(' in {signature_prefix}")
        after = source[close_paren + 1 :].lstrip()
        if after.startswith("{"):
            end = source.index("\n}\n", close_paren) + 3
            return source[start:end]
        pos = close_paren + 1


def cc_cmd() -> list[str]:
    return shlex.split(os.environ.get("CC", "cc")) or ["cc"]


class TestDrmSemsurfRefcount(unittest.TestCase):
    def test_drm_semsurf_wait_cb_fifo_and_atomic_safety(self) -> None:
        source = DRM_SOURCE.read_text(encoding="utf-8")
        funcs = "\n".join(
            [
                extract_function(source, "static void nv_rs_semsurf_put_wcb("),
                extract_function(source, "static void nv_rs_semsurf_drop_wait_list("),
                extract_function(source, "static void nv_rs_semsurf_drop_queued("),
                extract_function(source, "static int nv_rs_semsurf_signal_retry("),
                extract_function(source, "static void nv_rs_semsurf_drain_pending("),
                extract_function(source, "static void nv_rs_semsurf_wait_cb_work("),
                extract_function(source, "static void nv_rs_semsurf_wait_cb_fn("),
            ]
        )
        harness = r"""
#include <assert.h>
#include <errno.h>
#include <limits.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint64_t u64;
typedef int atomic_t;
typedef int spinlock_t;
typedef struct { int refs; } refcount_t;
struct mutex { int dummy; };
struct completion { bool done; };

#define THIS_MODULE ((void *)0x1)
#define pr_err_ratelimited(...) ((void)0)
#define usleep_range(lo, hi) ((void)(lo), (void)(hi))
#define container_of(ptr, type, member) ((type *)((char *)(ptr) - offsetof(type, member)))
#define READ_ONCE(x) (x)
#define WRITE_ONCE(x, v) ((x) = (v))
#define lockdep_assert_held(m) ((void)(m))
#define mutex_lock(m) ((void)(m))
#define mutex_unlock(m) ((void)(m))
#define spin_lock(l) do { *(l) = 1; } while (0)
#define spin_unlock(l) do { *(l) = 0; } while (0)
#define spin_lock_irqsave(l, f) do { *(l) = 1; (f) = 0; } while (0)
#define spin_unlock_irqrestore(l, f) do { *(l) = 0; (void)(f); } while (0)
#define atomic_cmpxchg(p, old, nv) ({ int _cur = *(p); if (_cur == (old)) *(p) = (nv); _cur; })
#define atomic_read(p) (*(p))
static inline void init_completion(struct completion *c) { c->done = false; }
static inline void complete_all(struct completion *c) { c->done = true; }

static inline void refcount_set(refcount_t *r, int n) { r->refs = n; }
static inline void refcount_inc(refcount_t *r) { assert(r->refs > 0); r->refs++; }
static inline void refcount_dec(refcount_t *r) { assert(r->refs > 1); r->refs--; }
static inline bool refcount_dec_and_test(refcount_t *r) {
    assert(r->refs > 0);
    return --r->refs == 0;
}

struct list_head { struct list_head *next, *prev; };
#define LIST_HEAD_INIT(name) { &(name), &(name) }
#define LIST_HEAD(name) struct list_head name = LIST_HEAD_INIT(name)
static inline void INIT_LIST_HEAD(struct list_head *h) { h->next = h; h->prev = h; }
static inline bool list_empty(const struct list_head *h) { return h->next == h; }
static inline void list_add_tail(struct list_head *n, struct list_head *h) {
    n->prev = h->prev; n->next = h; h->prev->next = n; h->prev = n;
}
static inline void list_del_init(struct list_head *e) {
    e->prev->next = e->next; e->next->prev = e->prev; INIT_LIST_HEAD(e);
}
static inline void list_splice_init(struct list_head *list, struct list_head *head) {
    if (!list_empty(list)) {
        struct list_head *first = list->next;
        struct list_head *last = list->prev;
        struct list_head *at = head->next;
        first->prev = head;
        head->next = first;
        last->next = at;
        at->prev = last;
        INIT_LIST_HEAD(list);
    }
}
#define list_first_entry(h, type, member) container_of((h)->next, type, member)
#define list_entry(ptr, type, member) container_of(ptr, type, member)
#define list_for_each_entry_safe(pos, n, head, member) \
    for (pos = list_entry((head)->next, typeof(*pos), member), \
         n = list_entry(pos->member.next, typeof(*pos), member); \
         &pos->member != (head); \
         pos = n, n = list_entry(n->member.next, typeof(*n), member))

struct dma_fence { int refs; };
struct dma_fence_cb { int dummy; };
struct work_struct { int dummy; };
struct workqueue_struct { int dummy; };
struct nv_rs_kms_semsurf { int id; };
struct drm_gem_object { int refs; };

struct nv_rs_gem_object {
    struct drm_gem_object base;
    struct nv_rs_kms_semsurf *semsurf;
    spinlock_t fence_signal_lock;
    struct list_head fence_signal_list;
    struct mutex fence_signal_mutex;
    struct mutex fence_ctx_lifecycle_lock;
    atomic_t fence_signal_err;
    unsigned int fence_ctx_open_handles;
    u64 fence_ctx_gen;
    bool fence_ctx_closing;
};

struct nv_rs_semsurf_wait_cb {
    struct dma_fence_cb cb;
    struct list_head node;
    struct list_head pending_link;
    struct work_struct signal_work;
    struct completion handoff_done;
    struct dma_fence *in_fence;
    refcount_t refs;
    struct nv_rs_kms_semsurf *semsurf;
    struct nv_rs_gem_object *ctx_gem;
    u64 ctx_gen;
    u64 index;
    u64 post_wait_value;
    bool fired;
    bool drop_only;
};

static spinlock_t nv_rs_pending_waits_lock;
static struct workqueue_struct dummy_wq;
static struct workqueue_struct *nv_rs_fence_wq = &dummy_wq;
static bool nv_rs_drm_exiting = false;
static bool in_atomic_ctx = false;
static bool mock_queue_fail = false;
static struct work_struct *queued_wq_work = NULL;
static struct work_struct *scheduled_sys_work = NULL;
static int mod_refs = 0;
static int live_allocs = 0;
static int mock_signal_calls = 0;
static int mock_eagain_budget = 0;
static int mock_signal_rc = 0;
static u64 signaled_log[8];
static int signaled_log_n = 0;

static void module_put(void *m) {
    (void)m;
    assert(!in_atomic_ctx);
    assert(mod_refs > 0);
    mod_refs--;
}
static void drm_gem_object_put(struct drm_gem_object *obj) {
    assert(!in_atomic_ctx);
    assert(obj->refs > 0);
    obj->refs--;
}
static void dma_fence_put(struct dma_fence *f) {
    assert(!in_atomic_ctx);
    assert(f && f->refs > 0);
    f->refs--;
}
static void kfree(void *p) {
    assert(!in_atomic_ctx);
    assert(live_allocs > 0);
    live_allocs--;
    free(p);
}
static bool queue_work(struct workqueue_struct *wq, struct work_struct *w) {
    assert(wq == &dummy_wq);
    /* Handoff invariant: nv_rs_pending_waits_lock must remain held across
     * pending_link removal and queue_work so close cannot slip in between. */
    if (in_atomic_ctx)
        assert(nv_rs_pending_waits_lock == 1);
    if (mock_queue_fail) return false;
    queued_wq_work = w;
    return true;
}
static bool schedule_work(struct work_struct *w) {
    if (in_atomic_ctx)
        assert(nv_rs_pending_waits_lock == 1);
    if (mock_queue_fail) return false;
    scheduled_sys_work = w;
    return true;
}

static int mock_semsurf_signal(struct nv_rs_kms_semsurf *ss, u64 idx, u64 val) {
    (void)ss; (void)idx;
    assert(!in_atomic_ctx);
    mock_signal_calls++;
    if (mock_eagain_budget > 0) {
        mock_eagain_budget--;
        return -EAGAIN;
    }
    if (mock_signal_rc != 0)
        return mock_signal_rc;
    assert(signaled_log_n < 8);
    signaled_log[signaled_log_n++] = val;
    return 0;
}

static struct {
    int (*semsurf_signal)(struct nv_rs_kms_semsurf *, u64, u64);
} nv_kms = { .semsurf_signal = mock_semsurf_signal };
"""
        cases = r"""
static struct nv_rs_semsurf_wait_cb *alloc_wcb(struct nv_rs_gem_object *gem,
                                               struct nv_rs_kms_semsurf *ss,
                                               struct dma_fence *fence,
                                               u64 val) {
    struct nv_rs_semsurf_wait_cb *wcb = calloc(1, sizeof(*wcb));
    assert(wcb);
    live_allocs++;
    INIT_LIST_HEAD(&wcb->node);
    INIT_LIST_HEAD(&wcb->pending_link);
    init_completion(&wcb->handoff_done);
    refcount_set(&wcb->refs, 1);
    wcb->in_fence = fence;
    fence->refs++;
    wcb->semsurf = ss;
    wcb->ctx_gem = gem;
    wcb->index = 3;
    wcb->post_wait_value = val;
    gem->base.refs++;
    mod_refs++;
    return wcb;
}

int main(void) {
    struct nv_rs_kms_semsurf ss = { .id = 7 };
    struct nv_rs_gem_object gem;
    struct dma_fence fence = { .refs = 0 };
    struct nv_rs_semsurf_wait_cb *wcb;

    memset(&gem, 0, sizeof(gem));
    gem.base.refs = 1;
    gem.semsurf = &ss;
    INIT_LIST_HEAD(&gem.fence_signal_list);

    /* 1. Atomic dma_fence_cb enqueues & schedules signal_work without signaling in atomic ctx. */
    wcb = alloc_wcb(&gem, &ss, &fence, 99);
    in_atomic_ctx = true;
    nv_rs_semsurf_wait_cb_fn(&fence, &wcb->cb);
    in_atomic_ctx = false;
    assert(wcb->fired && queued_wq_work == &wcb->signal_work);
    assert(mock_signal_calls == 0 && gem.base.refs == 2 && mod_refs == 1 && fence.refs == 1);

    /* 2. Transient -EAGAIN retries in worker and succeeds; all refs drop cleanly. */
    mock_eagain_budget = 2;
    nv_rs_semsurf_wait_cb_work(queued_wq_work);
    assert(mock_signal_calls == 3 && signaled_log_n == 1 && signaled_log[0] == 99);
    assert(list_empty(&gem.fence_signal_list));
    assert(gem.base.refs == 1 && mod_refs == 0 && fence.refs == 0 && live_allocs == 0);

    /* 3. Strict FIFO ordering: queued callback (val=5) drains BEFORE inline wait (val=1). */
    signaled_log_n = 0;
    queued_wq_work = NULL;
    wcb = alloc_wcb(&gem, &ss, &fence, 5);
    in_atomic_ctx = true;
    nv_rs_semsurf_wait_cb_fn(&fence, &wcb->cb);
    in_atomic_ctx = false;
    assert(queued_wq_work == &wcb->signal_work);
    /* Inline -ENOENT path drains pending first, then signals val=1. */
    nv_rs_semsurf_drain_pending(&gem);
    assert(nv_rs_semsurf_signal_retry(&gem, &ss, 3, 1) == 0);
    assert(signaled_log_n == 2 && signaled_log[0] == 5 && signaled_log[1] == 1);
    /* Deferred worker runs later on empty list and drops its worker ref cleanly. */
    nv_rs_semsurf_wait_cb_work(queued_wq_work);
    assert(gem.base.refs == 1 && mod_refs == 0 && fence.refs == 0 && live_allocs == 0);

    /* 4. Fallback to schedule_work when nv_rs_fence_wq == NULL, plus error propagation. */
    nv_rs_fence_wq = NULL;
    scheduled_sys_work = NULL;
    wcb = alloc_wcb(&gem, &ss, &fence, 123);
    in_atomic_ctx = true;
    nv_rs_semsurf_wait_cb_fn(&fence, &wcb->cb);
    in_atomic_ctx = false;
    assert(scheduled_sys_work == &wcb->signal_work);
    mock_signal_rc = -ERANGE;
    nv_rs_semsurf_wait_cb_work(scheduled_sys_work);
    mock_signal_rc = 0;
    assert(atomic_read(&gem.fence_signal_err) == -ERANGE);
    assert(gem.base.refs == 1 && mod_refs == 0 && fence.refs == 0 && live_allocs == 0);
    nv_rs_fence_wq = &dummy_wq;

    /* 5. Rejected queue_work leaves wcb on fence_signal_list without freeing in atomic ctx,
     *    and nv_rs_semsurf_drop_queued cleans it up safely in process context! */
    wcb = alloc_wcb(&gem, &ss, &fence, 201);
    mock_queue_fail = true;
    in_atomic_ctx = true;
    nv_rs_semsurf_wait_cb_fn(&fence, &wcb->cb);
    in_atomic_ctx = false;
    mock_queue_fail = false;
    assert(!list_empty(&gem.fence_signal_list) && wcb->refs.refs == 1);
    assert(gem.base.refs == 2 && mod_refs == 1 && fence.refs == 1 && live_allocs == 1);
    nv_rs_semsurf_drop_queued(&gem);
    assert(list_empty(&gem.fence_signal_list));
    assert(gem.base.refs == 1 && mod_refs == 0 && fence.refs == 0 && live_allocs == 0);

    /* 6. fence_ctx_closing stops -EAGAIN retry loop after 1 attempt (no 20-retry spin). */
    gem.fence_ctx_closing = true;
    mock_signal_calls = 0;
    mock_eagain_budget = 20;
    assert(nv_rs_semsurf_signal_retry(&gem, &ss, 3, 77) == -EAGAIN);
    assert(mock_signal_calls == 1);
    mock_eagain_budget = 0;

    /* 7. Fired callback racing after fence_ctx_closing: must NOT drop GEM/module/fence
     *    refs in atomic context, must mark drop_only=true, and worker drops all refs
     *    in process context without calling semsurf_signal. */
    mock_signal_calls = 0;
    queued_wq_work = NULL;
    wcb = alloc_wcb(&gem, &ss, &fence, 303);
    in_atomic_ctx = true;
    nv_rs_semsurf_wait_cb_fn(&fence, &wcb->cb);
    in_atomic_ctx = false;
    assert(wcb->fired && wcb->drop_only && wcb->handoff_done.done);
    assert(queued_wq_work == &wcb->signal_work);
    assert(gem.base.refs == 2 && mod_refs == 1 && fence.refs == 1 && live_allocs == 1);
    nv_rs_semsurf_wait_cb_work(queued_wq_work);
    assert(mock_signal_calls == 0);
    assert(list_empty(&gem.fence_signal_list));
    assert(gem.base.refs == 1 && mod_refs == 0 && fence.refs == 0 && live_allocs == 0);

    /* 8. Fired callback after fence_ctx_closing with rejected queue_work: still atomic-safe,
     *    dropped safely in process context by drop_queued with zero semsurf_signal calls. */
    mock_signal_calls = 0;
    wcb = alloc_wcb(&gem, &ss, &fence, 404);
    mock_queue_fail = true;
    in_atomic_ctx = true;
    nv_rs_semsurf_wait_cb_fn(&fence, &wcb->cb);
    in_atomic_ctx = false;
    mock_queue_fail = false;
    assert(wcb->fired && wcb->drop_only && wcb->handoff_done.done);
    assert(!list_empty(&gem.fence_signal_list) && wcb->refs.refs == 1);
    assert(gem.base.refs == 2 && mod_refs == 1 && fence.refs == 1);
    nv_rs_semsurf_drop_queued(&gem);
    assert(mock_signal_calls == 0 && list_empty(&gem.fence_signal_list));
    assert(gem.base.refs == 1 && mod_refs == 0 && fence.refs == 0 && live_allocs == 0);

    /* 9. Stale generation wcb firing after context reopened to new generation: marked
     *    drop_only and never signals the reopened context. */
    gem.fence_ctx_closing = false;
    gem.fence_ctx_gen = 2;
    mock_signal_calls = 0;
    queued_wq_work = NULL;
    wcb = alloc_wcb(&gem, &ss, &fence, 505);
    wcb->ctx_gen = 1;
    in_atomic_ctx = true;
    nv_rs_semsurf_wait_cb_fn(&fence, &wcb->cb);
    in_atomic_ctx = false;
    assert(wcb->drop_only && queued_wq_work == &wcb->signal_work);
    nv_rs_semsurf_wait_cb_work(queued_wq_work);
    assert(mock_signal_calls == 0);
    assert(gem.base.refs == 1 && mod_refs == 0 && fence.refs == 0 && live_allocs == 0);
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "drm_semsurf_wait_cb_fifo_test"
            subprocess.run(
                [*cc_cmd(), "-std=gnu11", "-Wall", "-Werror", "-x", "c", "-", "-o", str(exe)],
                input="\n".join([harness, funcs, cases]),
                text=True,
                check=True,
            )
            subprocess.run([str(exe)], check=True)

    def test_drm_module_refcount_zero_on_orphan_wait_and_fence_teardown_races(self) -> None:
        source = DRM_SOURCE.read_text(encoding="utf-8")
        funcs = "\n".join(
            [
                "static bool nv_rs_cancel_active_fences(struct nv_rs_gem_object *match_ctx);",
                "static bool nv_rs_cancel_pending_waits(struct nv_rs_gem_object *match_ctx);",
                "static void nv_rs_semsurf_drop_queued(struct nv_rs_gem_object *ctx_gem);",
                extract_function(source, "static int nv_rs_gem_open_object("),
                extract_function(source, "static void nv_rs_gem_close_object("),
                extract_function(source, "static void nv_rs_fence_release_work("),
                extract_function(source, "static void nv_rs_fence_release("),
                extract_function(source, "static void nv_rs_semsurf_waiter_fired("),
                extract_function(source, "static void nv_rs_semsurf_timeout_work("),
                extract_function(source, "static bool nv_rs_cancel_active_fences("),
                extract_function(source, "static bool nv_rs_prime_fence_read_sem("),
                extract_function(source, "static void nv_rs_prime_poll_work("),
                extract_function(source, "static struct dma_fence *nv_rs_create_prime_fence("),
                extract_function(source, "static struct dma_fence *nv_rs_create_semsurf_fence("),
                extract_function(source, "static void nv_rs_semsurf_put_wcb("),
                extract_function(source, "static void nv_rs_semsurf_drop_wcb_if_queued("),
                extract_function(source, "static bool nv_rs_cancel_pending_waits("),
                extract_function(source, "static void nv_rs_semsurf_drop_wait_list("),
                extract_function(source, "static void nv_rs_semsurf_drop_queued("),
                extract_function(source, "static int nv_rs_semsurf_signal_retry("),
                extract_function(source, "static void nv_rs_semsurf_drain_pending("),
                extract_function(source, "static void nv_rs_semsurf_wait_cb_work("),
                extract_function(source, "static void nv_rs_semsurf_wait_cb_fn("),
                extract_function(source, "static int nv_rs_ioctl_semsurf_fence_wait("),
            ]
        )
        harness = r"""
#include <assert.h>
#include <errno.h>
#include <limits.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t  u8;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int32_t  s32;
typedef int atomic_t;
typedef long long atomic64_t;
typedef int spinlock_t;
typedef struct { int refs; } refcount_t;
struct mutex { int dummy; };
struct completion { bool done; };

#define THIS_MODULE ((void *)0x1)
#define GFP_KERNEL 0
#define NV_RS_SEMSURF_FENCE_MAX_TIMEOUT_MS 5000U
#define ERR_PTR(e) ((void *)(intptr_t)(e))
#define IS_ERR(p) ((uintptr_t)(p) >= (uintptr_t)-4095L)
#define PTR_ERR(p) ((int)(intptr_t)(p))
#define msecs_to_jiffies(ms) ((unsigned long)(ms))
#define time_after_eq(a, b) ((long)((a) - (b)) >= 0)
#define pr_err_ratelimited(...) ((void)0)
#define usleep_range(lo, hi) ((void)(lo), (void)(hi))
#define container_of(ptr, type, member) ((type *)((char *)(ptr) - offsetof(type, member)))
#define READ_ONCE(x) (x)
#define WRITE_ONCE(x, v) ((x) = (v))
#define __iomem
#define __force
#define readl(p) (*(const volatile u32 *)(p))
#define spin_lock_init(l) do { *(l) = 0; } while (0)
#define spin_lock(l) do { *(l) = 1; } while (0)
#define spin_unlock(l) do { *(l) = 0; } while (0)
#define spin_lock_irqsave(l, f) do { *(l) = 1; (f) = 0; } while (0)
#define spin_unlock_irqrestore(l, f) do { *(l) = 0; (void)(f); } while (0)
#define lockdep_assert_held(m) ((void)(m))
#define mutex_lock(m) ((void)(m))
#define mutex_unlock(m) ((void)(m))
#define atomic_read(p) (*(p))
#define atomic_set(p, v) do { *(p) = (v); } while (0)
#define atomic_xchg(p, nv) ({ int _old = *(p); *(p) = (nv); _old; })
#define atomic_cmpxchg(p, old, nv) ({ int _cur = *(p); if (_cur == (old)) *(p) = (nv); _cur; })
#define atomic64_inc_return(p) (++(*(p)))
static inline void init_completion(struct completion *c) { c->done = false; }
static inline void complete_all(struct completion *c) { c->done = true; }
static inline void wait_for_completion(struct completion *c) { assert(c->done); }

static inline void refcount_set(refcount_t *r, int n) { r->refs = n; }
static inline void refcount_inc(refcount_t *r) { assert(r->refs > 0); r->refs++; }
static inline void refcount_dec(refcount_t *r) { assert(r->refs > 1); r->refs--; }
static inline bool refcount_dec_and_test(refcount_t *r) {
    assert(r->refs > 0);
    return --r->refs == 0;
}

struct list_head { struct list_head *next, *prev; };
#define LIST_HEAD_INIT(name) { &(name), &(name) }
#define LIST_HEAD(name) struct list_head name = LIST_HEAD_INIT(name)
static inline void INIT_LIST_HEAD(struct list_head *h) { h->next = h; h->prev = h; }
static inline bool list_empty(const struct list_head *h) { return h->next == h; }
static inline void list_add_tail(struct list_head *n, struct list_head *h) {
    n->prev = h->prev; n->next = h; h->prev->next = n; h->prev = n;
}
static inline void list_del_init(struct list_head *e) {
    e->prev->next = e->next; e->next->prev = e->prev; INIT_LIST_HEAD(e);
}
static inline void list_splice_init(struct list_head *list, struct list_head *head) {
    if (!list_empty(list)) {
        struct list_head *first = list->next;
        struct list_head *last = list->prev;
        struct list_head *at = head->next;
        first->prev = head;
        head->next = first;
        last->next = at;
        at->prev = last;
        INIT_LIST_HEAD(list);
    }
}
#define list_first_entry(h, type, member) container_of((h)->next, type, member)
#define list_entry(ptr, type, member) container_of(ptr, type, member)
#define list_for_each_entry_safe(pos, n, head, member) \
    for (pos = list_entry((head)->next, typeof(*pos), member), \
         n = list_entry(pos->member.next, typeof(*pos), member); \
         &pos->member != (head); \
         pos = n, n = list_entry(n->member.next, typeof(*n), member))

enum nv_rs_gem_kind {
    NV_RS_GEM_NVKMS = 0,
    NV_RS_GEM_DMABUF = 1,
    NV_RS_GEM_USERMEMORY = 2,
    NV_RS_GEM_FENCE_CTX = 3,
    NV_RS_GEM_PRIME_FENCE_CTX = 4,
};

struct dma_fence;
struct dma_fence_cb;
typedef void (*dma_fence_func_t)(struct dma_fence *fence, struct dma_fence_cb *cb);
struct dma_fence_ops {
    void (*release)(struct dma_fence *fence);
};
struct dma_fence_cb {
    struct list_head node;
    dma_fence_func_t func;
};
struct dma_fence {
    const struct dma_fence_ops *ops;
    spinlock_t *lock;
    struct list_head cb_list;
    int refs;
    int error;
    bool signaled;
};

struct work_struct;
typedef void (*work_func_t)(struct work_struct *work);
struct work_struct {
    work_func_t func;
    bool queued;
};
struct delayed_work {
    struct work_struct work;
    bool pending;
};
struct workqueue_struct { int dummy; };

struct drm_device { void *dev_private; };
struct drm_file { int unused; };
struct nv_rs_kms_memory {
    void *kmap_addr;
    size_t size;
    bool is_vidmem;
    u64 bar1_cookie;
    struct mutex bar1_lock;
    bool bar1_revoked;
};
struct nv_rs_kms_semsurf { int id; };
struct nv_rs_kms_semsurf_waiter { int id; };
struct drm_gem_object {
    int refs;
    u32 handle_count;
};
struct nv_rs_gem_object {
    struct drm_gem_object base;
    enum nv_rs_gem_kind kind;
    struct nv_rs_kms_memory *kms_mem;
    void __iomem *prime_bar1_io;
    struct nv_rs_kms_semsurf *semsurf;
    u64 fence_ctx_id;
    u64 fence_sem_index;
    atomic64_t fence_seqno;
    spinlock_t fence_signal_lock;
    struct list_head fence_signal_list;
    struct mutex fence_signal_mutex;
    struct mutex fence_ctx_lifecycle_lock;
    atomic_t fence_signal_err;
    unsigned int fence_ctx_open_handles;
    u64 fence_ctx_gen;
    bool fence_ctx_closing;
};
struct nv_rs_semsurf_fence {
    struct dma_fence base;
    spinlock_t lock;
    struct list_head active_link;
    struct nv_rs_gem_object *ctx_gem;
    struct nv_rs_kms_semsurf *semsurf;
    struct nv_rs_kms_semsurf_waiter *waiter;
    struct delayed_work timeout_work;
    struct work_struct release_work;
    u64 ctx_gen;
    u32 prime_thresh;
    unsigned long prime_deadline;
    bool done;
    bool timeout_armed;
};
struct nv_rs_semsurf_wait_cb {
    struct dma_fence_cb cb;
    struct list_head node;
    struct list_head pending_link;
    struct work_struct signal_work;
    struct completion handoff_done;
    struct dma_fence *in_fence;
    refcount_t refs;
    struct nv_rs_kms_semsurf *semsurf;
    struct nv_rs_gem_object *ctx_gem;
    u64 ctx_gen;
    u64 index;
    u64 post_wait_value;
    bool fired;
    bool drop_only;
};
struct drm_nvidia_semsurf_fence_wait_params {
    u32 fence_context_handle;
    s32 fd;
    u64 pre_wait_value;
    u64 post_wait_value;
};

static bool nv_rs_drm_exiting = false;
static unsigned long jiffies = 1000UL;
static struct workqueue_struct dummy_wq;
static struct workqueue_struct *nv_rs_fence_wq = &dummy_wq;
static spinlock_t nv_rs_active_fences_lock;
static struct list_head nv_rs_active_fences = { &nv_rs_active_fences, &nv_rs_active_fences };
static spinlock_t nv_rs_pending_waits_lock;
static struct list_head nv_rs_pending_waits = { &nv_rs_pending_waits, &nv_rs_pending_waits };

static int g_mod_refs = 0;
static int g_mod_get_calls = 0;
static int g_mod_put_calls = 0;
static int g_live_allocs = 0;
static bool g_try_mod_fail = false;
static bool g_oom_fail = false;
static bool g_queue_w_fail = false;
static bool g_queue_dw_fail = false;
static int g_add_cb_mode = 0; /* 0=normal, 1=fire+drain immediately, 2=close ctx during add_cb, 3=return -EINVAL */
static bool g_fire_during_remove_cb = false;
static int g_reg_waiter_mode = 0; /* 0=pending, 1=already signaled, 2=error, 3=fire immediately, 4=close ctx during reg */
static struct nv_rs_kms_semsurf_waiter g_fake_waiter = { .id = 1 };
static bool g_waiter_live = false;
static int g_cancel_waiter_calls = 0;
static int g_signal_calls = 0;
static int g_signal_rc = 0;
static struct nv_rs_gem_object *g_lookup_gem = NULL;
static struct dma_fence *g_sync_fd_fence = NULL;
static struct work_struct *g_wq_items[64];
static int g_wq_count = 0;

static void nv_rs_fence_release(struct dma_fence *fence);
static const struct dma_fence_ops nv_rs_semsurf_fence_ops = {
    .release = nv_rs_fence_release,
};

static inline struct nv_rs_gem_object *to_nv_gem(struct drm_gem_object *o) {
    return (struct nv_rs_gem_object *)o;
}
static bool drm_dev_enter(struct drm_device *d, int *idx) { (void)d; *idx = 0; return true; }
static void drm_dev_exit(int idx) { (void)idx; }
static bool try_module_get(void *m) {
    (void)m;
    if (g_try_mod_fail) return false;
    g_mod_refs++;
    g_mod_get_calls++;
    return true;
}
static void module_put(void *m) {
    (void)m;
    assert(g_mod_refs > 0);
    g_mod_refs--;
    g_mod_put_calls++;
}
static void *kzalloc(size_t sz, int fl) {
    (void)fl;
    if (g_oom_fail) return NULL;
    void *p = calloc(1, sz);
    assert(p);
    g_live_allocs++;
    return p;
}
static void kfree(void *p) {
    if (!p) return;
    assert(g_live_allocs > 0);
    g_live_allocs--;
    free(p);
}
static void drm_gem_object_get(struct drm_gem_object *o) { o->refs++; }
static void drm_gem_object_put(struct drm_gem_object *o) { assert(o && o->refs > 0); o->refs--; }
static struct drm_gem_object *drm_gem_object_lookup(struct drm_file *fp, u32 h) {
    (void)fp; (void)h;
    if (!g_lookup_gem) return NULL;
    g_lookup_gem->base.refs++;
    return &g_lookup_gem->base;
}
static void INIT_WORK(struct work_struct *w, work_func_t fn) { w->func = fn; w->queued = false; }
static void INIT_DELAYED_WORK(struct delayed_work *dw, work_func_t fn) {
    dw->work.func = fn; dw->work.queued = false; dw->pending = false;
}
static bool queue_work(struct workqueue_struct *wq, struct work_struct *w) {
    (void)wq;
    if (g_queue_w_fail || w->queued) return false;
    w->queued = true;
    assert(g_wq_count < 64);
    g_wq_items[g_wq_count++] = w;
    return true;
}
static bool schedule_work(struct work_struct *w) { return queue_work(NULL, w); }
static bool queue_delayed_work(struct workqueue_struct *wq, struct delayed_work *dw, unsigned long d) {
    (void)wq; (void)d;
    if (g_queue_dw_fail || dw->pending) return false;
    dw->pending = true;
    return true;
}
static bool schedule_delayed_work(struct delayed_work *dw, unsigned long d) {
    return queue_delayed_work(NULL, dw, d);
}
static bool cancel_delayed_work(struct delayed_work *dw) {
    if (!dw->pending) return false;
    dw->pending = false;
    return true;
}
static bool cancel_delayed_work_sync(struct delayed_work *dw) {
    return cancel_delayed_work(dw);
}
static void flush_workqueue(struct workqueue_struct *wq) {
    (void)wq;
    while (g_wq_count > 0) {
        struct work_struct *w = g_wq_items[0];
        memmove(&g_wq_items[0], &g_wq_items[1], (size_t)(g_wq_count - 1) * sizeof(w));
        g_wq_count--;
        w->queued = false;
        w->func(w);
    }
}
static bool flush_work(struct work_struct *target) {
    for (int i = 0; i < g_wq_count; i++) {
        if (g_wq_items[i] == target) {
            memmove(&g_wq_items[i], &g_wq_items[i + 1], (size_t)(g_wq_count - i - 1) * sizeof(target));
            g_wq_count--;
            target->queued = false;
            target->func(target);
            return true;
        }
    }
    return false;
}

static void dma_fence_init(struct dma_fence *f, const struct dma_fence_ops *ops,
                           spinlock_t *lock, u64 ctx, u64 seqno) {
    (void)ctx; (void)seqno;
    f->ops = ops;
    f->lock = lock;
    INIT_LIST_HEAD(&f->cb_list);
    f->refs = 1;
    f->error = 0;
    f->signaled = false;
}
static void dma_fence_get(struct dma_fence *f) { assert(f && f->refs > 0); f->refs++; }
static struct dma_fence *dma_fence_get_rcu(struct dma_fence *f) {
    if (!f || f->refs <= 0) return NULL;
    f->refs++;
    return f;
}
static void dma_fence_put(struct dma_fence *f) {
    assert(f && f->refs > 0);
    f->refs--;
    if (f->refs == 0 && f->ops && f->ops->release)
        f->ops->release(f);
}
static void dma_fence_free(struct dma_fence *f) { kfree(f); }
static void dma_fence_set_error(struct dma_fence *f, int err) { f->error = err; }
static void dma_fence_signal(struct dma_fence *f) {
    struct dma_fence_cb *cb, *tmp;
    if (f->signaled) return;
    f->signaled = true;
    list_for_each_entry_safe(cb, tmp, &f->cb_list, node) {
        list_del_init(&cb->node);
        cb->func(f, cb);
    }
}
static struct dma_fence *sync_file_get_fence(int fd) {
    (void)fd;
    if (!g_sync_fd_fence) return NULL;
    dma_fence_get(g_sync_fd_fence);
    return g_sync_fd_fence;
}
static int dma_fence_add_callback(struct dma_fence *f, struct dma_fence_cb *cb,
                                  dma_fence_func_t func) {
    if (g_add_cb_mode == 3) return -EINVAL;
    if (f->signaled) return -ENOENT;
    INIT_LIST_HEAD(&cb->node);
    cb->func = func;
    list_add_tail(&cb->node, &f->cb_list);
    if (g_add_cb_mode == 1) {
        /* Simulate immediate signal + full worker drain before ioctl resumes! */
        dma_fence_signal(f);
        flush_workqueue(nv_rs_fence_wq);
    } else if (g_add_cb_mode == 2) {
        /* Simulate concurrent close marking context closing while add_callback runs! */
        g_lookup_gem->fence_ctx_closing = true;
    }
    return 0;
}
static bool dma_fence_remove_callback(struct dma_fence *f, struct dma_fence_cb *cb) {
    if (g_fire_during_remove_cb && !f->signaled) {
        g_fire_during_remove_cb = false;
        dma_fence_signal(f);
        return false;
    }
    if (list_empty(&cb->node)) return false;
    list_del_init(&cb->node);
    return true;
}

static int mock_semsurf_register_waiter(struct nv_rs_kms_semsurf *ss, u64 idx, u64 wv,
                                        void (*cb)(void *), void *ctx,
                                        struct nv_rs_kms_semsurf_waiter **out_w) {
    (void)ss; (void)idx; (void)wv;
    *out_w = NULL;
    if (g_reg_waiter_mode == 1) return 1;
    if (g_reg_waiter_mode == 2) return -EAGAIN;
    if (g_reg_waiter_mode == 3) {
        /* Waiter fires synchronously BEFORE create arms timeout_work! */
        cb(ctx);
        return 0;
    }
    g_waiter_live = true;
    *out_w = &g_fake_waiter;
    if (g_reg_waiter_mode == 4)
        g_lookup_gem->fence_ctx_closing = true;
    return 0;
}
static bool mock_semsurf_cancel_waiter(struct nv_rs_kms_semsurf *ss,
                                       struct nv_rs_kms_semsurf_waiter *w) {
    (void)ss; (void)w;
    g_cancel_waiter_calls++;
    if (!g_waiter_live) return false;
    g_waiter_live = false;
    return true;
}
static int mock_semsurf_signal(struct nv_rs_kms_semsurf *ss, u64 idx, u64 val) {
    (void)ss; (void)idx; (void)val;
    g_signal_calls++;
    return g_signal_rc;
}
static struct {
    int (*semsurf_register_waiter)(struct nv_rs_kms_semsurf *, u64, u64,
                                   void (*)(void *), void *,
                                   struct nv_rs_kms_semsurf_waiter **);
    bool (*semsurf_cancel_waiter)(struct nv_rs_kms_semsurf *,
                                  struct nv_rs_kms_semsurf_waiter *);
    int (*semsurf_signal)(struct nv_rs_kms_semsurf *, u64, u64);
} nv_kms = {
    .semsurf_register_waiter = mock_semsurf_register_waiter,
    .semsurf_cancel_waiter = mock_semsurf_cancel_waiter,
    .semsurf_signal = mock_semsurf_signal,
};
"""
        cases = r"""
static void init_semsurf_ctx(struct nv_rs_gem_object *gem, struct nv_rs_kms_semsurf *ss) {
    struct drm_file fp = { 0 };
    memset(gem, 0, sizeof(*gem));
    gem->base.refs = 1;
    gem->base.handle_count = 1;
    gem->kind = NV_RS_GEM_FENCE_CTX;
    gem->semsurf = ss;
    gem->fence_ctx_id = 1;
    INIT_LIST_HEAD(&gem->fence_signal_list);
    assert(nv_rs_gem_open_object(&gem->base, &fp) == 0);
}

static void init_foreign_fence(struct dma_fence *f, bool signaled) {
    memset(f, 0, sizeof(*f));
    INIT_LIST_HEAD(&f->cb_list);
    f->refs = 1;
    f->signaled = signaled;
}

int main(void) {
    struct drm_device dev = { .dev_private = (void *)1 };
    struct drm_file fp = { 0 };
    struct nv_rs_kms_semsurf ss = { .id = 42 };
    struct nv_rs_gem_object gem, gem2;
    struct dma_fence foreign, foreign2;
    struct drm_nvidia_semsurf_fence_wait_params wp = {
        .fence_context_handle = 1, .fd = 7, .pre_wait_value = 1, .post_wait_value = 2,
    };

    /* 1. PRIMARY REFCOUNT LEAK REPRODUCER: orphaned unsignaled foreign in_fence in SEMSURF_FENCE_WAIT.
     * Caller drops sync_file immediately; driver MUST retain in_fence while armed and
     * cancel via dma_fence_remove_callback on nv_rs_gem_close_object -> mod_refs == 0! */
    init_semsurf_ctx(&gem, &ss);
    init_foreign_fence(&foreign, false);
    g_lookup_gem = &gem;
    g_sync_fd_fence = &foreign;
    assert(nv_rs_ioctl_semsurf_fence_wait(&dev, &wp, &fp) == 0);
    dma_fence_put(&foreign); /* Userspace closes sync_file FD immediately. */
    assert(foreign.refs == 1); /* Driver retains in_fence ref while cb is armed! */
    assert(g_mod_refs == 1 && gem.base.refs == 2 && !list_empty(&nv_rs_pending_waits));

    nv_rs_gem_close_object(&gem.base, &fp); /* Client exits without foreign fence signaling. */
    assert(foreign.refs == 0);
    assert(list_empty(&foreign.cb_list) && list_empty(&nv_rs_pending_waits));
    assert(gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);

    /* 2. Fast-fire race: in_fence signals & signal_work drains BEFORE ioctl publishes wcb. */
    init_semsurf_ctx(&gem, &ss);
    init_foreign_fence(&foreign, false);
    g_add_cb_mode = 1;
    assert(nv_rs_ioctl_semsurf_fence_wait(&dev, &wp, &fp) == 0);
    g_add_cb_mode = 0;
    dma_fence_put(&foreign);
    assert(foreign.refs == 0 && list_empty(&nv_rs_pending_waits));
    assert(gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0 && g_signal_calls == 1);

    /* 3. Concurrent close race during dma_fence_add_callback in SEMSURF_FENCE_WAIT:
     *    callback removed before firing -> returns -ENODEV and balances all refs. */
    init_semsurf_ctx(&gem, &ss);
    init_foreign_fence(&foreign, false);
    g_add_cb_mode = 2;
    assert(nv_rs_ioctl_semsurf_fence_wait(&dev, &wp, &fp) == -ENODEV);
    g_add_cb_mode = 0;
    dma_fence_put(&foreign);
    assert(foreign.refs == 0 && list_empty(&foreign.cb_list) && list_empty(&nv_rs_pending_waits));
    assert(gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);

    /* 4. Error & already-signaled paths of SEMSURF_FENCE_WAIT all balance mod_refs == 0. */
    init_semsurf_ctx(&gem, &ss);
    init_foreign_fence(&foreign, true); /* -ENOENT inline path */
    assert(nv_rs_ioctl_semsurf_fence_wait(&dev, &wp, &fp) == 0);
    dma_fence_put(&foreign);
    assert(foreign.refs == 0 && gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);

    init_foreign_fence(&foreign, false);
    g_add_cb_mode = 3; /* -EINVAL from dma_fence_add_callback */
    assert(nv_rs_ioctl_semsurf_fence_wait(&dev, &wp, &fp) == -EINVAL);
    g_add_cb_mode = 0;
    dma_fence_put(&foreign);
    assert(foreign.refs == 0 && gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);

    init_foreign_fence(&foreign, false);
    g_oom_fail = true;
    assert(nv_rs_ioctl_semsurf_fence_wait(&dev, &wp, &fp) == -ENOMEM);
    g_oom_fail = false;
    dma_fence_put(&foreign);
    assert(foreign.refs == 0 && gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);

    init_foreign_fence(&foreign, false);
    g_try_mod_fail = true;
    assert(nv_rs_ioctl_semsurf_fence_wait(&dev, &wp, &fp) == -ENODEV);
    g_try_mod_fail = false;
    dma_fence_put(&foreign);
    assert(foreign.refs == 0 && gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);

    /* 5. Concurrent signal right as nv_rs_cancel_pending_waits calls dma_fence_remove_callback. */
    init_semsurf_ctx(&gem, &ss);
    init_foreign_fence(&foreign, false);
    assert(nv_rs_ioctl_semsurf_fence_wait(&dev, &wp, &fp) == 0);
    dma_fence_put(&foreign);
    g_fire_during_remove_cb = true;
    nv_rs_gem_close_object(&gem.base, &fp);
    assert(foreign.refs == 0 && list_empty(&nv_rs_pending_waits));
    assert(gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);

    /* 6a. LEAK #2 REPRODUCER: nv_rs_prime_poll_work re-queue refused while cancel_delayed_work_sync
     * is canceling -> MUST fall back to nv_rs_semsurf_timeout_work and drop timeout_work ref! */
    u32 prime_sem[4] = { 0, 0, 0, 0 };
    struct nv_rs_kms_memory prime_mem = { .kmap_addr = prime_sem, .size = sizeof(prime_sem), .is_vidmem = false };
    struct nv_rs_gem_object pgem;
    memset(&pgem, 0, sizeof(pgem));
    pgem.base.refs = 1;
    pgem.base.handle_count = 1;
    pgem.kind = NV_RS_GEM_PRIME_FENCE_CTX;
    pgem.kms_mem = &prime_mem;
    pgem.fence_ctx_id = 2;
    INIT_LIST_HEAD(&pgem.fence_signal_list);
    assert(nv_rs_gem_open_object(&pgem.base, &fp) == 0);
    struct dma_fence *pf = nv_rs_create_prime_fence(&pgem, 5U);
    assert(!IS_ERR(pf) && g_mod_refs == 1);
    struct nv_rs_semsurf_fence *pnf = container_of(pf, struct nv_rs_semsurf_fence, base);
    pnf->timeout_work.pending = false;
    g_queue_dw_fail = true;
    nv_rs_prime_poll_work(&pnf->timeout_work.work);
    g_queue_dw_fail = false;
    assert(pf->signaled && pf->error == -ETIMEDOUT);
    dma_fence_put(pf);
    flush_workqueue(nv_rs_fence_wq);
    assert(pgem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0 && list_empty(&nv_rs_active_fences));

    /* 6b. nv_rs_create_prime_fence on already-closing ctx or failed queue falls back cleanly. */
    pgem.fence_ctx_closing = true;
    pf = nv_rs_create_prime_fence(&pgem, 5U);
    assert(!IS_ERR(pf) && pf->signaled && pf->error == -ETIMEDOUT);
    dma_fence_put(pf);
    flush_workqueue(nv_rs_fence_wq);
    assert(pgem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0 && list_empty(&nv_rs_active_fences));
    pgem.fence_ctx_closing = false;

    /* 7a. LEAK #3a: waiter fires synchronously BEFORE timeout_work is armed -> no dangling timer! */
    init_semsurf_ctx(&gem, &ss);
    g_reg_waiter_mode = 3;
    struct dma_fence *sf = nv_rs_create_semsurf_fence(&gem, 10ULL, 5000U);
    g_reg_waiter_mode = 0;
    assert(!IS_ERR(sf) && sf->signaled && g_mod_refs == 1);
    struct nv_rs_semsurf_fence *snf = container_of(sf, struct nv_rs_semsurf_fence, base);
    assert(!snf->timeout_work.pending && !snf->timeout_armed && list_empty(&nv_rs_active_fences));
    dma_fence_put(sf);
    flush_workqueue(nv_rs_fence_wq);
    assert(gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);

    /* 7b. LEAK #3b: concurrent close during semsurf_register_waiter cancels timeout & waiter! */
    init_semsurf_ctx(&gem, &ss);
    g_reg_waiter_mode = 4;
    sf = nv_rs_create_semsurf_fence(&gem, 10ULL, 5000U);
    g_reg_waiter_mode = 0;
    assert(!IS_ERR(sf) && sf->signaled && sf->error == -ETIMEDOUT && !g_waiter_live);
    dma_fence_put(sf);
    flush_workqueue(nv_rs_fence_wq);
    assert(gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);

    /* 7c. Normal unsignaled semsurf fence canceled by nv_rs_gem_close_object -> mod_refs == 0! */
    init_semsurf_ctx(&gem, &ss);
    sf = nv_rs_create_semsurf_fence(&gem, 10ULL, 5000U);
    assert(!IS_ERR(sf) && !sf->signaled && g_waiter_live && g_mod_refs == 1);
    dma_fence_put(sf); /* Caller already dropped its ref (e.g. sync_file closed). */
    nv_rs_gem_close_object(&gem.base, &fp);
    assert(!g_waiter_live && gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);

    /* 7d. semsurf_register_waiter already-signaled (1), error (-EAGAIN), deferred err, and !queued. */
    init_semsurf_ctx(&gem, &ss);
    g_reg_waiter_mode = 1;
    sf = nv_rs_create_semsurf_fence(&gem, 10ULL, 5000U);
    assert(!IS_ERR(sf) && sf->signaled);
    dma_fence_put(sf);
    flush_workqueue(nv_rs_fence_wq);
    assert(gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);

    g_reg_waiter_mode = 2;
    sf = nv_rs_create_semsurf_fence(&gem, 10ULL, 5000U);
    g_reg_waiter_mode = 0;
    assert(IS_ERR(sf) && PTR_ERR(sf) == -EAGAIN);
    flush_workqueue(nv_rs_fence_wq);
    assert(gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);

    gem.fence_signal_err = -EIO;
    sf = nv_rs_create_semsurf_fence(&gem, 10ULL, 5000U);
    assert(IS_ERR(sf) && PTR_ERR(sf) == -EIO && !g_waiter_live);
    flush_workqueue(nv_rs_fence_wq);
    assert(gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);

    g_queue_dw_fail = true;
    sf = nv_rs_create_semsurf_fence(&gem, 10ULL, 5000U);
    g_queue_dw_fail = false;
    assert(!IS_ERR(sf) && sf->signaled && sf->error == -ETIMEDOUT && !g_waiter_live);
    dma_fence_put(sf);
    flush_workqueue(nv_rs_fence_wq);
    assert(gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);

    /* 8. Stranded fence_signal_list on !queued in wait_cb_fn cleaned by nv_rs_gem_close_object! */
    init_semsurf_ctx(&gem, &ss);
    init_foreign_fence(&foreign, false);
    assert(nv_rs_ioctl_semsurf_fence_wait(&dev, &wp, &fp) == 0);
    dma_fence_put(&foreign);
    g_queue_w_fail = true;
    dma_fence_signal(&foreign); /* Enqueues wcb, queue_work fails -> stranded on fence_signal_list! */
    g_queue_w_fail = false;
    assert(!list_empty(&gem.fence_signal_list) && g_mod_refs == 1);
    nv_rs_gem_close_object(&gem.base, &fp); /* nv_rs_semsurf_drop_queued cleans up stranded wcb! */
    assert(list_empty(&gem.fence_signal_list) && foreign.refs == 0 && gem.base.refs == 1);
    assert(g_mod_refs == 0 && g_live_allocs == 0);

    /* 9. Module exit wildcard cancel (match_ctx == NULL) drains waits & fences across contexts. */
    init_semsurf_ctx(&gem, &ss);
    init_semsurf_ctx(&gem2, &ss);
    init_foreign_fence(&foreign, false);
    init_foreign_fence(&foreign2, false);
    g_lookup_gem = &gem;
    g_sync_fd_fence = &foreign;
    assert(nv_rs_ioctl_semsurf_fence_wait(&dev, &wp, &fp) == 0);
    dma_fence_put(&foreign);
    g_lookup_gem = &gem2;
    g_sync_fd_fence = &foreign2;
    assert(nv_rs_ioctl_semsurf_fence_wait(&dev, &wp, &fp) == 0);
    dma_fence_put(&foreign2);
    sf = nv_rs_create_semsurf_fence(&gem, 10ULL, 5000U);
    assert(!IS_ERR(sf));
    dma_fence_put(sf);
    assert(g_mod_refs == 3);
    assert(nv_rs_cancel_pending_waits(NULL));
    assert(nv_rs_cancel_active_fences(NULL));
    flush_workqueue(nv_rs_fence_wq);
    assert(foreign.refs == 0 && foreign2.refs == 0 && !g_waiter_live);
    assert(gem.base.refs == 1 && gem2.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);
    assert(list_empty(&nv_rs_pending_waits) && list_empty(&nv_rs_active_fences));

    /* 10. Two-handle close with stale obj->handle_count == 2: first close keeps
     *     context open & usable; second (last) close tears down exactly once. */
    init_semsurf_ctx(&gem, &ss);
    assert(nv_rs_gem_open_object(&gem.base, &fp) == 0); /* 2nd handle (e.g. PRIME import) */
    gem.base.handle_count = 2; /* DRM decrements handle_count AFTER .close returns! */
    init_foreign_fence(&foreign, false);
    g_lookup_gem = &gem;
    g_sync_fd_fence = &foreign;
    assert(nv_rs_ioctl_semsurf_fence_wait(&dev, &wp, &fp) == 0);
    dma_fence_put(&foreign);
    sf = nv_rs_create_semsurf_fence(&gem, 10ULL, 5000U);
    assert(!IS_ERR(sf) && !sf->signaled && g_waiter_live);
    dma_fence_put(sf);
    assert(g_mod_refs == 2);

    /* First close: handle_count is still 2, open_handles goes 2 -> 1. Must NOT tear down! */
    nv_rs_gem_close_object(&gem.base, &fp);
    assert(!gem.fence_ctx_closing && gem.fence_ctx_open_handles == 1);
    assert(!list_empty(&nv_rs_pending_waits) && !list_empty(&nv_rs_active_fences) && g_waiter_live);
    assert(g_mod_refs == 2);

    /* Second close (still seeing obj->handle_count == 2 as in concurrent DRM closes):
     * open_handles goes 1 -> 0 -> MUST tear down everything cleanly! */
    nv_rs_gem_close_object(&gem.base, &fp);
    assert(gem.fence_ctx_closing && gem.fence_ctx_open_handles == 0);
    assert(foreign.refs == 0 && !g_waiter_live);
    assert(list_empty(&nv_rs_pending_waits) && list_empty(&nv_rs_active_fences));
    assert(gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);

    /* 11. PRIME reimport after last-handle close reopens both SEMSURF and PRIME fence contexts. */
    assert(nv_rs_gem_open_object(&gem.base, &fp) == 0);
    assert(!gem.fence_ctx_closing && gem.fence_ctx_open_handles == 1 && gem.fence_ctx_gen == 2);
    init_foreign_fence(&foreign, false);
    g_lookup_gem = &gem;
    g_sync_fd_fence = &foreign;
    g_signal_calls = 0;
    assert(nv_rs_ioctl_semsurf_fence_wait(&dev, &wp, &fp) == 0);
    dma_fence_put(&foreign);
    assert(!list_empty(&nv_rs_pending_waits) && g_mod_refs == 1);
    dma_fence_signal(&foreign);
    flush_workqueue(nv_rs_fence_wq);
    assert(g_signal_calls == 1 && foreign.refs == 0 && g_mod_refs == 0);

    sf = nv_rs_create_semsurf_fence(&gem, 10ULL, 5000U);
    assert(!IS_ERR(sf) && !sf->signaled && g_waiter_live && g_mod_refs == 1);
    dma_fence_put(sf);
    nv_rs_gem_close_object(&gem.base, &fp);
    assert(!g_waiter_live && gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);

    /* PRIME fence context reopen after close: unmet threshold stays pending instead of -ETIMEDOUT. */
    nv_rs_gem_close_object(&pgem.base, &fp);
    assert(pgem.fence_ctx_closing && pgem.fence_ctx_open_handles == 0);
    assert(nv_rs_gem_open_object(&pgem.base, &fp) == 0);
    assert(!pgem.fence_ctx_closing && pgem.fence_ctx_open_handles == 1 && pgem.fence_ctx_gen == 2);
    prime_sem[0] = 0;
    pf = nv_rs_create_prime_fence(&pgem, 5U);
    assert(!IS_ERR(pf) && !pf->signaled && g_mod_refs == 1 && !list_empty(&nv_rs_active_fences));
    prime_sem[0] = 5;
    pnf = container_of(pf, struct nv_rs_semsurf_fence, base);
    pnf->timeout_work.pending = false;
    nv_rs_prime_poll_work(&pnf->timeout_work.work);
    assert(pf->signaled && pf->error == 0);
    dma_fence_put(pf);
    flush_workqueue(nv_rs_fence_wq);
    assert(pgem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);
    nv_rs_gem_close_object(&pgem.base, &fp);

    /* Final global invariant: exact conservation of module references across all paths. */
    assert(g_cancel_waiter_calls >= 5);
    assert(g_mod_get_calls > 0 && g_mod_get_calls == g_mod_put_calls && g_mod_refs == 0);
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "drm_refleak_test"
            subprocess.run(
                [*cc_cmd(), "-std=gnu11", "-Wall", "-Werror", "-x", "c", "-", "-o", str(exe)],
                input="\n".join([harness, funcs, cases]),
                text=True,
                check=True,
            )
            subprocess.run([str(exe)], check=True)

    def test_drm_concurrent_close_reopen_and_callback_handoff_races(self) -> None:
        source = DRM_SOURCE.read_text(encoding="utf-8")
        funcs = "\n".join(
            [
                "static bool nv_rs_cancel_active_fences(struct nv_rs_gem_object *match_ctx);",
                "static bool nv_rs_cancel_pending_waits(struct nv_rs_gem_object *match_ctx);",
                "static void nv_rs_semsurf_drop_queued(struct nv_rs_gem_object *ctx_gem);",
                extract_function(source, "static int nv_rs_gem_open_object("),
                extract_function(source, "static void nv_rs_gem_close_object("),
                extract_function(source, "static void nv_rs_fence_release_work("),
                extract_function(source, "static void nv_rs_fence_release("),
                extract_function(source, "static void nv_rs_semsurf_waiter_fired("),
                extract_function(source, "static void nv_rs_semsurf_timeout_work("),
                extract_function(source, "static bool nv_rs_cancel_active_fences("),
                extract_function(source, "static struct dma_fence *nv_rs_create_semsurf_fence("),
                extract_function(source, "static void nv_rs_semsurf_put_wcb("),
                extract_function(source, "static void nv_rs_semsurf_drop_wcb_if_queued("),
                extract_function(source, "static bool nv_rs_cancel_pending_waits("),
                extract_function(source, "static void nv_rs_semsurf_drop_wait_list("),
                extract_function(source, "static void nv_rs_semsurf_drop_queued("),
                extract_function(source, "static int nv_rs_semsurf_signal_retry("),
                extract_function(source, "static void nv_rs_semsurf_drain_pending("),
                extract_function(source, "static void nv_rs_semsurf_wait_cb_work("),
                extract_function(source, "static void nv_rs_semsurf_wait_cb_fn("),
                extract_function(source, "static int nv_rs_ioctl_semsurf_fence_wait("),
            ]
        )
        harness = r"""
#define _GNU_SOURCE
#include <assert.h>
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef uint8_t  u8;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int32_t  s32;
typedef _Atomic int atomic_t;
typedef _Atomic long long atomic64_t;
typedef pthread_mutex_t spinlock_t;
typedef struct { _Atomic int refs; } refcount_t;
struct mutex { pthread_mutex_t m; };
struct completion {
    pthread_mutex_t m;
    pthread_cond_t cv;
    bool done;
};

#define THIS_MODULE ((void *)0x1)
#define GFP_KERNEL 0
#define NV_RS_SEMSURF_FENCE_MAX_TIMEOUT_MS 5000U
#define ERR_PTR(e) ((void *)(intptr_t)(e))
#define IS_ERR(p) ((uintptr_t)(p) >= (uintptr_t)-4095L)
#define PTR_ERR(p) ((int)(intptr_t)(p))
#define msecs_to_jiffies(ms) ((unsigned long)(ms))
#define pr_err_ratelimited(...) ((void)0)
#define usleep_range(lo, hi) ((void)(lo), (void)(hi))
#define container_of(ptr, type, member) ((type *)((char *)(ptr) - offsetof(type, member)))
#define READ_ONCE(x) (*(volatile typeof(x) *)&(x))
#define WRITE_ONCE(x, v) (*(volatile typeof(x) *)&(x) = (v))
#define spin_lock_init(l) pthread_mutex_init((l), NULL)
#define spin_lock(l) pthread_mutex_lock(l)
#define spin_unlock(l) pthread_mutex_unlock(l)
#define spin_lock_irqsave(l, f) do { (f) = 0; pthread_mutex_lock(l); } while (0)
#define spin_unlock_irqrestore(l, f) do { (void)(f); pthread_mutex_unlock(l); } while (0)
#define lockdep_assert_held(mx) ((void)(mx))
#define mutex_init(mx) pthread_mutex_init(&(mx)->m, NULL)
static void (*g_on_mutex_lock)(struct mutex *mx) = NULL;
static inline void mutex_lock(struct mutex *mx) {
    if (g_on_mutex_lock)
        g_on_mutex_lock(mx);
    pthread_mutex_lock(&mx->m);
}
#define mutex_unlock(mx) pthread_mutex_unlock(&(mx)->m)
#define atomic_read(p) atomic_load(p)
#define atomic_set(p, v) atomic_store((p), (v))
#define atomic_xchg(p, nv) atomic_exchange((p), (nv))
static inline int atomic_cmpxchg(atomic_t *p, int old, int nv) {
    int exp = old;
    atomic_compare_exchange_strong(p, &exp, nv);
    return exp;
}
#define atomic64_inc_return(p) (atomic_fetch_add((p), 1) + 1)

static inline void refcount_set(refcount_t *r, int n) { atomic_store(&r->refs, n); }
static inline void refcount_inc(refcount_t *r) {
    int prev = atomic_fetch_add(&r->refs, 1);
    assert(prev > 0);
}
static inline void refcount_dec(refcount_t *r) {
    int prev = atomic_fetch_sub(&r->refs, 1);
    assert(prev > 1);
}
static inline bool refcount_dec_and_test(refcount_t *r) {
    int prev = atomic_fetch_sub(&r->refs, 1);
    assert(prev > 0);
    return prev == 1;
}

static inline void init_completion(struct completion *c) {
    pthread_mutex_init(&c->m, NULL);
    pthread_cond_init(&c->cv, NULL);
    c->done = false;
}
static inline void complete_all(struct completion *c) {
    pthread_mutex_lock(&c->m);
    c->done = true;
    pthread_cond_broadcast(&c->cv);
    pthread_mutex_unlock(&c->m);
}
static inline void wait_for_completion(struct completion *c) {
    pthread_mutex_lock(&c->m);
    while (!c->done)
        pthread_cond_wait(&c->cv, &c->m);
    pthread_mutex_unlock(&c->m);
}

struct list_head { struct list_head *next, *prev; };
#define LIST_HEAD_INIT(name) { &(name), &(name) }
#define LIST_HEAD(name) struct list_head name = LIST_HEAD_INIT(name)
static inline void INIT_LIST_HEAD(struct list_head *h) { h->next = h; h->prev = h; }
static inline bool list_empty(const struct list_head *h) { return h->next == h; }
static inline void list_add_tail(struct list_head *n, struct list_head *h) {
    n->prev = h->prev; n->next = h; h->prev->next = n; h->prev = n;
}
static inline void list_del_init(struct list_head *e) {
    e->prev->next = e->next; e->next->prev = e->prev; INIT_LIST_HEAD(e);
}
static inline void list_splice_init(struct list_head *list, struct list_head *head) {
    if (!list_empty(list)) {
        struct list_head *first = list->next;
        struct list_head *last = list->prev;
        struct list_head *at = head->next;
        first->prev = head;
        head->next = first;
        last->next = at;
        at->prev = last;
        INIT_LIST_HEAD(list);
    }
}
#define list_first_entry(h, type, member) container_of((h)->next, type, member)
#define list_entry(ptr, type, member) container_of(ptr, type, member)
#define list_for_each_entry_safe(pos, n, head, member) \
    for (pos = list_entry((head)->next, typeof(*pos), member), \
         n = list_entry(pos->member.next, typeof(*pos), member); \
         &pos->member != (head); \
         pos = n, n = list_entry(n->member.next, typeof(*n), member))

enum nv_rs_gem_kind {
    NV_RS_GEM_NVKMS = 0,
    NV_RS_GEM_DMABUF = 1,
    NV_RS_GEM_USERMEMORY = 2,
    NV_RS_GEM_FENCE_CTX = 3,
    NV_RS_GEM_PRIME_FENCE_CTX = 4,
};

struct dma_fence;
struct dma_fence_cb;
typedef void (*dma_fence_func_t)(struct dma_fence *fence, struct dma_fence_cb *cb);
struct dma_fence_ops { void (*release)(struct dma_fence *fence); };
struct dma_fence_cb {
    struct list_head node;
    dma_fence_func_t func;
};
struct dma_fence {
    const struct dma_fence_ops *ops;
    spinlock_t *lock;
    struct list_head cb_list;
    _Atomic int refs;
    int error;
    _Atomic bool signaled;
};

struct work_struct;
typedef void (*work_func_t)(struct work_struct *work);
struct work_struct {
    work_func_t func;
    bool queued;
};
struct delayed_work {
    struct work_struct work;
    bool pending;
};
struct workqueue_struct { int dummy; };
struct drm_device { void *dev_private; };
struct drm_file { int unused; };
struct nv_rs_kms_semsurf { int id; };
struct nv_rs_kms_semsurf_waiter { int id; };
struct drm_gem_object {
    _Atomic int refs;
    u32 handle_count;
};
struct nv_rs_gem_object {
    struct drm_gem_object base;
    enum nv_rs_gem_kind kind;
    struct nv_rs_kms_semsurf *semsurf;
    u64 fence_ctx_id;
    u64 fence_sem_index;
    atomic64_t fence_seqno;
    spinlock_t fence_signal_lock;
    struct list_head fence_signal_list;
    struct mutex fence_signal_mutex;
    struct mutex fence_ctx_lifecycle_lock;
    atomic_t fence_signal_err;
    unsigned int fence_ctx_open_handles;
    u64 fence_ctx_gen;
    bool fence_ctx_closing;
};
struct nv_rs_semsurf_fence {
    struct dma_fence base;
    spinlock_t lock;
    struct list_head active_link;
    struct nv_rs_gem_object *ctx_gem;
    struct nv_rs_kms_semsurf *semsurf;
    struct nv_rs_kms_semsurf_waiter *waiter;
    struct delayed_work timeout_work;
    struct work_struct release_work;
    u64 ctx_gen;
    u32 prime_thresh;
    unsigned long prime_deadline;
    bool done;
    bool timeout_armed;
};
struct nv_rs_semsurf_wait_cb {
    struct dma_fence_cb cb;
    struct list_head node;
    struct list_head pending_link;
    struct work_struct signal_work;
    struct completion handoff_done;
    struct dma_fence *in_fence;
    refcount_t refs;
    struct nv_rs_kms_semsurf *semsurf;
    struct nv_rs_gem_object *ctx_gem;
    u64 ctx_gen;
    u64 index;
    u64 post_wait_value;
    bool fired;
    bool drop_only;
};
struct drm_nvidia_semsurf_fence_wait_params {
    u32 fence_context_handle;
    s32 fd;
    u64 pre_wait_value;
    u64 post_wait_value;
};

static bool nv_rs_drm_exiting = false;
static struct workqueue_struct dummy_wq;
static struct workqueue_struct *nv_rs_fence_wq = &dummy_wq;
static spinlock_t nv_rs_active_fences_lock = PTHREAD_MUTEX_INITIALIZER;
static struct list_head nv_rs_active_fences = { &nv_rs_active_fences, &nv_rs_active_fences };
static spinlock_t nv_rs_pending_waits_lock = PTHREAD_MUTEX_INITIALIZER;
static struct list_head nv_rs_pending_waits = { &nv_rs_pending_waits, &nv_rs_pending_waits };
static pthread_mutex_t g_wq_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_fence_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_waiter_lock = PTHREAD_MUTEX_INITIALIZER;

static _Atomic int g_mod_refs = 0;
static _Atomic int g_live_allocs = 0;
static _Atomic int g_signal_calls = 0;
static _Atomic int g_flush_wq_calls = 0;
static _Atomic bool g_waiter_live = false;
static struct nv_rs_kms_semsurf_waiter g_fake_waiter = { .id = 1 };
static struct nv_rs_gem_object *g_lookup_gem = NULL;
static struct dma_fence *g_sync_fd_fence = NULL;
static struct work_struct *g_wq_items[64];
static int g_wq_count = 0;
static __thread bool tls_in_callback = false;

/* Hooks to deterministically force cross-thread interleavings. */
static void (*g_on_flush_wq)(void) = NULL;
static void (*g_on_remove_cb_miss)(struct dma_fence *f, struct dma_fence_cb *cb) = NULL;
static _Atomic bool g_force_remove_cb_miss = false;

static void nv_rs_fence_release(struct dma_fence *fence);
static const struct dma_fence_ops nv_rs_semsurf_fence_ops = {
    .release = nv_rs_fence_release,
};

static inline struct nv_rs_gem_object *to_nv_gem(struct drm_gem_object *o) {
    return (struct nv_rs_gem_object *)o;
}
static bool drm_dev_enter(struct drm_device *d, int *idx) { (void)d; *idx = 0; return true; }
static void drm_dev_exit(int idx) { (void)idx; }
static bool try_module_get(void *m) { (void)m; atomic_fetch_add(&g_mod_refs, 1); return true; }
static void module_put(void *m) {
    (void)m;
    assert(!tls_in_callback);
    int prev = atomic_fetch_sub(&g_mod_refs, 1);
    assert(prev > 0);
}
static void *kzalloc(size_t sz, int fl) {
    (void)fl;
    void *p = calloc(1, sz);
    assert(p);
    atomic_fetch_add(&g_live_allocs, 1);
    return p;
}
static void kfree(void *p) {
    if (!p) return;
    assert(!tls_in_callback);
    int prev = atomic_fetch_sub(&g_live_allocs, 1);
    assert(prev > 0);
    free(p);
}
static void drm_gem_object_get(struct drm_gem_object *o) { atomic_fetch_add(&o->refs, 1); }
static void drm_gem_object_put(struct drm_gem_object *o) {
    assert(!tls_in_callback);
    int prev = atomic_fetch_sub(&o->refs, 1);
    assert(prev > 0);
}
static struct drm_gem_object *drm_gem_object_lookup(struct drm_file *fp, u32 h) {
    (void)fp; (void)h;
    if (!g_lookup_gem) return NULL;
    drm_gem_object_get(&g_lookup_gem->base);
    return &g_lookup_gem->base;
}
static void INIT_WORK(struct work_struct *w, work_func_t fn) { w->func = fn; w->queued = false; }
static void INIT_DELAYED_WORK(struct delayed_work *dw, work_func_t fn) {
    dw->work.func = fn; dw->work.queued = false; dw->pending = false;
}
static bool queue_work(struct workqueue_struct *wq, struct work_struct *w) {
    (void)wq;
    pthread_mutex_lock(&g_wq_lock);
    if (w->queued) {
        pthread_mutex_unlock(&g_wq_lock);
        return false;
    }
    w->queued = true;
    assert(g_wq_count < 64);
    g_wq_items[g_wq_count++] = w;
    pthread_mutex_unlock(&g_wq_lock);
    return true;
}
static bool schedule_work(struct work_struct *w) { return queue_work(NULL, w); }
static bool queue_delayed_work(struct workqueue_struct *wq, struct delayed_work *dw, unsigned long d) {
    (void)wq; (void)d;
    pthread_mutex_lock(&g_wq_lock);
    if (dw->pending) {
        pthread_mutex_unlock(&g_wq_lock);
        return false;
    }
    dw->pending = true;
    pthread_mutex_unlock(&g_wq_lock);
    return true;
}
static bool schedule_delayed_work(struct delayed_work *dw, unsigned long d) {
    return queue_delayed_work(NULL, dw, d);
}
static bool cancel_delayed_work(struct delayed_work *dw) {
    bool ret;
    pthread_mutex_lock(&g_wq_lock);
    ret = dw->pending;
    dw->pending = false;
    pthread_mutex_unlock(&g_wq_lock);
    return ret;
}
static bool cancel_delayed_work_sync(struct delayed_work *dw) {
    return cancel_delayed_work(dw);
}
static void flush_workqueue(struct workqueue_struct *wq) {
    (void)wq;
    atomic_fetch_add(&g_flush_wq_calls, 1);
    if (g_on_flush_wq)
        g_on_flush_wq();
    for (;;) {
        struct work_struct *w = NULL;
        pthread_mutex_lock(&g_wq_lock);
        if (g_wq_count > 0) {
            w = g_wq_items[0];
            memmove(&g_wq_items[0], &g_wq_items[1], (size_t)(g_wq_count - 1) * sizeof(w));
            g_wq_count--;
            w->queued = false;
        }
        pthread_mutex_unlock(&g_wq_lock);
        if (!w) break;
        w->func(w);
    }
}
static bool flush_work(struct work_struct *target) {
    struct work_struct *w = NULL;
    pthread_mutex_lock(&g_wq_lock);
    for (int i = 0; i < g_wq_count; i++) {
        if (g_wq_items[i] == target) {
            w = g_wq_items[i];
            memmove(&g_wq_items[i], &g_wq_items[i + 1], (size_t)(g_wq_count - i - 1) * sizeof(w));
            g_wq_count--;
            w->queued = false;
            break;
        }
    }
    pthread_mutex_unlock(&g_wq_lock);
    if (w) {
        w->func(w);
        return true;
    }
    return false;
}

static void dma_fence_init(struct dma_fence *f, const struct dma_fence_ops *ops,
                           spinlock_t *lock, u64 ctx, u64 seqno) {
    (void)ctx; (void)seqno;
    f->ops = ops;
    f->lock = lock;
    INIT_LIST_HEAD(&f->cb_list);
    atomic_store(&f->refs, 1);
    f->error = 0;
    atomic_store(&f->signaled, false);
}
static void dma_fence_get(struct dma_fence *f) {
    int prev = atomic_fetch_add(&f->refs, 1);
    assert(prev > 0);
}
static struct dma_fence *dma_fence_get_rcu(struct dma_fence *f) {
    int cur = atomic_load(&f->refs);
    while (cur > 0) {
        if (atomic_compare_exchange_weak(&f->refs, &cur, cur + 1))
            return f;
    }
    return NULL;
}
static void dma_fence_put(struct dma_fence *f) {
    assert(!tls_in_callback);
    int prev = atomic_fetch_sub(&f->refs, 1);
    assert(prev > 0);
    if (prev == 1 && f->ops && f->ops->release)
        f->ops->release(f);
}
static void dma_fence_free(struct dma_fence *f) { kfree(f); }
static void dma_fence_set_error(struct dma_fence *f, int err) { f->error = err; }
static void dma_fence_signal(struct dma_fence *f) {
    LIST_HEAD(local);
    struct dma_fence_cb *cb, *tmp;
    pthread_mutex_lock(&g_fence_lock);
    if (atomic_load(&f->signaled)) {
        pthread_mutex_unlock(&g_fence_lock);
        return;
    }
    atomic_store(&f->signaled, true);
    list_splice_init(&f->cb_list, &local);
    pthread_mutex_unlock(&g_fence_lock);
    list_for_each_entry_safe(cb, tmp, &local, node) {
        list_del_init(&cb->node);
        tls_in_callback = true;
        cb->func(f, cb);
        tls_in_callback = false;
    }
}
static struct dma_fence *sync_file_get_fence(int fd) {
    (void)fd;
    if (!g_sync_fd_fence) return NULL;
    dma_fence_get(g_sync_fd_fence);
    return g_sync_fd_fence;
}
static int dma_fence_add_callback(struct dma_fence *f, struct dma_fence_cb *cb,
                                  dma_fence_func_t func) {
    pthread_mutex_lock(&g_fence_lock);
    if (atomic_load(&f->signaled)) {
        pthread_mutex_unlock(&g_fence_lock);
        return -ENOENT;
    }
    INIT_LIST_HEAD(&cb->node);
    cb->func = func;
    list_add_tail(&cb->node, &f->cb_list);
    pthread_mutex_unlock(&g_fence_lock);
    return 0;
}
static bool dma_fence_remove_callback(struct dma_fence *f, struct dma_fence_cb *cb) {
    if (atomic_exchange(&g_force_remove_cb_miss, false)) {
        /* Simulate dma_fence_signal on another CPU unlinking cb just before
         * remove_callback, while the callback thread hasn't run wait_cb_fn yet. */
        pthread_mutex_lock(&g_fence_lock);
        if (!list_empty(&cb->node))
            list_del_init(&cb->node);
        atomic_store(&f->signaled, true);
        pthread_mutex_unlock(&g_fence_lock);
        if (g_on_remove_cb_miss)
            g_on_remove_cb_miss(f, cb);
        return false;
    }
    pthread_mutex_lock(&g_fence_lock);
    bool removed = !list_empty(&cb->node);
    if (removed)
        list_del_init(&cb->node);
    pthread_mutex_unlock(&g_fence_lock);
    return removed;
}
static int mock_semsurf_register_waiter(struct nv_rs_kms_semsurf *ss, u64 idx, u64 wv,
                                        void (*cb)(void *), void *ctx,
                                        struct nv_rs_kms_semsurf_waiter **out_w) {
    (void)ss; (void)idx; (void)wv; (void)cb; (void)ctx;
    pthread_mutex_lock(&g_waiter_lock);
    atomic_store(&g_waiter_live, true);
    *out_w = &g_fake_waiter;
    pthread_mutex_unlock(&g_waiter_lock);
    return 0;
}
static bool mock_semsurf_cancel_waiter(struct nv_rs_kms_semsurf *ss,
                                       struct nv_rs_kms_semsurf_waiter *w) {
    bool was_live;
    (void)ss; (void)w;
    pthread_mutex_lock(&g_waiter_lock);
    was_live = atomic_exchange(&g_waiter_live, false);
    pthread_mutex_unlock(&g_waiter_lock);
    return was_live;
}
static int mock_semsurf_signal(struct nv_rs_kms_semsurf *ss, u64 idx, u64 val) {
    (void)ss; (void)idx; (void)val;
    assert(!tls_in_callback);
    atomic_fetch_add(&g_signal_calls, 1);
    return 0;
}
static struct {
    int (*semsurf_register_waiter)(struct nv_rs_kms_semsurf *, u64, u64,
                                   void (*)(void *), void *,
                                   struct nv_rs_kms_semsurf_waiter **);
    bool (*semsurf_cancel_waiter)(struct nv_rs_kms_semsurf *,
                                  struct nv_rs_kms_semsurf_waiter *);
    int (*semsurf_signal)(struct nv_rs_kms_semsurf *, u64, u64);
} nv_kms = {
    .semsurf_register_waiter = mock_semsurf_register_waiter,
    .semsurf_cancel_waiter = mock_semsurf_cancel_waiter,
    .semsurf_signal = mock_semsurf_signal,
};
"""
        cases = r"""
static void init_ctx(struct nv_rs_gem_object *gem, struct nv_rs_kms_semsurf *ss) {
    struct drm_file fp = { 0 };
    memset(gem, 0, sizeof(*gem));
    atomic_store(&gem->base.refs, 1);
    gem->base.handle_count = 1;
    gem->kind = NV_RS_GEM_FENCE_CTX;
    gem->semsurf = ss;
    gem->fence_ctx_id = 1;
    spin_lock_init(&gem->fence_signal_lock);
    INIT_LIST_HEAD(&gem->fence_signal_list);
    mutex_init(&gem->fence_signal_mutex);
    mutex_init(&gem->fence_ctx_lifecycle_lock);
    assert(nv_rs_gem_open_object(&gem->base, &fp) == 0);
}

static void init_fence(struct dma_fence *f) {
    memset(f, 0, sizeof(*f));
    INIT_LIST_HEAD(&f->cb_list);
    atomic_store(&f->refs, 1);
    atomic_store(&f->signaled, false);
}

/* Scenario A: true concurrent 2-thread close with obj->handle_count == 2. */
struct close_race_arg {
    struct nv_rs_gem_object *gem;
    pthread_barrier_t *bar;
};
static void *close_worker(void *arg) {
    struct close_race_arg *a = arg;
    struct drm_file fp = { 0 };
    pthread_barrier_wait(a->bar);
    nv_rs_gem_close_object(&a->gem->base, &fp);
    return NULL;
}

/* Scenario B: PRIME reimport (.open) racing while last .close is mid-drain. */
static struct nv_rs_gem_object *g_reopen_gem = NULL;
static pthread_mutex_t g_reopen_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_reopen_cv = PTHREAD_COND_INITIALIZER;
static bool g_close_in_drain = false;
static bool g_open_hit_lifecycle_lock = false;
static bool g_open_finished = false;
static __thread bool tls_in_reopen_worker = false;
static void on_mutex_lock_for_reopen_race(struct mutex *mx) {
    if (tls_in_reopen_worker && g_reopen_gem &&
        mx == &g_reopen_gem->fence_ctx_lifecycle_lock) {
        pthread_mutex_lock(&g_reopen_mu);
        g_open_hit_lifecycle_lock = true;
        pthread_cond_broadcast(&g_reopen_cv);
        pthread_mutex_unlock(&g_reopen_mu);
    }
}
static void on_flush_wq_for_reopen_race(void) {
    struct timespec deadline;
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_sec += 5;

    pthread_mutex_lock(&g_reopen_mu);
    g_close_in_drain = true;
    pthread_cond_broadcast(&g_reopen_cv);
    /* Wait deterministically until .open attempts fence_ctx_lifecycle_lock. */
    while (!g_open_hit_lifecycle_lock && !g_open_finished) {
        if (pthread_cond_timedwait(&g_reopen_cv, &g_reopen_mu, &deadline) == ETIMEDOUT)
            break;
    }
    /* .open MUST have hit the lock, still be blocked, and fence_ctx_closing MUST remain true! */
    assert(g_open_hit_lifecycle_lock);
    assert(!g_open_finished);
    assert(READ_ONCE(g_reopen_gem->fence_ctx_closing) == true);
    pthread_mutex_unlock(&g_reopen_mu);
}
static void *reopen_worker(void *arg) {
    struct nv_rs_gem_object *gem = arg;
    struct drm_file fp = { 0 };
    pthread_mutex_lock(&g_reopen_mu);
    while (!g_close_in_drain)
        pthread_cond_wait(&g_reopen_cv, &g_reopen_mu);
    pthread_mutex_unlock(&g_reopen_mu);
    tls_in_reopen_worker = true;
    assert(nv_rs_gem_open_object(&gem->base, &fp) == 0);
    tls_in_reopen_worker = false;
    pthread_mutex_lock(&g_reopen_mu);
    g_open_finished = true;
    pthread_cond_broadcast(&g_reopen_cv);
    pthread_mutex_unlock(&g_reopen_mu);
    return NULL;
}

/* Scenario C: fired callback racing with close handoff across two threads. */
struct delayed_cb_arg {
    struct dma_fence *f;
    struct dma_fence_cb *cb;
};
static pthread_t g_cb_thread;
static void *delayed_cb_worker(void *arg) {
    struct delayed_cb_arg *a = arg;
    /* Delay slightly so close definitely hits wait_for_completion(&wcb->handoff_done)! */
    usleep(15000);
    tls_in_callback = true;
    a->cb->func(a->f, a->cb);
    tls_in_callback = false;
    free(a);
    return NULL;
}
static void spawn_delayed_cb(struct dma_fence *f, struct dma_fence_cb *cb) {
    struct delayed_cb_arg *a = malloc(sizeof(*a));
    assert(a);
    a->f = f;
    a->cb = cb;
    assert(pthread_create(&g_cb_thread, NULL, delayed_cb_worker, a) == 0);
}

int main(void) {
    struct drm_device dev = { .dev_private = (void *)1 };
    struct drm_file fp = { 0 };
    struct nv_rs_kms_semsurf ss = { .id = 9 };
    struct nv_rs_gem_object gem;
    struct dma_fence foreign;
    struct drm_nvidia_semsurf_fence_wait_params wp = {
        .fence_context_handle = 1, .fd = 7, .pre_wait_value = 1, .post_wait_value = 2,
    };

    /* A. Concurrent 2-handle close (repeated to catch any scheduling race):
     *    obj->handle_count stays 2 for BOTH closes, yet exactly ONE close tears down. */
    for (int iter = 0; iter < 8; iter++) {
        init_ctx(&gem, &ss);
        assert(nv_rs_gem_open_object(&gem.base, &fp) == 0);
        gem.base.handle_count = 2; /* Both closes read handle_count == 2! */
        init_fence(&foreign);
        g_lookup_gem = &gem;
        g_sync_fd_fence = &foreign;
        assert(nv_rs_ioctl_semsurf_fence_wait(&dev, &wp, &fp) == 0);
        dma_fence_put(&foreign);
        struct dma_fence *sf = nv_rs_create_semsurf_fence(&gem, 10ULL, 5000U);
        assert(!IS_ERR(sf));
        dma_fence_put(sf);
        assert(atomic_load(&g_mod_refs) == 2);

        atomic_store(&g_flush_wq_calls, 0);
        pthread_barrier_t bar;
        pthread_barrier_init(&bar, NULL, 2);
        struct close_race_arg arg = { .gem = &gem, .bar = &bar };
        pthread_t t1, t2;
        assert(pthread_create(&t1, NULL, close_worker, &arg) == 0);
        assert(pthread_create(&t2, NULL, close_worker, &arg) == 0);
        pthread_join(t1, NULL);
        pthread_join(t2, NULL);
        pthread_barrier_destroy(&bar);

        /* Exactly ONE close ran teardown! */
        assert(atomic_load(&g_flush_wq_calls) == 1);
        assert(gem.fence_ctx_closing && gem.fence_ctx_open_handles == 0);
        assert(atomic_load(&foreign.refs) == 0 && !atomic_load(&g_waiter_live));
        assert(atomic_load(&gem.base.refs) == 1 && atomic_load(&g_mod_refs) == 0);
        assert(atomic_load(&g_live_allocs) == 0);
    }

    /* B. Concurrent PRIME reimport (.open) while last .close is mid-drain:
     *    .open MUST wait until close finishes draining before clearing fence_ctx_closing. */
    init_ctx(&gem, &ss);
    init_fence(&foreign);
    g_lookup_gem = &gem;
    g_sync_fd_fence = &foreign;
    assert(nv_rs_ioctl_semsurf_fence_wait(&dev, &wp, &fp) == 0);
    dma_fence_put(&foreign);
    g_reopen_gem = &gem;
    g_close_in_drain = false;
    g_open_hit_lifecycle_lock = false;
    g_open_finished = false;
    g_on_mutex_lock = on_mutex_lock_for_reopen_race;
    g_on_flush_wq = on_flush_wq_for_reopen_race;
    pthread_t topen;
    assert(pthread_create(&topen, NULL, reopen_worker, &gem) == 0);
    nv_rs_gem_close_object(&gem.base, &fp);
    pthread_join(topen, NULL);
    g_on_flush_wq = NULL;
    g_on_mutex_lock = NULL;

    /* Reopened cleanly in Generation 2 after Generation 1 completely drained! */
    assert(g_open_finished && !gem.fence_ctx_closing);
    assert(gem.fence_ctx_open_handles == 1 && gem.fence_ctx_gen == 2);
    assert(atomic_load(&foreign.refs) == 0 && atomic_load(&g_mod_refs) == 0);
    /* Verify reopened context accepts & signals a new wait cleanly. */
    init_fence(&foreign);
    g_sync_fd_fence = &foreign;
    atomic_store(&g_signal_calls, 0);
    assert(nv_rs_ioctl_semsurf_fence_wait(&dev, &wp, &fp) == 0);
    dma_fence_put(&foreign);
    dma_fence_signal(&foreign);
    flush_workqueue(nv_rs_fence_wq);
    assert(atomic_load(&g_signal_calls) == 1 && atomic_load(&g_mod_refs) == 0);
    nv_rs_gem_close_object(&gem.base, &fp);

    /* C. Fired callback racing with close handoff across two threads:
     *    dma_fence_remove_callback loses to dma_fence_signal BEFORE wait_cb_fn runs.
     *    Close MUST wait on handoff_done, drain signal_work, NOT signal semaphore,
     *    NOT drop GEM ref in callback context, and leave mod_refs == 0 upon return! */
    init_ctx(&gem, &ss);
    init_fence(&foreign);
    g_lookup_gem = &gem;
    g_sync_fd_fence = &foreign;
    atomic_store(&g_signal_calls, 0);
    assert(nv_rs_ioctl_semsurf_fence_wait(&dev, &wp, &fp) == 0);
    dma_fence_put(&foreign);
    assert(atomic_load(&g_mod_refs) == 1 && atomic_load(&gem.base.refs) == 2);

    g_on_remove_cb_miss = spawn_delayed_cb;
    atomic_store(&g_force_remove_cb_miss, true);
    nv_rs_gem_close_object(&gem.base, &fp);
    pthread_join(g_cb_thread, NULL);
    g_on_remove_cb_miss = NULL;

    assert(atomic_load(&g_signal_calls) == 0);
    assert(atomic_load(&foreign.refs) == 0 && atomic_load(&gem.base.refs) == 1);
    assert(atomic_load(&g_mod_refs) == 0 && atomic_load(&g_live_allocs) == 0);
    assert(list_empty(&nv_rs_pending_waits) && list_empty(&gem.fence_signal_list));
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "drm_concurrent_races_test"
            subprocess.run(
                [*cc_cmd(), "-std=gnu11", "-Wall", "-Werror", "-pthread", "-x", "c", "-", "-o", str(exe)],
                input="\n".join([harness, funcs, cases]),
                text=True,
                check=True,
            )
            subprocess.run([str(exe)], check=True)

    def test_semsurf_lock_decoupled_fast_path_invariants(self) -> None:
        """Verify 0x00da hot paths bypass global RM locks (NO_API_LOCK|NO_GPUS_LOCK) and drain safely on teardown."""
        root = DRM_SOURCE.parents[2]
        ffi_src = (root / "src/nvidia/kernel/modeset_ffi.rs").read_text(encoding="utf-8")
        route_src = (root / "src/nvidia/kernel/gsp_route.rs").read_text(encoding="utf-8")
        events_src = (root / "src/nvidia/kernel/ga10x_events.rs").read_text(encoding="utf-8")
        node_rs_src = (root / "src/nvidia/kernel/rmapi_node.rs").read_text(encoding="utf-8")
        node_c_src = (root / "kernel-open/nvidia/rmapi_node.c").read_text(encoding="utf-8")

        op_body = ffi_src[ffi_src.index('pub unsafe extern "C" fn nv_rs_modeset_op(') :]
        op_body = op_body[: op_body.index("\n/// Contiguous VRAM scanout")]
        self.assertLess(
            op_body.index("crate::gsp_route::fast_semsurf_control("),
            op_body.index("LockGuard::acquire()"),
            "0x00da fast_semsurf_control must execute BEFORE nv_rs_rm_api_lock",
        )
        self.assertLess(
            op_body.index("unpublish_fast_semsurf("),
            op_body.index("execute_kernel_rmapi_op("),
            "unpublish_fast_semsurf must drain in-flight pins BEFORE RM free",
        )

        post_body = events_src[events_src.index("fn post(") :]
        post_body = post_body[: post_body.index("\n// ---- GA10x ----")]
        self.assertLess(
            post_body.index("crate::gsp_route::pump_fast_semsurf_waiters(gpu);"),
            post_body.index("nv_rs_rmapi_engine_events(gpu, p)"),
            "pump_fast_semsurf_waiters must execute BEFORE nv_rs_rmapi_engine_events",
        )

        rel_body = node_rs_src[node_rs_src.index('pub unsafe extern "C" fn nv_rs_rmapi_gpu_release(') :]
        rel_body = rel_body[: rel_body.index("gpu_release_full(")]
        self.assertIn("crate::gsp_route::unpublish_fast_semsurf_gpu(gpu_id);", rel_body)

        close_body = node_rs_src[node_rs_src.index('pub unsafe extern "C" fn nv_rs_rmapi_close(') :]
        close_body = close_body[: close_body.index("crate::gsp_route::close(")]
        self.assertIn("crate::gsp_route::unpublish_fast_semsurf_client(client);", close_body)

        self.assertIn("pub(crate) fn pump_fast_semsurf_waiters(gpu: u32)", route_src)
        self.assertIn("FAST_SEMSURF_INFLIGHT", route_src)

        funcs = "\n".join(
            [
                extract_function(node_c_src, "void nv_rs_fast_semsurf_lock_acquire("),
                extract_function(node_c_src, "void nv_rs_fast_semsurf_lock_release("),
            ]
        )
        harness = r"""
#include <assert.h>
typedef struct { int depth; int acquires; int releases; } spinlock_t;
#define DEFINE_SPINLOCK(name) static spinlock_t name = { 0, 0, 0 }
static spinlock_t nv_rs_fast_semsurf_lock = { 0, 0, 0 };
static inline void spin_lock(spinlock_t *l) { assert(l->depth == 0); l->depth = 1; l->acquires++; }
static inline void spin_unlock(spinlock_t *l) { assert(l->depth == 1); l->depth = 0; l->releases++; }
"""
        cases = r"""
int main(void) {
    nv_rs_fast_semsurf_lock_acquire();
    assert(nv_rs_fast_semsurf_lock.depth == 1 && nv_rs_fast_semsurf_lock.acquires == 1);
    nv_rs_fast_semsurf_lock_release();
    assert(nv_rs_fast_semsurf_lock.depth == 0 && nv_rs_fast_semsurf_lock.releases == 1);
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "fast_semsurf_spinlock_test"
            subprocess.run(
                [*cc_cmd(), "-std=gnu11", "-Wall", "-Werror", "-x", "c", "-", "-o", str(exe)],
                input="\n".join([harness, funcs, cases]),
                text=True,
                check=True,
            )
            subprocess.run([str(exe)], check=True)


class TestLazyCtxDmaPrepareScanout(unittest.TestCase):
    def test_lazy_ctxdma_prepare_scanout_and_ida_slots_compiled_c(self) -> None:
        """Verify lazy ContextDma in kms_import_memory_fd + kms_prepare_scanout + IDA slot reuse."""
        source = MODESET_SOURCE.read_text(encoding="utf-8")
        funcs = "\n".join(
            [
                extract_function(source, "static bool kms_rm_free_confirmed("),
                extract_function(source, "static void kms_init_mem_entry_sync("),
                extract_function(source, "static void kms_destroy_mem_entry_sync("),
                extract_function(source, "static void kms_zap_mem_bar1_revokers("),
                extract_function(source, "static void kms_release_entry_rm_handles("),
                extract_function(source, "static void kms_free_memory_entry("),
                extract_function(source, "static void kms_free_memory("),
                extract_function(source, "static struct nv_rs_kms_memory *kms_import_memory_fd("),
                extract_function(source, "static int kms_prepare_scanout("),
            ]
        )
        harness = r"""
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;

#define PAGE_SIZE 4096ULL
#define PAGE_SHIFT 12
#define PAGE_ALIGN(x) (((x) + PAGE_SIZE - 1ULL) & ~(PAGE_SIZE - 1ULL))
#define GFP_KERNEL 0
#define EINVAL 22
#define ENOMEM 12
#define ENODEV 19
#define EBUSY 16
#define __iomem
#define __force
#define NV_RS_KMS_MAX_HEADS 4
#define NV_KMS_H_DEVICE 0x80001U
#define NV_KMS_H_SUBDEVICE 0x80002U
#define NV_KMS_H_CORE_CH 0x80020U
#define NV_KMS_H_WIN_CH_BASE 0x80030U
#define NV_KMS_H_FB_MEM_BASE 0x90000U
#define NV_KMS_H_FB_CTX_BASE 0xa0000U

#define container_of(ptr, type, member) \
    ((type *)((char *)(ptr) - offsetof(type, member)))
#define READ_ONCE(x) (*(const volatile __typeof__(x) *)&(x))
#define smp_load_acquire(p) __atomic_load_n((p), __ATOMIC_ACQUIRE)
#define smp_store_release(p, v) __atomic_store_n((p), (v), __ATOMIC_RELEASE)

struct list_head { struct list_head *next, *prev; };
static inline void INIT_LIST_HEAD(struct list_head *h) { h->next = h; h->prev = h; }
static inline void list_add_tail(struct list_head *n, struct list_head *h) {
    n->next = h; n->prev = h->prev; h->prev->next = n; h->prev = n;
}
static inline void list_del(struct list_head *e) {
    e->prev->next = e->next; e->next->prev = e->prev;
}
#define list_for_each_entry(pos, head, member) \
    for (pos = container_of((head)->next, __typeof__(*pos), member); \
         &pos->member != (head); \
         pos = container_of(pos->member.next, __typeof__(*pos), member))

struct page { int dummy; };
typedef struct { int64_t v; } atomic64_t;
static atomic64_t nv_rs_kms_handle_gen = { 1 };
static inline int64_t atomic64_inc_return(atomic64_t *a) { return ++a->v; }

struct mutex { int locked; int lock_count; };
static struct mutex nv_rs_kms_lock;
static inline void mutex_init(struct mutex *m) { m->locked = 0; m->lock_count = 0; }
static inline void mutex_destroy(struct mutex *m) { (void)m; }
static inline void mutex_lock(struct mutex *m) { m->locked++; m->lock_count++; }
static inline void mutex_unlock(struct mutex *m) { m->locked--; }

struct ida { uint64_t bits[1024]; };
static int live_ida_slots = 0;
static int fail_ida_alloc = 0;
static inline void ida_init(struct ida *ida) { memset(ida, 0, sizeof(*ida)); }
static inline void ida_destroy(struct ida *ida) { memset(ida, 0, sizeof(*ida)); }
static inline int ida_alloc_range(struct ida *ida, unsigned int min, unsigned int max, int gfp) {
    unsigned int s;
    (void)gfp;
    if (fail_ida_alloc) return -28;
    for (s = min; s <= max && s < 65536U; s++) {
        uint64_t mask = 1ULL << (s & 63U);
        if ((ida->bits[s >> 6] & mask) == 0ULL) {
            ida->bits[s >> 6] |= mask;
            live_ida_slots++;
            return (int)s;
        }
    }
    return -28;
}
static inline void ida_free(struct ida *ida, unsigned int id) {
    if (id < 65536U) {
        uint64_t mask = 1ULL << (id & 63U);
        if (ida->bits[id >> 6] & mask) {
            ida->bits[id >> 6] &= ~mask;
            live_ida_slots--;
        }
    }
}

static inline void *kzalloc(size_t sz, int g) { (void)g; return calloc(1, sz); }
static inline void kfree(void *p) { free(p); }
static inline void kvfree(void *p) { free(p); }
static inline void iounmap(void *p) { (void)p; }
static inline void vunmap(void *p) { (void)p; }
static inline void put_page(struct page *p) { (void)p; }

struct nv_rs_kms_gpu_caps { u32 window_channel_class; };
struct nv_rs_modeset_vram_alloc {
    u64 vram_offset; u64 bar1_phys; u64 size; u64 token;
    u8 pte_kind; u8 bar1_mappable; u8 pad[6];
};
struct nv_rs_kms_bar1_revoker {
    struct list_head link;
    void (*revoke)(struct nv_rs_kms_bar1_revoker *rev);
};
struct nv_rs_kms_memory {
    u64 handle_id; u64 size; u32 page_count;
    u8 block_linear; u8 compressible; u8 is_vidmem; u8 no_scanout;
    u64 vram_offset; u64 vram_token; u64 bar1_phys; u64 bar1_cookie;
    bool bar1_revoked; bool bar1_zap_done;
    struct mutex bar1_lock; struct mutex bar1_revoke_lock;
    struct list_head bar1_revokers;
    u32 rm_mem_handle; u32 rm_ctxdma_handle;
    struct page **pages; void *kmap_addr; u64 sysmem_pin_token; u32 refcount;
};
struct nv_rs_kms_mem_entry {
    struct list_head link;
    struct nv_rs_kms_memory mem;
    u64 export_token;
    u32 fb_slot;
    u8 scanout_vram_valid;
    u32 unconfirmed_ctxdma_handle;
    bool exported;
};
struct nv_rs_kms_device {
    u32 gpu_id; u32 h_client;
    bool rm_disp_ready; bool hw_channels_ready;
    bool win_ready[NV_RS_KMS_MAX_HEADS];
    struct nv_rs_kms_gpu_caps caps;
    struct list_head mem_list;
    u64 bar1_revoke_epoch;
    struct ida fb_slot_ida;
    struct mutex scanout_bind_lock;
};

static int live_mem_handles = 0;
static int live_ctx_handles = 0;
static int alloc_ctx_calls = 0;
static int bind_calls = 0;
static int fail_import_ctrl = 0;
static int query_rm_mem_rc = 0;
static int fail_sysmem_rc = -EINVAL;
static int fail_alloc_ctx = 0;
static int fail_bind_at = 0;
static u64 query_vram_size = 65536ULL;

static u32 kms_rm_control(u32 h_client, u32 h_object, u32 cmd, void *params, u32 size) {
    (void)h_client; (void)h_object; (void)params; (void)size;
    if (cmd == 0x00003d06U) {
        if (fail_import_ctrl) return 1;
        live_mem_handles++;
        return 0;
    }
    return 1;
}
static int nv_rs_modeset_query_rm_mem(u32 h_client, u32 h_memory,
                                      struct nv_rs_modeset_vram_alloc *out) {
    (void)h_client; (void)h_memory;
    if (query_rm_mem_rc != 0) return query_rm_mem_rc;
    out->vram_offset = 0x100000ULL;
    out->bar1_phys = 0xf0000000ULL;
    out->size = query_vram_size;
    out->pte_kind = 6;
    return 0;
}
static int nv_rs_modeset_bar1_map(u32 gpu_id, u64 off, u64 size, u64 *out_phys, u64 *out_cookie) {
    (void)gpu_id; (void)off; (void)size; (void)out_phys; (void)out_cookie;
    return -1;
}
static void nv_rs_modeset_bar1_unmap(u32 gpu_id, u64 cookie) { (void)gpu_id; (void)cookie; }
static int nv_rs_modeset_acquire_rm_sysmem_pages(u32 h_client, u32 h_mem,
                                                 struct page ***out_pages, u32 *out_cnt,
                                                 u64 *out_size, u64 *out_token) {
    (void)h_client; (void)h_mem; (void)out_pages; (void)out_cnt; (void)out_size; (void)out_token;
    return fail_sysmem_rc;
}
static void nv_rs_rmapi_os_release_kms_pages(u64 token) { (void)token; }
static u32 nv_rs_modeset_gsp_alloc_ctxdma(u32 gpu_id, u32 h_client, u32 h_device,
                                          u32 h_subdevice, u32 h_ctxdma, u32 h_memory,
                                          u32 flags, u64 offset, u64 limit) {
    (void)gpu_id; (void)h_client; (void)h_device; (void)h_subdevice;
    (void)h_ctxdma; (void)h_memory; (void)flags; (void)offset; (void)limit;
    alloc_ctx_calls++;
    if (fail_alloc_ctx) return 1;
    live_ctx_handles++;
    return 0;
}
static u32 nv_rs_modeset_gsp_bind_ctxdma(u32 gpu_id, u32 h_client, u32 h_channel, u32 h_ctxdma) {
    (void)gpu_id; (void)h_client; (void)h_channel; (void)h_ctxdma;
    bind_calls++;
    if (fail_bind_at > 0 && bind_calls == fail_bind_at) return 1;
    return 0;
}
static u32 rm_free_status_rc = 0U;
static u32 kms_rm_free_status(u32 h_root, u32 h_parent, u32 h_old) {
    (void)h_root; (void)h_parent;
    if (rm_free_status_rc == 0U || rm_free_status_rc == 0x57U) {
        if ((h_old & 0xffff0000U) == NV_KMS_H_FB_CTX_BASE) live_ctx_handles--;
        else if ((h_old & 0xffff0000U) == NV_KMS_H_FB_MEM_BASE) live_mem_handles--;
    }
    return rm_free_status_rc;
}
static void nv_rs_modeset_vram_free(u32 gpu_id, u64 token) { (void)gpu_id; (void)token; }
""" + "\n" + funcs + r"""
int run_tests(void) {
    struct nv_rs_kms_device dev;
    struct nv_rs_kms_memory *mems[320];
    struct nv_rs_kms_mem_entry *e;
    u32 first_slots[320];
    int i, rc;

    memset(&dev, 0, sizeof(dev));
    live_ida_slots = 0;
    ida_init(&dev.fb_slot_ida);
    mutex_init(&dev.scanout_bind_lock);
    dev.gpu_id = 0xb00;
    dev.h_client = 0xc1d00001U;
    dev.rm_disp_ready = true;
    dev.hw_channels_ready = true;
    dev.win_ready[0] = true;
    dev.win_ready[1] = true;
    dev.caps.window_channel_class = 0xc67eU;
    INIT_LIST_HEAD(&dev.mem_list);

    /* (a) Import 320 VRAM buffers -> 0 ContextDMA allocations, 0 channel binds */
    for (i = 0; i < 320; i++) {
        mems[i] = kms_import_memory_fd(&dev, (u32)(100 + i), 65536ULL, 1);
        if (!mems[i]) return 1;
        e = container_of(mems[i], struct nv_rs_kms_mem_entry, mem);
        if (mems[i]->rm_ctxdma_handle != 0U || mems[i]->is_vidmem != 1 ||
            e->scanout_vram_valid != 1 || e->fb_slot == 0 || e->fb_slot > 0xffffU)
            return 2;
        first_slots[i] = e->fb_slot;
    }
    if (alloc_ctx_calls != 0 || bind_calls != 0 ||
        live_ctx_handles != 0 || live_mem_handles != 320 || live_ida_slots != 320)
        return 3;

    /* (b) kms_prepare_scanout: lazy bind on 1st call, idempotent on 2nd */
    dev.scanout_bind_lock.lock_count = 0;
    rc = kms_prepare_scanout(&dev, mems[0]);
    if (rc != 0 || alloc_ctx_calls != 1 || bind_calls != 3 ||
        live_ctx_handles != 1 || mems[0]->rm_ctxdma_handle != (NV_KMS_H_FB_CTX_BASE + first_slots[0]) ||
        dev.scanout_bind_lock.lock_count != 1)
        return 4;
    rc = kms_prepare_scanout(&dev, mems[0]);
    if (rc != 0 || alloc_ctx_calls != 1 || bind_calls != 3 ||
        live_ctx_handles != 1 || dev.scanout_bind_lock.lock_count != 1)
        return 5;

    /* NULL dev/mem -> -EINVAL */
    if (kms_prepare_scanout(NULL, mems[1]) != -EINVAL) return 6;
    if (kms_prepare_scanout(&dev, NULL) != -EINVAL) return 7;

    /* alloc_ctxdma failure -> -ENOMEM, zero leaked ctx handles */
    fail_alloc_ctx = 1;
    rc = kms_prepare_scanout(&dev, mems[1]);
    fail_alloc_ctx = 0;
    if (rc != -ENOMEM || mems[1]->rm_ctxdma_handle != 0U || live_ctx_handles != 1)
        return 8;

    /* bind failure -> cleans up h_ctx and returns -ENOMEM */
    bind_calls = 0;
    fail_bind_at = 2;
    rc = kms_prepare_scanout(&dev, mems[1]);
    fail_bind_at = 0;
    if (rc != -ENOMEM || mems[1]->rm_ctxdma_handle != 0U || live_ctx_handles != 1)
        return 9;

    /* >= 0xc97e no-ops with 0 */
    dev.caps.window_channel_class = 0xc97eU;
    rc = kms_prepare_scanout(&dev, mems[2]);
    if (rc != 0 || mems[2]->rm_ctxdma_handle != 0U || live_ctx_handles != 1)
        return 10;
    dev.caps.window_channel_class = 0xc67eU;

    /* !scanout_vram_valid VRAM rejected with -EINVAL */
    query_rm_mem_rc = -1;
    {
        struct nv_rs_kms_memory *bad_vram = kms_import_memory_fd(&dev, 999, 65536ULL, 1);
        query_rm_mem_rc = 0;
        if (!bad_vram) return 11;
        e = container_of(bad_vram, struct nv_rs_kms_mem_entry, mem);
        if (e->scanout_vram_valid != 0 || bad_vram->is_vidmem != 1) return 12;
        if (kms_prepare_scanout(&dev, bad_vram) != -EINVAL) return 13;
        kms_free_memory(&dev, bad_vram);
    }

    /* !is_vidmem no-ops with 0 */
    query_rm_mem_rc = -1;
    {
        struct nv_rs_kms_memory *sysm = kms_import_memory_fd(&dev, 998, 65536ULL, 0);
        query_rm_mem_rc = 0;
        if (!sysm) return 14;
        if (kms_prepare_scanout(&dev, sysm) != 0 || sysm->rm_ctxdma_handle != 0U) return 15;
        kms_free_memory(&dev, sysm);
    }

    /* sysmem acquire -ENOMEM leaks zero IDA slots or RM handles */
    query_rm_mem_rc = -ENODEV;
    fail_sysmem_rc = -ENOMEM;
    if (kms_import_memory_fd(&dev, 997, 65536ULL, 0) != NULL) return 27;
    query_rm_mem_rc = 0;
    fail_sysmem_rc = -EINVAL;
    if (live_ida_slots != 320 || live_mem_handles != 320) return 28;

    /* (c) Free all 320 buffers -> IDA slots & RM handles return to 0, then recycle cleanly */
    for (i = 0; i < 320; i++) {
        kms_free_memory(&dev, mems[i]);
    }
    if (live_mem_handles != 0 || live_ctx_handles != 0 || live_ida_slots != 0)
        return 16;

    /* Re-import 320 buffers: slots 1..320 are recycled cleanly */
    for (i = 0; i < 320; i++) {
        mems[i] = kms_import_memory_fd(&dev, (u32)(500 + i), 65536ULL, 1);
        if (!mems[i]) return 17;
        e = container_of(mems[i], struct nv_rs_kms_mem_entry, mem);
        if (e->fb_slot != first_slots[i]) return 18;
    }
    if (live_ida_slots != 320 || live_mem_handles != 320)
        return 19;

    /* Error cleanup on import_ctrl failure / oversized extent / IDA exhaustion leaks zero slots/handles */
    fail_import_ctrl = 1;
    if (kms_import_memory_fd(&dev, 777, 65536ULL, 1) != NULL) return 20;
    fail_import_ctrl = 0;
    if (live_ida_slots != 320 || live_mem_handles != 320) return 21;

    if (kms_import_memory_fd(&dev, 778, query_vram_size + 4096ULL, 1) != NULL) return 22;
    if (live_ida_slots != 320 || live_mem_handles != 320) return 23;

    fail_ida_alloc = 1;
    if (kms_import_memory_fd(&dev, 779, 65536ULL, 1) != NULL) return 24;
    fail_ida_alloc = 0;
    if (live_ida_slots != 320 || live_mem_handles != 320) return 25;

    for (i = 0; i < 320; i++) {
        kms_free_memory(&dev, mems[i]);
    }
    if (live_mem_handles != 0 || live_ctx_handles != 0 || live_ida_slots != 0)
        return 26;

    /* (d) Failed RM free (0xffff) MUST keep the IDA slot reserved so the next import
     * never reuses a potentially live RM handle, while 0x57 (NOT_FOUND) releases it. */
    {
        struct nv_rs_kms_memory *m1 = kms_import_memory_fd(&dev, 801, 65536ULL, 1);
        struct nv_rs_kms_memory *m2, *m3;
        u32 slot1, slot2, slot3;
        if (!m1) return 29;
        slot1 = container_of(m1, struct nv_rs_kms_mem_entry, mem)->fb_slot;
        rm_free_status_rc = 0xffffU;
        kms_free_memory(&dev, m1);
        rm_free_status_rc = 0U;
        if (live_ida_slots != 1) return 30;
        m2 = kms_import_memory_fd(&dev, 802, 65536ULL, 1);
        if (!m2) return 31;
        slot2 = container_of(m2, struct nv_rs_kms_mem_entry, mem)->fb_slot;
        if (slot2 == slot1 || live_ida_slots != 2) return 32;
        rm_free_status_rc = 0x57U;
        kms_free_memory(&dev, m2);
        rm_free_status_rc = 0U;
        if (live_ida_slots != 1) return 33;
        m3 = kms_import_memory_fd(&dev, 803, 65536ULL, 1);
        if (!m3) return 34;
        slot3 = container_of(m3, struct nv_rs_kms_mem_entry, mem)->fb_slot;
        if (slot3 != slot2) return 35;
        kms_free_memory(&dev, m3);
    }

    /* (e) Unconfirmed ctxdma cleanup after bind failure:
     * 1) While ctx cleanup remains unconfirmed, retry fails and teardown keeps slot pinned.
     * 2) Once ctx cleanup is confirmed on retry, retry succeeds and final free releases slot.
     * 3) Without retry, teardown confirms ctx cleanup and releases slot when RM recovers. */
    {
        int baseline_slots = live_ida_slots;
        struct nv_rs_kms_memory *m4 = kms_import_memory_fd(&dev, 804, 65536ULL, 1);
        struct nv_rs_kms_memory *m5 = kms_import_memory_fd(&dev, 805, 65536ULL, 1);
        struct nv_rs_kms_memory *m6 = kms_import_memory_fd(&dev, 806, 65536ULL, 1);
        struct nv_rs_kms_mem_entry *e4, *e5, *e6;
        if (!m4 || !m5 || !m6) return 36;
        e4 = container_of(m4, struct nv_rs_kms_mem_entry, mem);
        e5 = container_of(m5, struct nv_rs_kms_mem_entry, mem);
        e6 = container_of(m6, struct nv_rs_kms_mem_entry, mem);

        /* Sub-case 1: bind fails + free unconfirmed -> teardown still unconfirmed -> slot stays pinned */
        bind_calls = 0; fail_bind_at = 2; rm_free_status_rc = 0xffffU;
        if (kms_prepare_scanout(&dev, m4) != -ENOMEM) return 37;
        fail_bind_at = 0;
        if (e4->unconfirmed_ctxdma_handle != (NV_KMS_H_FB_CTX_BASE + e4->fb_slot)) return 38;
        if (kms_prepare_scanout(&dev, m4) != -ENOMEM) return 39;
        kms_free_memory(&dev, m4);
        rm_free_status_rc = 0U;
        if (live_ida_slots != baseline_slots + 3) return 40; /* m4 pinned + m5 + m6 */

        /* Sub-case 2: bind fails + free unconfirmed -> RM recovers -> retry succeeds -> final free releases slot */
        bind_calls = 0; fail_bind_at = 2; rm_free_status_rc = 0xffffU;
        if (kms_prepare_scanout(&dev, m5) != -ENOMEM) return 41;
        fail_bind_at = 0; rm_free_status_rc = 0x57U;
        if (kms_prepare_scanout(&dev, m5) != 0) return 42;
        if (e5->unconfirmed_ctxdma_handle != 0U ||
            m5->rm_ctxdma_handle != (NV_KMS_H_FB_CTX_BASE + e5->fb_slot))
            return 43;
        rm_free_status_rc = 0U;
        kms_free_memory(&dev, m5);
        if (live_ida_slots != baseline_slots + 2) return 44; /* m4 pinned + m6 only */

        /* Sub-case 3: bind fails + free unconfirmed -> no retry -> RM recovers before teardown -> slot released */
        bind_calls = 0; fail_bind_at = 2; rm_free_status_rc = 0xffffU;
        if (kms_prepare_scanout(&dev, m6) != -ENOMEM) return 45;
        if (e6->unconfirmed_ctxdma_handle != (NV_KMS_H_FB_CTX_BASE + e6->fb_slot)) return 46;
        fail_bind_at = 0; rm_free_status_rc = 0U;
        kms_free_memory(&dev, m6);
        if (live_ida_slots != baseline_slots + 1) return 47; /* only m4 pinned */
    }

    ida_destroy(&dev.fb_slot_ida);
    mutex_destroy(&dev.scanout_bind_lock);
    return 0;
}
"""
        compilers = [c for c in ("gcc", "clang") if shutil.which(c)]
        self.assertTrue(compilers, "expected gcc or clang")
        for idx, compiler in enumerate(compilers):
            with tempfile.TemporaryDirectory() as tmp:
                lib_path = Path(tmp) / f"lazy_ctxdma_{idx}.so"
                subprocess.run(
                    [compiler, "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror", "-x", "c", "-", "-o", str(lib_path)],
                    input=harness,
                    text=True,
                    check=True,
                )
                lib = ctypes.CDLL(str(lib_path))
                lib.run_tests.restype = ctypes.c_int
                self.assertEqual(lib.run_tests(), 0, f"failed with {compiler}")


if __name__ == "__main__":
    unittest.main()
