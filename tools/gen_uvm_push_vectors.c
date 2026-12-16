/*
 * C oracle for src/nvidia/src/gpu/uvm_push.rs: the methods stock nvidia-uvm 620.73.04 pushes on an Ada (AD10x)
 * copy-engine channel (CE class AMPERE_DMA_COPY_B 0xC7B5, host class AMPERE_CHANNEL_GPFIFO_A 0xC56F), its GPFIFO
 * entries, its tracking-semaphore extension and its free-GPFIFO-entry count, computed by the stock functions
 * themselves.
 *
 * Run it through tools/gen_uvm_push_vectors.py, never by hand. That driver
 * - resolves the Ada HAL from uvm_hal.c's ce_table / host_table (AMPERE_DMA_COPY_B and AMPERE_CHANNEL_GPFIFO_A with
 *   their parents, as ops_init_from_parent fills them) into uvm_ada_hal.h (one ADA_CE_* / ADA_HOST_* macro per op);
 * - extracts, verbatim, every function those ops name and the static helpers they call from uvm_turing_ce.c,
 *   uvm_ampere_ce.c, uvm_turing_host.c, uvm_ampere_host.c and uvm_hal.c, one translation unit per stock file (so
 *   uvm_turing_ce.c's and uvm_ampere_ce.c's static ce_aperture stay apart), plus update_completed_value_locked
 *   (uvm_gpu_semaphore.c) and channel_get_available_gpfifo_entries (uvm_channel.c);
 * - extracts the types, enums and push macros they need (uvm_hal_types.h, uvm_push.h, uvm_push_macros.h,
 *   uvm_pushbuffer.h, uvm_common.h, uvm_channel.h) and the static helpers of uvm_push.h and uvm_hal.h;
 * - compiles this file once as the oracle and once per translation unit with UVM_ORACLE_ENV_ONLY defined (only the
 *   stub environment below), against the class headers UVM compiles against (kernel-open/nvidia-uvm/cl*.h) and
 *   kernel-open/common/inc (nvtypes.h, nvmisc.h, nvgputypes.h, nvstatus.h);
 * - runs it and writes its stdout to src/nvidia/src/gpu/uvm_push_vectors.rs.
 *
 * No encoding logic lives here. The stubs replace the UVM objects the extracted functions touch (uvm_push_t,
 * uvm_gpu_t, uvm_parent_gpu_t, uvm_channel_t, the HAL tables, the tracking semaphore) with the fields they read, the
 * Linux bit operations with their documented semantics, and the validators that never change an encoding
 * (uvm_push_method_is_valid, uvm_gpu_address_is_peer on a GPU without peers) with their answers for these inputs.
 * The driver builds it twice. With UVM_ORACLE_DEBUG_ASSERTS every UVM_ASSERT and UVM_ASSERT_MSG is evaluated and a
 * failing one aborts, so every field-width check of HWVALUE and every alignment assertion is live: a case the stock
 * code would assert on fails the generator; that build's output is discarded. Without it the assertions are the
 * release build's (not evaluated, uvm_common.h:126-170, extracted), as in the nvidia-uvm.ko that ships, and that
 * build writes the vectors. UVM_ASSERT_MSG_RELEASE aborts in both (release assertions are on, uvm_common.c:52).
 *
 * Output: Rust source on stdout.
 */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nvtypes.h"
#include "nvmisc.h"
#include "nvgputypes.h"
#include "nvstatus.h"
#include "cla06fsubch.h"
#include "clc076.h"
#include "clc46f.h"
#include "clc56f.h"
#include "clc5b5.h"
#include "clc6b5.h"
#include "clc7b5.h"

/* ---- the Linux and UVM environment of the extracted functions ---- */

#define ORACLE_CHECK(e)                                                                                \
    do {                                                                                               \
        if (!(e)) {                                                                                    \
            fprintf(stderr, "assertion failed %s:%d: %s\n", __FILE__, __LINE__, #e);                   \
            abort();                                                                                   \
        }                                                                                              \
    } while (0)
#ifdef UVM_ORACLE_DEBUG_ASSERTS
/* A debug build (UVM_BUILD_TYPE=debug: -DDEBUG, nvidia-uvm.Kbuild:24-26; uvm_common.h:163-167) evaluates every
 * UVM_ASSERT; here a failing one aborts. The driver runs this build only to prove that every case passes every stock
 * assertion (the field-width checks of HWVALUE included) and discards its output: a debug build evaluates a method's
 * data twice (once in __NV_PUSH_1U's validity assertion, uvm_push_macros.h:147-155), which changes what an argument
 * with side effects pushes (the CE semaphore release's flush, turing_get_flush_value). */
#define UVM_ASSERT(e) ORACLE_CHECK(e)
#define UVM_ASSERT_MSG(e, fmt, ...) ORACLE_CHECK(e)
#else
/* The release build, the default UVM_BUILD_TYPE that ships (nvidia-uvm.Kbuild:20-36): UVM_ASSERT and UVM_ASSERT_MSG
 * do not evaluate their expression (uvm_common.h:126-170, extracted by the driver). The vectors come from this
 * build. */
#define no_printk(fmt, ...) do { } while (0)
#include "uvm_stock_asserts.h"
#endif
/* Release assertions stay on in release builds (uvm_release_asserts = 1, uvm_common.c:52). */
#define UVM_ASSERT_MSG_RELEASE(e, fmt, ...) ORACLE_CHECK(e)
#define UVM_ERR_PRINT(fmt, ...) fprintf(stderr, "UVM_ERR_PRINT: " fmt "\n", ##__VA_ARGS__)
#define BUILD_BUG_ON(c) ((void)sizeof(char[1 - 2 * !!(c)]))
/* include/linux/align.h, include/linux/minmax.h (same results for the operand types used), compiler.h, log2.h */
#define IS_ALIGNED(x, a) (((x) & ((typeof(x))(a) - 1)) == 0)
#define min(a, b) ((a) < (b) ? (a) : (b))
#define unlikely(x) (x)
#define is_power_of_2(n) ((n) != 0 && (((n) & ((n) - 1)) == 0))
#define container_of(ptr, type, member) ((type *)((char *)(ptr) - offsetof(type, member)))
#define BITS_PER_LONG 64
#define DECLARE_BITMAP(name, bits) unsigned long name[((bits) + BITS_PER_LONG - 1) / BITS_PER_LONG]

/* include/asm-generic/bitops: the index of the most significant set bit of a non-zero word */
static inline unsigned long __fls(unsigned long word)
{
    return BITS_PER_LONG - 1 - (unsigned long)__builtin_clzl(word);
}

static inline void __set_bit(long nr, unsigned long *addr)
{
    addr[nr / BITS_PER_LONG] |= 1UL << (nr % BITS_PER_LONG);
}

static inline int test_bit(long nr, const unsigned long *addr)
{
    return (int)((addr[nr / BITS_PER_LONG] >> (nr % BITS_PER_LONG)) & 1UL);
}

static inline int __test_and_clear_bit(long nr, unsigned long *addr)
{
    int old = test_bit(nr, addr);
    addr[nr / BITS_PER_LONG] &= ~(1UL << (nr % BITS_PER_LONG));
    return old;
}

typedef struct uvm_gpu_struct uvm_gpu_t;
typedef struct uvm_parent_gpu_struct uvm_parent_gpu_t;
typedef struct uvm_channel_struct uvm_channel_t;
typedef struct uvm_push_struct uvm_push_t;
typedef struct uvm_fault_buffer_entry_struct uvm_fault_buffer_entry_t;

/* uvm_hal_types.h, uvm_push.h (uvm_push_flag_t), uvm_push_macros.h, uvm_pushbuffer.h, uvm_common.h, uvm_channel.h:
 * written by the driver */
#include "uvm_stock_types.h"

/* The tracking semaphore as update_completed_value_locked reads it: completed_value, the semaphore's payload, and
 * the lock it asserts (never a secure semaphore: no Confidential Computing). */
typedef struct
{
    long long counter;
} atomic64_t;
#define atomic64_read(v) ((v)->counter)
#define atomic64_set(v, i) ((v)->counter = (i))
#define smp_mb__before_atomic() do { } while (0)
#define smp_mb__after_atomic() do { } while (0)
#define uvm_assert_mutex_locked(m) do { (void)(m); } while (0)
#define uvm_assert_spinlock_locked(s) do { (void)(s); } while (0)

typedef struct
{
    NvU32 payload;
} uvm_gpu_semaphore_t;

typedef struct
{
    int unused;
} uvm_mutex_t;

typedef struct
{
    int unused;
} uvm_spinlock_t;

typedef struct
{
    atomic64_t completed_value;
    uvm_gpu_semaphore_t semaphore;
    uvm_mutex_t m_lock;
    uvm_spinlock_t s_lock;
} uvm_gpu_tracking_semaphore_t;

struct uvm_channel_struct
{
    const char *name;
    NvU32 num_gpfifo_entries;
    NvU32 current_gpfifo_count;
    NvU32 cpu_put;
    NvU32 gpu_get;
    void *pool;
    uvm_gpu_tracking_semaphore_t tracking_sem;
};

struct uvm_push_struct
{
    NvU32 *begin;
    NvU32 *next;
    uvm_gpu_t *gpu;
    uvm_channel_t *channel;
    DECLARE_BITMAP(flags, UVM_PUSH_FLAG_COUNT);
};

/* The HAL ops the extracted functions call through gpu->parent->ce_hal / host_hal (uvm_hal.h's uvm_ce_hal_t and
 * uvm_host_hal_t, the members used). */
typedef struct
{
    bool (*semaphore_target_is_valid)(uvm_push_t *push, NvU64 gpu_va);
    NvU32 (*plc_mode)(void);
    NvU32 (*memcopy_copy_type)(uvm_gpu_address_t dst, uvm_gpu_address_t src);
    bool (*memcopy_is_valid)(uvm_push_t *push, uvm_gpu_address_t dst, uvm_gpu_address_t src);
    void (*memcopy_patch_src)(uvm_push_t *push, uvm_gpu_address_t *src);
    NvU32 (*phys_mode)(uvm_push_t *push, uvm_gpu_address_t dst, uvm_gpu_address_t src);
    void (*offset_out)(uvm_push_t *push, NvU64 offset);
    void (*offset_in_out)(uvm_push_t *push, NvU64 offset_in, NvU64 offset_out);
    bool (*memset_is_valid)(uvm_push_t *push, uvm_gpu_address_t dst, size_t num_elements, size_t element_size);
} uvm_ce_hal_t;

typedef struct
{
    bool (*semaphore_target_is_valid)(uvm_push_t *push, NvU64 gpu_va);
    void (*wait_for_idle)(uvm_push_t *push);
    void (*membar_sys)(uvm_push_t *push);
    void (*membar_gpu)(uvm_push_t *push);
    void (*tlb_invalidate_all)(uvm_push_t *push, uvm_gpu_phys_address_t pdb, NvU32 depth, uvm_membar_t membar);
} uvm_host_hal_t;

struct uvm_parent_gpu_struct
{
    uvm_ce_hal_t *ce_hal;
    uvm_host_hal_t *host_hal;
    struct
    {
        NvU32 ceClass;
    } rm_info;
    struct
    {
        bool enabled;
    } smc;
};

struct uvm_gpu_struct
{
    uvm_parent_gpu_t *parent;
};

/* uvm_gpu.h's uvm_fault_buffer_entry_t, the members uvm_hal_turing_cancel_faults_va reads */
struct uvm_fault_buffer_entry_struct
{
    NvU64 fault_address;
    struct
    {
        NvU32 mmu_engine_id;
    } fault_source;
};

/* Not suspended (uvm_global.h). */
static bool uvm_global_is_suspended(void)
{
    return false;
}

/* uvm_push.c's validator only checks a method against the channel's class (UVM_ASSERT only); it never changes what
 * is pushed. */
static bool uvm_push_method_is_valid(uvm_push_t *push, NvU8 subch, NvU32 method_address, NvU32 method_data)
{
    (void)push;
    (void)subch;
    (void)method_address;
    (void)method_data;
    return true;
}

static const char *uvm_gpu_name(uvm_gpu_t *gpu)
{
    (void)gpu;
    return "AD102";
}

/* uvm_gpu.c:3431-3470 for a GPU without peers, virtual peer copy mode or EGM: a physical peer aperture only. */
static bool uvm_gpu_address_is_peer(uvm_gpu_t *gpu, uvm_gpu_address_t address)
{
    (void)gpu;
    return !address.is_virtual && uvm_aperture_is_peer(address.aperture);
}

/* uvm_gpu.c:2253-2266 without builtin tests. */
static NV_STATUS uvm_gpu_get_injected_nvlink_error(uvm_gpu_t *gpu)
{
    (void)gpu;
    return NV_OK;
}

/* A CE channel (uvm_channel.h), not a P2P one. */
static bool uvm_channel_is_ce(uvm_channel_t *channel)
{
    (void)channel;
    return true;
}

static bool uvm_channel_is_p2p(uvm_channel_t *channel)
{
    (void)channel;
    return false;
}

/* The tracking semaphore helpers of uvm_gpu_semaphore.c for a non-secure semaphore taken under its spinlock. */
static bool tracking_semaphore_uses_mutex(uvm_gpu_tracking_semaphore_t *tracking_semaphore)
{
    (void)tracking_semaphore;
    return false;
}

static bool gpu_semaphore_is_secure(uvm_gpu_semaphore_t *semaphore)
{
    (void)semaphore;
    return false;
}

static void gpu_semaphore_encrypted_payload_update(uvm_channel_t *channel, uvm_gpu_semaphore_t *semaphore)
{
    (void)channel;
    (void)semaphore;
    abort();
}

static NvU32 uvm_gpu_semaphore_get_payload(uvm_gpu_semaphore_t *semaphore)
{
    return semaphore->payload;
}

#define uvm_channel_pool_assert_locked(pool) do { (void)(pool); } while (0)

/* uvm_push.h's and uvm_hal.h's static helpers (uvm_push_get_and_reset_membar_flag, uvm_push_get_size,
 * uvm_push_get_gpu, uvm_hal_membar, uvm_hal_wfi_membar, ...): written by the driver */
#include "uvm_stock_inline.h"

/* The prototypes of the extracted stock functions (their definitions' first lines): written by the driver */
#include "uvm_stock_protos.h"

#ifndef UVM_ORACLE_ENV_ONLY

/* ---- the oracle ---- */

/* The Ada HAL ops, resolved from uvm_hal.c by the driver: ADA_CE_<op> and ADA_HOST_<op>. */
#include "uvm_ada_hal.h"

/* uvm_gpu_semaphore.c's update_completed_value_locked and uvm_channel.c's channel_get_available_gpfifo_entries
 * (both static there, so compiled into this translation unit): written by the driver */
#include "uvm_stock_main.h"

/* AMPERE_DMA_COPY_B: the CE class RM reports for AD10x (rm_info.ceClass) */
#define ADA_CE_CLASS 0xC7B5

static uvm_ce_hal_t ada_ce_hal = {
    .semaphore_target_is_valid = ADA_CE_semaphore_target_is_valid,
    .plc_mode = ADA_CE_plc_mode,
    .memcopy_copy_type = ADA_CE_memcopy_copy_type,
    .memcopy_is_valid = ADA_CE_memcopy_is_valid,
    .memcopy_patch_src = ADA_CE_memcopy_patch_src,
    .phys_mode = ADA_CE_phys_mode,
    .offset_out = ADA_CE_offset_out,
    .offset_in_out = ADA_CE_offset_in_out,
    .memset_is_valid = ADA_CE_memset_is_valid,
};

static uvm_host_hal_t ada_host_hal = {
    .semaphore_target_is_valid = ADA_HOST_semaphore_target_is_valid,
    .wait_for_idle = ADA_HOST_wait_for_idle,
    .membar_sys = ADA_HOST_membar_sys,
    .membar_gpu = ADA_HOST_membar_gpu,
    .tlb_invalidate_all = ADA_HOST_tlb_invalidate_all,
};

static uvm_parent_gpu_t parent = {
    .ce_hal = &ada_ce_hal,
    .host_hal = &ada_host_hal,
    .rm_info = { .ceClass = ADA_CE_CLASS },
    .smc = { .enabled = false },
};

static uvm_gpu_t gpu = { .parent = &parent };

static uvm_channel_t channel = { .name = "oracle CE channel" };

/* UVM_MAX_PUSH_SIZE bytes, so every size assertion of the push macros is live. Words a push skips (NOP data) keep
 * FILL. */
#define FILL 0xa5a5a5a5u
static NvU32 buffer[UVM_MAX_PUSH_SIZE / 4];
static uvm_push_t push;

static void begin(unsigned flags)
{
    size_t i;

    for (i = 0; i < sizeof(buffer) / sizeof(buffer[0]); i++)
        buffer[i] = FILL;
    memset(&push, 0, sizeof(push));
    push.begin = buffer;
    push.next = buffer;
    push.gpu = &gpu;
    push.channel = &channel;
    push.flags[0] = flags;
}

static void words(void)
{
    NvU32 *p;

    printf("&[");
    for (p = push.begin; p < push.next; p++)
        printf("%s0x%08x", p == push.begin ? "" : ", ", *p);
    printf("]");
}

/* 0: virtual, 1: VID, 2: SYS */
static uvm_gpu_address_t address(unsigned kind, NvU64 a)
{
    if (kind == 0)
        return uvm_gpu_address_virtual(a);
    return uvm_gpu_address_physical(kind == 1 ? UVM_APERTURE_VID : UVM_APERTURE_SYS, a);
}

/* 1: VID, 2: SYS */
static uvm_gpu_phys_address_t phys(unsigned kind, NvU64 a)
{
    return uvm_gpu_phys_address(kind == 1 ? UVM_APERTURE_VID : UVM_APERTURE_SYS, a);
}

static const unsigned flag_sets[] = {
    0,
    1u << UVM_PUSH_FLAG_CE_NEXT_PIPELINED,
    1u << UVM_PUSH_FLAG_NEXT_MEMBAR_NONE,
    1u << UVM_PUSH_FLAG_NEXT_MEMBAR_GPU,
    (1u << UVM_PUSH_FLAG_CE_NEXT_PIPELINED) | (1u << UVM_PUSH_FLAG_NEXT_MEMBAR_GPU),
    (1u << UVM_PUSH_FLAG_NEXT_MEMBAR_NONE) | (1u << UVM_PUSH_FLAG_NEXT_MEMBAR_GPU),
};
#define N(a) (sizeof(a) / sizeof((a)[0]))

int main(void)
{
    size_t i, j, k, l, m;

    printf("// Flags: bit %d CE_NEXT_PIPELINED, bit %d NEXT_MEMBAR_NONE, bit %d NEXT_MEMBAR_GPU (uvm_push_flag_t).\n",
           UVM_PUSH_FLAG_CE_NEXT_PIPELINED, UVM_PUSH_FLAG_NEXT_MEMBAR_NONE, UVM_PUSH_FLAG_NEXT_MEMBAR_GPU);
    printf("// Address kinds: 0 virtual, 1 VID, 2 SYS. Membar: %d NONE, %d GPU, %d SYS (uvm_membar_t).\n",
           UVM_MEMBAR_NONE, UVM_MEMBAR_GPU, UVM_MEMBAR_SYS);
    printf("// Words a push skips (NOP data) hold the fill word.\n\n");
    printf("pub(super) const FILL: u32 = 0x%08x;\n", FILL);
    printf("pub(super) const MAX_PUSH_DWORDS: usize = %d;\n", UVM_MAX_PUSH_SIZE / 4);
    printf("pub(super) const CE_CLASS: u32 = 0x%x;\n\n", ADA_CE_CLASS);

    /* ce_hal->init: SET_OBJECT of the CE class */
    begin(0);
    ADA_CE_init(&push);
    printf("pub(super) const CE_INIT: &[u32] = ");
    words();
    printf(";\n\n");

    /* host_hal->init: SET_OBJECT GP100_UVM_SW on a CE channel */
    begin(0);
    ADA_HOST_init(&push);
    printf("pub(super) const HOST_INIT: &[u32] = ");
    words();
    printf(";\n\n");

    /* ce_hal->semaphore_release: (va, payload, flags, flags after, words) */
    {
        static const NvU64 vas[] = { 0x0, 0x1234, 0x1200000010ull, 0xfffffffff0ull, 0x1ffff12345670ull };
        static const NvU32 payloads[] = { 0, 1, 0xdeadbeef };
        printf("pub(super) const CE_SEMAPHORE_RELEASE: &[(u64, u32, u8, u8, &[u32])] = &[\n");
        for (i = 0; i < N(vas); i++)
            for (j = 0; j < N(payloads); j++)
                for (k = 0; k < N(flag_sets); k++) {
                    begin(flag_sets[k]);
                    ADA_CE_semaphore_release(&push, vas[i], payloads[j]);
                    printf("    (0x%llx, 0x%x, 0x%x, 0x%lx, ", (unsigned long long)vas[i], payloads[j], flag_sets[k],
                           push.flags[0]);
                    words();
                    printf("),\n");
                }
        printf("];\n\n");
    }

    /* ce_hal->offset_out, offset_in_out */
    {
        static const NvU64 offs[] = { 0x0, 0xfedcba98ull, 0x123456789abcull, 0x1ffffffffffffull };
        printf("pub(super) const OFFSET_OUT: &[(u64, &[u32])] = &[\n");
        for (i = 0; i < N(offs); i++) {
            begin(0);
            ADA_CE_offset_out(&push, offs[i]);
            printf("    (0x%llx, ", (unsigned long long)offs[i]);
            words();
            printf("),\n");
        }
        printf("];\n\n");
        printf("pub(super) const OFFSET_IN_OUT: &[(u64, u64, &[u32])] = &[\n");
        for (i = 0; i < N(offs); i++)
            for (j = 0; j < N(offs); j++) {
                begin(0);
                ADA_CE_offset_in_out(&push, offs[i], offs[j]);
                printf("    (0x%llx, 0x%llx, ", (unsigned long long)offs[i], (unsigned long long)offs[j]);
                words();
                printf("),\n");
            }
        printf("];\n\n");
    }

    /* ce_hal->memcopy: ((dst kind, dst), (src kind, src), size, flags, flags after, words) */
    {
        static const NvU64 dsts[] = { 0x5ff200000ull, 0x1234567000ull };
        static const NvU64 srcs[] = { 0x7f0012345000ull, 0x2000 };
        static const NvU64 sizes[] = { 0, 4, 0x1000, 0x200000, 0xffffffffull, 0x100000000ull, 0x200000005ull };
        printf("pub(super) const MEMCOPY: &[((u8, u64), (u8, u64), u64, u8, u8, &[u32])] = &[\n");
        for (i = 0; i < 3; i++)
            for (j = 0; j < 3; j++)
                for (k = 0; k < N(sizes); k++)
                    for (l = 0; l < N(flag_sets); l++) {
                        {
                            m = (i + j + k + l) % 2;
                            NvU64 d = dsts[m], s = srcs[m];
                            begin(flag_sets[l]);
                            ADA_CE_memcopy(&push, address(i, d), address(j, s), sizes[k]);
                            printf("    ((%zu, 0x%llx), (%zu, 0x%llx), 0x%llx, 0x%x, 0x%lx, ", i,
                                   (unsigned long long)d, j, (unsigned long long)s, (unsigned long long)sizes[k],
                                   flag_sets[l], push.flags[0]);
                            words();
                            printf("),\n");
                        }
                    }
        printf("];\n\n");
    }

    /* ce_hal->memset_1 / memset_4 / memset_8: (element size, (dst kind, dst), value, size, flags, flags after,
     * words) */
    {
        static const NvU64 dsts[] = { 0x5ff200000ull, 0x7f0012345000ull };
        static const NvU64 values[] = { 0, 0x1122334455667788ull };
        static const NvU64 sizes1[] = { 1, 0x1000, 0xffffffffull, 0x100000003ull };
        static const NvU64 sizes4[] = { 4, 0x1000, 0x3fffffffcull, 0x400000000ull, 0x40000000cull };
        static const NvU64 sizes8[] = { 8, 0x1000, 0x200000, 0x7fffffff8ull, 0x800000000ull, 0x800000018ull };
        printf("pub(super) const MEMSET: &[(u8, (u8, u64), u64, u64, u8, u8, &[u32])] = &[\n");
        for (i = 0; i < 3; i++)
            for (j = 0; j < N(dsts); j++)
                for (k = 0; k < N(values); k++)
                    for (l = (i + j + k) % 2; l < N(flag_sets); l += 2) {
                        for (m = 0; m < N(sizes1); m++) {
                            begin(flag_sets[l]);
                            ADA_CE_memset_1(&push, address(i, dsts[j]), (NvU8)values[k], sizes1[m]);
                            printf("    (1, (%zu, 0x%llx), 0x%llx, 0x%llx, 0x%x, 0x%lx, ", i,
                                   (unsigned long long)dsts[j], (unsigned long long)(NvU8)values[k],
                                   (unsigned long long)sizes1[m], flag_sets[l], push.flags[0]);
                            words();
                            printf("),\n");
                        }
                        for (m = 0; m < N(sizes4); m++) {
                            begin(flag_sets[l]);
                            ADA_CE_memset_4(&push, address(i, dsts[j]), (NvU32)values[k], sizes4[m]);
                            printf("    (4, (%zu, 0x%llx), 0x%llx, 0x%llx, 0x%x, 0x%lx, ", i,
                                   (unsigned long long)dsts[j], (unsigned long long)(NvU32)values[k],
                                   (unsigned long long)sizes4[m], flag_sets[l], push.flags[0]);
                            words();
                            printf("),\n");
                        }
                        for (m = 0; m < N(sizes8); m++) {
                            begin(flag_sets[l]);
                            ADA_CE_memset_8(&push, address(i, dsts[j]), values[k], sizes8[m]);
                            printf("    (8, (%zu, 0x%llx), 0x%llx, 0x%llx, 0x%x, 0x%lx, ", i,
                                   (unsigned long long)dsts[j], (unsigned long long)values[k],
                                   (unsigned long long)sizes8[m], flag_sets[l], push.flags[0]);
                            words();
                            printf("),\n");
                        }
                    }
        printf("];\n\n");
    }

    /* host_hal->wait_for_idle, membar_sys, membar_gpu */
    begin(0);
    ADA_HOST_wait_for_idle(&push);
    printf("pub(super) const WAIT_FOR_IDLE: &[u32] = ");
    words();
    printf(";\n");
    begin(0);
    ADA_HOST_membar_sys(&push);
    printf("pub(super) const MEMBAR_SYS: &[u32] = ");
    words();
    printf(";\n");
    begin(0);
    ADA_HOST_membar_gpu(&push);
    printf("pub(super) const MEMBAR_GPU: &[u32] = ");
    words();
    printf(";\n\n");

    /* host_hal->noop: (bytes, dwords the push advanced, the (index, word) pairs it wrote: every other word keeps
     * FILL) */
    {
        static const NvU32 sizes[] = { 0, 4, 8, 0x100, 0x8000, 0x8004, 0x8008, 0x10000, 0x1fff0 };
        printf("pub(super) const NOOP: &[(u32, u32, &[(u32, u32)])] = &[\n");
        for (i = 0; i < N(sizes); i++) {
            NvU32 *p;
            int first = 1;
            begin(0);
            ADA_HOST_noop(&push, sizes[i]);
            printf("    (0x%x, 0x%x, &[", sizes[i], (unsigned)(push.next - push.begin));
            for (p = push.begin; p < push.next; p++) {
                if (*p == FILL)
                    continue;
                printf("%s(0x%x, 0x%08x)", first ? "" : ", ", (unsigned)(p - push.begin), *p);
                first = 0;
            }
            printf("]),\n");
        }
        printf("];\n\n");
    }

    /* host_hal->semaphore_release: (va, payload, flags, flags after, words); semaphore_acquire: (va, payload,
     * words) */
    {
        static const NvU64 vas[] = { 0x0, 0x1200000010ull, 0xfffffffffcull, 0x7f00001000ull };
        static const NvU32 payloads[] = { 0, 7, 0xffffffff };
        printf("pub(super) const HOST_SEMAPHORE_RELEASE: &[(u64, u32, u8, u8, &[u32])] = &[\n");
        for (i = 0; i < N(vas); i++)
            for (j = 0; j < N(payloads); j++)
                for (k = 0; k < N(flag_sets); k++) {
                    begin(flag_sets[k]);
                    ADA_HOST_semaphore_release(&push, vas[i], payloads[j]);
                    printf("    (0x%llx, 0x%x, 0x%x, 0x%lx, ", (unsigned long long)vas[i], payloads[j], flag_sets[k],
                           push.flags[0]);
                    words();
                    printf("),\n");
                }
        printf("];\n\n");
        printf("pub(super) const HOST_SEMAPHORE_ACQUIRE: &[(u64, u32, &[u32])] = &[\n");
        for (i = 0; i < N(vas); i++)
            for (j = 0; j < N(payloads); j++) {
                begin(0);
                ADA_HOST_semaphore_acquire(&push, vas[i], payloads[j]);
                printf("    (0x%llx, 0x%x, ", (unsigned long long)vas[i], payloads[j]);
                words();
                printf("),\n");
            }
        printf("];\n\n");
    }

    /* host_hal->tlb_invalidate_all: (pdb, aperture, depth, membar, words) */
    {
        static const NvU64 pdbs[] = { 0x1000, 0x5ff200000ull, 0x123456789000ull, 0x7ffffffffff000ull };
        printf("pub(super) const TLB_INVALIDATE_ALL: &[(u64, u8, u32, u8, &[u32])] = &[\n");
        for (i = 0; i < N(pdbs); i++)
            for (j = 1; j <= 2; j++)
                for (k = 0; k < 5; k++)
                    for (l = 0; l < 3; l++) {
                        begin(0);
                        ADA_HOST_tlb_invalidate_all(&push, phys(j, pdbs[i]), k, (uvm_membar_t)l);
                        printf("    (0x%llx, %zu, %zu, %zu, ", (unsigned long long)pdbs[i], j, k, l);
                        words();
                        printf("),\n");
                    }
        printf("];\n\n");
    }

    /* host_hal->tlb_invalidate_va: (pdb, aperture, depth, base, size, page size, membar, words) */
    {
        static const NvU64 pdbs[] = { 0x5ff200000ull, 0x123456789000ull };
        static const NvU64 ranges[][3] = {
            { 0x100000, 0x1000, 0x1000 },
            { 0x7ffff000, 0x2000, 0x1000 },
            { 0x200000000ull, 0x200000, 0x200000 },
            { 0x123456000000ull, 0x400000, 0x10000 },
            { 0x7f0000000000ull, 0x10000000000ull, 0x200000 },
            { 0x0, 0x8000000000000000ull, 0x1000 },
            { 0x1000, 0x8000000000000000ull, 0x1000 },
            { 0xfffffffffffff000ull, 0x1000, 0x1000 },
        };
        printf("pub(super) const TLB_INVALIDATE_VA: &[(u64, u8, u32, u64, u64, u64, u8, &[u32])] = &[\n");
        for (i = 0; i < N(pdbs); i++)
            for (j = 1; j <= 2; j++)
                for (k = 0; k < 5; k += 3)
                    for (m = 0; m < N(ranges); m++)
                        for (l = 0; l < 3; l++) {
                            begin(0);
                            ADA_HOST_tlb_invalidate_va(&push, phys(j, pdbs[i]), k, ranges[m][0], ranges[m][1],
                                                       ranges[m][2], (uvm_membar_t)l);
                            printf("    (0x%llx, %zu, %zu, 0x%llx, 0x%llx, 0x%llx, %zu, ",
                                   (unsigned long long)pdbs[i], j, k, (unsigned long long)ranges[m][0],
                                   (unsigned long long)ranges[m][1], (unsigned long long)ranges[m][2], l);
                            words();
                            printf("),\n");
                        }
        printf("];\n\n");
    }

    /* host_hal->replay_faults: (type, words) */
    printf("pub(super) const REPLAY: &[(u8, &[u32])] = &[\n");
    for (i = UVM_FAULT_REPLAY_TYPE_START; i <= UVM_FAULT_REPLAY_TYPE_START_ACK_ALL; i++) {
        begin(0);
        ADA_HOST_replay_faults(&push, (uvm_fault_replay_type_t)i);
        printf("    (%zu, ", i);
        words();
        printf("),\n");
    }
    printf("];\n\n");

    /* host_hal->cancel_faults_global: (instance, aperture, words) */
    {
        static const NvU64 insts[] = { 0x1000, 0x5ff201000ull, 0x123456789000ull, 0xfedcba9876543000ull };
        printf("pub(super) const CANCEL_GLOBAL: &[(u64, u8, &[u32])] = &[\n");
        for (i = 0; i < N(insts); i++)
            for (j = 1; j <= 2; j++) {
                begin(0);
                ADA_HOST_cancel_faults_global(&push, phys(j, insts[i]));
                printf("    (0x%llx, %zu, ", (unsigned long long)insts[i], j);
                words();
                printf("),\n");
            }
        printf("];\n\n");
    }

    /* host_hal->cancel_faults_va: (pdb, aperture, fault address, MMU engine id, mode, words) */
    {
        static const NvU64 pdbs[] = { 0x5ff200000ull, 0x123456789000ull };
        static const NvU64 addrs[] = { 0x1000, 0x7f0012345000ull, 0xfffffffffffff000ull };
        static const NvU32 engines[] = { 0, 0x40, 0x7f };
        printf("pub(super) const CANCEL_VA: &[(u64, u8, u64, u32, u8, &[u32])] = &[\n");
        for (i = 0; i < N(pdbs); i++)
            for (j = 1; j <= 2; j++)
                for (k = 0; k < N(addrs); k++)
                    for (l = 0; l < N(engines); l++)
                        for (m = UVM_FAULT_CANCEL_VA_MODE_ALL; m <= UVM_FAULT_CANCEL_VA_MODE_WRITE_AND_ATOMIC; m++) {
                            uvm_fault_buffer_entry_t entry = { 0 };
                            entry.fault_address = addrs[k];
                            entry.fault_source.mmu_engine_id = engines[l];
                            begin(0);
                            ADA_HOST_cancel_faults_va(&push, phys(j, pdbs[i]), &entry, (uvm_fault_cancel_va_mode_t)m);
                            printf("    (0x%llx, %zu, 0x%llx, 0x%x, %zu, ", (unsigned long long)pdbs[i], j,
                                   (unsigned long long)addrs[k], engines[l], m);
                            words();
                            printf("),\n");
                        }
        printf("];\n\n");
    }

    /* host_hal->set_gpfifo_entry: (pushbuffer VA, length, sync, entry); set_gpfifo_noop */
    {
        static const NvU64 vas[] = { 0x0, 0x120000000ull, 0x1300010004ull, 0xfffffffffcull };
        static const NvU32 lengths[] = { 0, 4, 0x64, 0x7ffffc };
        printf("pub(super) const GPFIFO_ENTRY: &[(u64, u32, u8, u64)] = &[\n");
        for (i = 0; i < N(vas); i++)
            for (j = 0; j < N(lengths); j++)
                for (k = UVM_GPFIFO_SYNC_PROCEED; k <= UVM_GPFIFO_SYNC_WAIT; k++) {
                    NvU64 entry = 0;
                    ADA_HOST_set_gpfifo_entry(&entry, vas[i], lengths[j], (uvm_gpfifo_sync_t)k);
                    printf("    (0x%llx, 0x%x, %zu, 0x%llx),\n", (unsigned long long)vas[i], lengths[j], k,
                           (unsigned long long)entry);
                }
        printf("];\n");
        {
            NvU64 entry = 0;
            ADA_HOST_set_gpfifo_noop(&entry);
            printf("pub(super) const GPFIFO_NOOP: u64 = 0x%llx;\n\n", (unsigned long long)entry);
        }
    }

    /* update_completed_value_locked: (completed value before, semaphore payload, completed value after) */
    {
        static const NvU64 olds[] = { 0, 5, 0xfffffff0ull, 0x1fffffff0ull, 0x300000000ull, 0xffffffff00000010ull };
        static const NvU32 deltas[] = { 0, 1, 0x10, 0x20, 0x100000 };
        printf("pub(super) const TRACKING: &[(u64, u32, u64)] = &[\n");
        for (i = 0; i < N(olds); i++)
            for (j = 0; j < N(deltas); j++) {
                NvU64 value;
                channel.tracking_sem.completed_value.counter = (long long)olds[i];
                channel.tracking_sem.semaphore.payload = (NvU32)(olds[i] + deltas[j]);
                value = update_completed_value_locked(&channel.tracking_sem);
                printf("    (0x%llx, 0x%x, 0x%llx),\n", (unsigned long long)olds[i],
                       channel.tracking_sem.semaphore.payload, (unsigned long long)value);
            }
        printf("];\n");
        printf("pub(super) const SEMAPHORE_MAX_JUMP: u64 = 0x%llx;\n\n",
               (unsigned long long)UVM_GPU_SEMAPHORE_MAX_JUMP);
    }

    /* channel_get_available_gpfifo_entries: (entries, ongoing, cpu_put, gpu_get, available) */
    {
        static const NvU32 cases[][4] = {
            { 1024, 0, 0, 0 },    { 1024, 0, 10, 5 },  { 1024, 3, 10, 5 },  { 1024, 0, 5, 10 },
            { 1024, 0, 1023, 0 }, { 1024, 0, 0, 1 },   { 32, 0, 31, 0 },     { 32, 1, 0, 31 },
            { 4096, 7, 100, 4000 }, { 1024, 1022, 0, 0 },
        };
        printf("pub(super) const AVAILABLE_GPFIFO: &[(u32, u32, u32, u32, u32)] = &[\n");
        for (i = 0; i < N(cases); i++) {
            NvU32 available;
            channel.num_gpfifo_entries = cases[i][0];
            channel.current_gpfifo_count = cases[i][1];
            channel.cpu_put = cases[i][2];
            channel.gpu_get = cases[i][3];
            available = channel_get_available_gpfifo_entries(&channel);
            printf("    (%u, %u, %u, %u, %u),\n", cases[i][0], cases[i][1], cases[i][2], cases[i][3], available);
        }
        printf("];\n");
    }
    return 0;
}

#endif /* UVM_ORACLE_ENV_ONLY */
