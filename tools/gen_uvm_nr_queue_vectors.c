/* The C oracle of tools/gen_uvm_nr_queue_vectors.py: the stock 620.73.04 circular queue code and the client shadow
 * fault buffer's parameter types (nr_stock_extract.h, extracted verbatim by the script) compiled with the few nvport
 * stubs they need, then run. It prints Rust for src/nvidia/src/uvm/r620_nonreplay_vectors.rs:
 * - the layout of `Queue` and of the REGISTER / UNREGISTER parameters (sizeof / offsetof), the commands and limits;
 * - the CHRAM clear's fields and values and the runlist doorbell (dev_runlist.h);
 * - per case a trace of a queue initialized by circularQueueInitNonManaged_IMPL, filled by
 *   circularQueuePushNonManaged_IMPL through a context that copies like _kgmmuClientShadowBufferQueueCopyData
 *   (kern_gmmu.c:1464-1489: packet i at byte 32 * i of the buffer), as GSP-RM's copy into the client shadow buffer
 *   does (kgmmuCopyFaultPacketToClientShadowBuffer_GV100), and drained by circularQueuePopAndCopyNonManaged_IMPL as
 *   nvGpuOpsGetNonReplayableFaults does: each push's requested and accepted counts, the packets it wrote and where,
 *   the indices after it; each pop's result and the indices after it. */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef uint8_t NvU8;
typedef uint32_t NvU32;
typedef uint64_t NvU64;
typedef uint64_t NvLength;
typedef uint8_t NvBool;
typedef uint32_t NV_STATUS;
#define NV_TRUE 1
#define NV_FALSE 0
#define NV_OK 0
#define NV_ERR_INVALID_ARGUMENT 0x1f
typedef struct PORT_MEM_ALLOCATOR PORT_MEM_ALLOCATOR;
#define NV_ALIGN_BYTES(n) __attribute__((aligned(n)))
#define NV_DECLARE_ALIGNED(TYPE_VAR, ALIGN) TYPE_VAR __attribute__((aligned(ALIGN)))
#define NV_ASSERT_OR_RETURN(c, r) do { if (!(c)) return (r); } while (0)
#define NV_ASSERT_OR_RETURN_VOID(c) do { if (!(c)) return; } while (0)
#define NV_ASSERT(c) ((void)(c))
#define portMemCopy(d, dl, s, sl) memcpy((d), (s), (sl))
#define PORT_MEM_RD64(p) (*(p))
#define PORT_MEM_WR64(p, v) (*(p) = (v))
#define portAtomicMemoryFenceStore() __sync_synchronize()
#define portAtomicMemoryFenceLoad() __sync_synchronize()
#define PORT_FREE(a, p) ((void)(a), (void)(p))

#include "nr_stock_extract.h"

#define DRF_LO(drf) ((0 ? drf) % 32)
#define DRF_HI(drf) ((1 ? drf) % 32)
#define DRF_FIELD_MASK(drf) ((0xFFFFFFFFu >> (31 - DRF_HI(drf) + DRF_LO(drf))) << DRF_LO(drf))

/* the shadow buffer of one case: the packets as _kgmmuClientShadowBufferQueueCopyData addresses them */
static NvU8 g_buffer[64 * 32];
static unsigned g_writes;

static void copy_data(NvLength msgSize, NvLength opIdx, QueueContext *pCtx, void *pData, NvLength count,
                      NvBool bCopyIn)
{
    NvU8 *q = (NvU8 *)pCtx->pData + opIdx * msgSize;
    NvLength i;

    if (bCopyIn) {
        memcpy(q, pData, msgSize * count);
        for (i = 0; i < count; i++) {
            const NvU32 *w = (const NvU32 *)((const NvU8 *)pData + i * msgSize);
            int k;
            printf("    (%llu, [", (unsigned long long)(opIdx + i));
            for (k = 0; k < 8; k++)
                printf("0x%08x%s", w[k], k < 7 ? ", " : "");
            printf("]),\n");
            g_writes++;
        }
    } else {
        memcpy(pData, q, msgSize * count);
    }
}

static unsigned long long g_lcg = 0x2545F4914F6CDD1Dull;

static unsigned next(unsigned n)
{
    g_lcg = g_lcg * 6364136223846793005ull + 1442695040888963407ull;
    return (unsigned)((g_lcg >> 33) % n);
}

struct step {
    unsigned push, done, first, count;
    unsigned long long get, put;
    NvU32 popped[8];
};

static struct step g_steps[256];

/* one case: `capacity` entries, `n` steps; writes are printed as they happen, the steps after */
static void run_case(unsigned id, unsigned capacity, unsigned n)
{
    static Queue q;
    QueueContext ctx = { copy_data, g_buffer };
    unsigned s, seq = 0;

    memset(&q, 0xa5, sizeof(q));
    memset(g_buffer, 0, sizeof(g_buffer));
    circularQueueInitNonManaged_IMPL(&q, capacity, 32);
    printf("pub const QWRITES_%u: &[(u64, [u32; 8])] = &[\n", id);
    g_writes = 0;
    for (s = 0; s < n; s++) {
        struct step *st = &g_steps[s];
        memset(st, 0, sizeof(*st));
        if (next(3) != 0) {
            NvU32 packets[4 * 8];
            unsigned want = 1 + next(capacity < 4 ? capacity : 4), i, k;
            for (i = 0; i < want; i++, seq++)
                for (k = 0; k < 8; k++)
                    packets[i * 8 + k] = (id << 24) | (seq << 8) | k | (k == 7 ? 0x80000000u : 0);
            st->push = want;
            st->first = g_writes;
            st->done = (unsigned)circularQueuePushNonManaged_IMPL(&q, &ctx, packets, want);
            st->count = g_writes - st->first;
        } else {
            st->done = circularQueuePopAndCopyNonManaged_IMPL(&q, &ctx, st->popped);
        }
        st->get = q.getIdx;
        st->put = q.putIdx;
    }
    printf("];\n");
    printf("pub const QSTEPS_%u: &[QStep] = &[\n", id);
    for (s = 0; s < n; s++) {
        const struct step *st = &g_steps[s];
        int k;
        printf("    QStep { push: %u, done: %u, first: %u, count: %u, get: %llu, put: %llu, popped: [", st->push,
               st->done, st->first, st->count, st->get, st->put);
        for (k = 0; k < 8; k++)
            printf("0x%08x%s", st->popped[k], k < 7 ? ", " : "");
        printf("] },\n");
    }
    printf("];\n");
}

int main(void)
{
    static const unsigned caps[] = { 2, 3, 5, 8, 64 };
    unsigned i;
    NvU64 cap_after_init;
    Queue q;

    printf("/// A step of a queue trace: a push of `push` packets (0: a pop) that accepted `done` and wrote `count` packets\n");
    printf("/// from `first` of the case's writes, or a pop that returned `done` (1: `popped`); the indices after it.\n");
    printf("#[derive(Clone, Copy, Debug)]\npub struct QStep {\n    pub push: u32,\n    pub done: u32,\n"
           "    pub first: u32,\n    pub count: u32,\n    pub get: u64,\n    pub put: u64,\n    pub popped: [u32; 8],\n}\n\n");
    printf("pub const QUEUE_SIZEOF: usize = %zu;\n", sizeof(Queue));
    printf("/// offsetof(Queue, capacity, pAllocator, pData, msgSize, getIdx, putIdx)\n");
    printf("pub const QUEUE_OFFSETS: [usize; 6] = [%zu, %zu, %zu, %zu, %zu, %zu];\n", offsetof(Queue, capacity),
           offsetof(Queue, pAllocator), offsetof(Queue, pData), offsetof(Queue, msgSize), offsetof(Queue, getIdx),
           offsetof(Queue, putIdx));
    memset(&q, 0xa5, sizeof(q));
    circularQueueInitNonManaged_IMPL(&q, 7, 32);
    cap_after_init = q.capacity;
    printf("/// circularQueueInitNonManaged_IMPL(q, 7, 32): capacity, pAllocator, pData, msgSize, getIdx, putIdx\n");
    printf("pub const QUEUE_INIT_7: [u64; 6] = [%llu, %llu, %llu, %llu, %llu, %llu];\n",
           (unsigned long long)cap_after_init, (unsigned long long)(uintptr_t)q.pAllocator,
           (unsigned long long)(uintptr_t)q.pData, (unsigned long long)q.msgSize, (unsigned long long)q.getIdx,
           (unsigned long long)q.putIdx);
    printf("pub const REGISTER_CMD: u32 = 0x%x;\n", NV2080_CTRL_CMD_INTERNAL_GMMU_REGISTER_CLIENT_SHADOW_FAULT_BUFFER);
    printf("pub const UNREGISTER_CMD: u32 = 0x%x;\n",
           NV2080_CTRL_CMD_INTERNAL_GMMU_UNREGISTER_CLIENT_SHADOW_FAULT_BUFFER);
    printf("pub const MAX_PAGES: u32 = %u;\n", NV2080_CTRL_INTERNAL_GMMU_CLIENT_SHADOW_FAULT_BUFFER_MAX_PAGES);
    printf("pub const NON_REPLAYABLE: u32 = %u;\n", NV2080_CTRL_FAULT_BUFFER_NON_REPLAYABLE);
    printf("pub const REGISTER_SIZEOF: usize = %zu;\n",
           sizeof(NV2080_CTRL_INTERNAL_GMMU_REGISTER_CLIENT_SHADOW_FAULT_BUFFER_PARAMS));
    printf("/// offsetof: queue address, buffer size, metadata size, page array, type, shared memory address\n");
    printf("pub const REGISTER_OFFSETS: [usize; 6] = [%zu, %zu, %zu, %zu, %zu, %zu];\n",
           offsetof(NV2080_CTRL_INTERNAL_GMMU_REGISTER_CLIENT_SHADOW_FAULT_BUFFER_PARAMS,
                    shadowFaultBufferQueuePhysAddr),
           offsetof(NV2080_CTRL_INTERNAL_GMMU_REGISTER_CLIENT_SHADOW_FAULT_BUFFER_PARAMS, shadowFaultBufferSize),
           offsetof(NV2080_CTRL_INTERNAL_GMMU_REGISTER_CLIENT_SHADOW_FAULT_BUFFER_PARAMS,
                    shadowFaultBufferMetadataSize),
           offsetof(NV2080_CTRL_INTERNAL_GMMU_REGISTER_CLIENT_SHADOW_FAULT_BUFFER_PARAMS, shadowFaultBufferPteArray),
           offsetof(NV2080_CTRL_INTERNAL_GMMU_REGISTER_CLIENT_SHADOW_FAULT_BUFFER_PARAMS, shadowFaultBufferType),
           offsetof(NV2080_CTRL_INTERNAL_GMMU_REGISTER_CLIENT_SHADOW_FAULT_BUFFER_PARAMS,
                    faultBufferSharedMemoryPhysAddr));
    printf("pub const UNREGISTER_SIZEOF: usize = %zu;\n",
           sizeof(NV2080_CTRL_INTERNAL_GMMU_UNREGISTER_CLIENT_SHADOW_FAULT_BUFFER_PARAMS));
    printf("/// NV_CHRAM_CHANNEL(9)\n");
    printf("pub const CHRAM_CHANNEL_9: u32 = 0x%x;\n", NV_CHRAM_CHANNEL(9));
    printf("pub const PBDMA_FAULTED_MASK: u32 = 0x%x;\n", DRF_FIELD_MASK(NV_CHRAM_CHANNEL_PBDMA_FAULTED));
    printf("pub const PBDMA_FAULTED_TRUE: u32 = 0x%x;\n", NV_CHRAM_CHANNEL_PBDMA_FAULTED_TRUE);
    printf("pub const ENG_FAULTED_MASK: u32 = 0x%x;\n", DRF_FIELD_MASK(NV_CHRAM_CHANNEL_ENG_FAULTED));
    printf("pub const ENG_FAULTED_TRUE: u32 = 0x%x;\n", NV_CHRAM_CHANNEL_ENG_FAULTED_TRUE);
    printf("pub const RESET_PBDMA_FAULTED: u32 = 0x%x;\n", NV_CHRAM_CHANNEL_UPDATE_RESET_PBDMA_FAULTED);
    printf("pub const RESET_ENG_FAULTED: u32 = 0x%x;\n", NV_CHRAM_CHANNEL_UPDATE_RESET_ENG_FAULTED);
    printf("pub const RUNLIST_INTERNAL_DOORBELL: u32 = 0x%x;\n", NV_RUNLIST_INTERNAL_DOORBELL);
    printf("pub const DOORBELL_CHID_MASK: u32 = 0x%x;\n\n", DRF_FIELD_MASK(NV_RUNLIST_INTERNAL_DOORBELL_CHID));
    for (i = 0; i < sizeof(caps) / sizeof(caps[0]); i++)
        run_case(i, caps[i], caps[i] < 8 ? 60 : 120);
    printf("/// (capacity, writes, steps) of every case\n");
    printf("pub const QCASES: &[(u32, &[(u64, [u32; 8])], &[QStep])] = &[\n");
    for (i = 0; i < sizeof(caps) / sizeof(caps[0]); i++)
        printf("    (%u, QWRITES_%u, QSTEPS_%u),\n", caps[i], i, i);
    printf("];\n");
    return 0;
}
