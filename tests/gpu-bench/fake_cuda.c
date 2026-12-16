#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    DEVICE, HOST, STREAM, PENDING, H2D_QUEUED, D2H_QUEUED,
    DEVICE_AT_HOST_ALLOC, UNSAFE_RELEASE, CONTEXT, COUNTER_COUNT
};
static unsigned counters[COUNTER_COUNT];
static int fault;
static int host_copy_synchronized;
static unsigned d2d_calls, h2d_calls, d2h_calls;
static uint64_t device_reset_pending;
static void *device_live[2];
static void *host_live;

struct copy {
    void *dst;
    const void *src;
    size_t size;
};
static struct copy pending[16];

void fake_reset(int selected_fault)
{
    for (size_t i = 0; i < sizeof device_live / sizeof device_live[0]; i++) {
        free(device_live[i]);
        device_live[i] = NULL;
    }
    free(host_live);
    host_live = NULL;
    memset(counters, 0, sizeof counters);
    host_copy_synchronized = 0;
    d2d_calls = h2d_calls = d2h_calls = 0;
    device_reset_pending = 0;
    fault = selected_fault;
}

unsigned fake_count(int index)
{
    return counters[index];
}

int cuInit(unsigned flags)
{
    return flags ? 2 : 0;
}

int cuDeviceGet(int *device, int ordinal)
{
    *device = ordinal;
    return ordinal ? 2 : 0;
}

int cuCtxCreate_v2(void **context, unsigned flags, int device)
{
    if (flags || device || counters[CONTEXT])
        return 2;
    *context = &counters[CONTEXT];
    counters[CONTEXT]++;
    return 0;
}

int cuCtxDestroy_v2(void *context)
{
    if (context != &counters[CONTEXT] || !counters[CONTEXT] || fault == 7)
        return 2;
    counters[CONTEXT]--;
    return 0;
}

int cuMemAlloc_v2(uint64_t *address, size_t size)
{
    if ((fault == 1 && counters[DEVICE] == 1) || fault == 8)
        return 2;
    for (size_t i = 0; i < sizeof device_live / sizeof device_live[0]; i++) {
        if (device_live[i])
            continue;
        device_live[i] = malloc(size);
        if (!device_live[i])
            return 2;
        *address = (uintptr_t)device_live[i];
        counters[DEVICE]++;
        return 0;
    }
    return 2;
}

int cuMemFree_v2(uint64_t address)
{
    if (counters[PENDING] || address == device_reset_pending) {
        counters[UNSAFE_RELEASE]++;
        return 9;
    }
    for (size_t i = 0; i < sizeof device_live / sizeof device_live[0]; i++) {
        if (device_live[i] && (uintptr_t)device_live[i] == address) {
            free(device_live[i]);
            device_live[i] = NULL;
            counters[DEVICE]--;
            return 0;
        }
    }
    return 2;
}

int cuMemAllocHost_v2(void **address, size_t size)
{
    if (fault == 2 || host_live)
        return 2;
    host_live = malloc(size);
    if (!host_live)
        return 2;
    *address = host_live;
    counters[DEVICE_AT_HOST_ALLOC] = counters[DEVICE];
    counters[HOST]++;
    return 0;
}

int cuMemFreeHost(void *address)
{
    if (counters[PENDING]) {
        counters[UNSAFE_RELEASE]++;
        return 9;
    }
    if (!host_live || address != host_live)
        return 2;
    free(address);
    host_live = NULL;
    counters[HOST]--;
    return 0;
}

int cuMemsetD32_v2(uint64_t address, uint32_t value, size_t count)
{
    if ((fault == 10 && host_live) || (fault == 11 && counters[DEVICE] == 1)
        || (fault == 12 && counters[DEVICE] == 2)
        || (fault == 22 && counters[DEVICE] == 2 && d2d_calls == 3)) {
        device_reset_pending = address;
        return 0;
    }
    uint32_t *words = (void *)(uintptr_t)address;
    for (size_t i = 0; i < count; i++)
        words[i] = value;
    return 0;
}

static int drain_pending(void)
{
    if (fault == 5 && counters[PENDING])
        return 9;
    for (unsigned i = 0; i < counters[PENDING]; i++)
        memcpy(pending[i].dst, pending[i].src, pending[i].size);
    counters[PENDING] = 0;
    return 0;
}

int cuCtxSynchronize(void)
{
    if ((fault == 9 && host_copy_synchronized) || device_reset_pending)
        return 9;
    if (host_live)
        host_copy_synchronized = 1;
    return drain_pending();
}

int cuMemcpyDtoD_v2(uint64_t dst, uint64_t src, size_t size)
{
    d2d_calls++;
    if (fault != 3 && !(fault == 13 && d2d_calls > 3)) {
        memcpy((void *)(uintptr_t)dst, (const void *)(uintptr_t)src, size);
        if (fault == 16)
            ((unsigned char *)(uintptr_t)dst)[size / 2] ^= 1;
    }
    return 0;
}

int cuMemcpyHtoD_v2(uint64_t dst, const void *src, size_t size)
{
    if (host_live && src == host_live) {
        host_copy_synchronized = 0;
        h2d_calls++;
        if (fault == 14 && h2d_calls > 2)
            return 0;
    }
    memcpy((void *)(uintptr_t)dst, src, size);
    if (fault == 17)
        ((unsigned char *)(uintptr_t)dst)[size / 2] ^= 1;
    return 0;
}

int cuMemcpyDtoH_v2(void *dst, uint64_t src, size_t size)
{
    if (host_live && dst == host_live) {
        host_copy_synchronized = 0;
        d2h_calls++;
        if (fault == 15 && d2h_calls > 2)
            return 0;
    } else if (fault == 21) {
        return 0;
    }
    if (fault != 6) {
        memcpy(dst, (const void *)(uintptr_t)src, size);
        if (fault == 18 && host_live && dst == host_live)
            ((unsigned char *)dst)[size / 2] ^= 1;
    }
    return 0;
}

int cuStreamCreate(void **stream, unsigned flags)
{
    if (flags != 1)
        return 2;
    counters[STREAM]++;
    *stream = pending;
    return 0;
}

int cuStreamDestroy_v2(void *stream)
{
    if (counters[PENDING]) {
        counters[UNSAFE_RELEASE]++;
        return 9;
    }
    if (stream != pending)
        return 2;
    counters[STREAM]--;
    return 0;
}

int cuStreamSynchronize(void *stream)
{
    if (stream != pending)
        return 2;
    return drain_pending();
}

static int enqueue(void *stream, void *dst, const void *src, size_t size)
{
    if (stream != pending || counters[PENDING] == sizeof pending / sizeof pending[0])
        return 2;
    pending[counters[PENDING]++] = (struct copy){dst, src, size};
    return 0;
}

int cuMemcpyHtoDAsync_v2(uint64_t dst, const void *src, size_t size, void *stream)
{
    counters[H2D_QUEUED]++;
    if (fault == 4 && counters[H2D_QUEUED] == 2)
        return 2;
    if (fault == 19 && counters[H2D_QUEUED] > 2)
        return 0;
    return enqueue(stream, (void *)(uintptr_t)dst, src, size);
}

int cuMemcpyDtoHAsync_v2(void *dst, uint64_t src, size_t size, void *stream)
{
    counters[D2H_QUEUED]++;
    if (fault == 20 && counters[D2H_QUEUED] > 2)
        return 0;
    return enqueue(stream, dst, (const void *)(uintptr_t)src, size);
}
