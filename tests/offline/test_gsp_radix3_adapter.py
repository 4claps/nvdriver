"""Exercise actual Radix3 C adapter with mock host memory/DMA primitives."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
PRELUDE = r"""
#include <assert.h>
#include <errno.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
typedef uint8_t u8;
typedef uint64_t u64;
typedef uintptr_t dma_addr_t;
#define PAGE_SIZE (1UL << PAGE_SHIFT)
#define GFP_KERNEL 0
#define __GFP_ZERO 1
#define DMA_TO_DEVICE 0
#define DMA_MAPPING_ERROR UINTPTR_MAX
#define BUILD_BUG_ON(x) _Static_assert(!(x), "invalid page size")
#define min_t(type,a,b) ((type)(a) < (type)(b) ? (type)(a) : (type)(b))
struct device { int unused; };
struct nv_rs_pci { struct device dev; };
struct page { u8 bytes[PAGE_SIZE]; };
static int leases, allocations, mappings, calls, fail_at, published;
static int zero_pages, full_pages;
static size_t bulk_bytes, bulk_calls, scalar_writes, acquired_tables, acquired_data;
static void *radix_state;
static const char *mode;
static void check_prefix(void);
static const u8 *expected_fw;
static size_t expected_len, mapped_bytes;
static bool fail(void) {
    check_prefix();
    return ++calls == fail_at;
}
static void *alloc_zero(size_t n, size_t bytes) {
    if (fail()) return NULL;
    void *p = calloc(n, bytes);
    assert(p); ++allocations; return p;
}
static void release(void *p) { if (p) { --allocations; free(p); } }
static void *alloc_state(size_t n) {
    radix_state = alloc_zero(1,n);
    return radix_state;
}
#define kzalloc(n,f) alloc_state(n)
#define WRITE_ONCE(dst, value) (++scalar_writes, (dst) = (value))
static void *record_copy(void *dst, const void *src, size_t n) {
    ++bulk_calls; bulk_bytes += n;
    return memcpy(dst, src, n);
}
#define memcpy(dst,src,n) record_copy(dst,src,n)
#define kvcalloc(n,b,f) alloc_zero(n,b)
#define kfree(p) release(p)
#define kvfree(p) release(p)
static bool nv_rs_pci_get(struct nv_rs_pci *p) {
    (void)p; if (fail()) return false; ++leases; return true;
}
static void nv_rs_pci_put(struct nv_rs_pci *p) { (void)p; --leases; }
static bool nv_rs_pci_is_removed(struct nv_rs_pci *p) { (void)p; return false; }
static struct device *nv_rs_pci_device(struct nv_rs_pci *p) { return &p->dev; }
static struct page *alloc_page(int flags) {
    if (fail()) return NULL;
    struct page *p;
    if (flags & __GFP_ZERO) {
        ++zero_pages; p = calloc(1, sizeof(*p));
    } else {
        ++full_pages; p = malloc(sizeof(*p));
#ifndef BENCHMARK
        if (p) memset(p->bytes, 0xa5, PAGE_SIZE);
#endif
    }
    assert(p); ++allocations; return p;
}
#define __free_page(p) release(p)
#define page_address(p) ((p)->bytes)
static dma_addr_t dma_map_page(struct device *d, struct page *p, size_t off,
                               size_t n, int dir) {
    (void)d; assert(off == 0 && n == PAGE_SIZE && dir == DMA_TO_DEVICE);
    /* Check content at map time, before firmware can see the address. */
    if (expected_fw) {
        assert(mapped_bytes < expected_len);
        size_t len = min_t(size_t, PAGE_SIZE, expected_len - mapped_bytes);
        assert(!memcmp(p->bytes, expected_fw + mapped_bytes, len));
        for (size_t i = len; i < PAGE_SIZE; ++i) assert(p->bytes[i] == 0);
        mapped_bytes += len;
    }
    if (fail()) return DMA_MAPPING_ERROR;
    ++mappings; ++acquired_data; return (uintptr_t)p->bytes;
}
static bool dma_mapping_error(struct device *d, dma_addr_t a) {
    (void)d; return a == DMA_MAPPING_ERROR;
}
static void dma_unmap_page(struct device *d, dma_addr_t a, size_t n, int dir) {
    (void)d; assert(a != DMA_MAPPING_ERROR && n == PAGE_SIZE && dir == DMA_TO_DEVICE);
    --mappings;
}
static void *dma_alloc_coherent(struct device *d, size_t n, dma_addr_t *a, int f) {
    (void)d; (void)f; void *p = alloc_zero(1,n);
    if (p) { *a = (uintptr_t)p; ++acquired_tables; }
    return p;
}
static void dma_free_coherent(struct device *d, size_t n, void *p, dma_addr_t a) {
    (void)d; (void)n; assert((uintptr_t)p == a); release(p);
}
#define dma_wmb() (check_prefix(), ++published)
"""
MAIN = r"""
#undef memcpy
static void check_prefix(void) {
    if (!radix_state || strcmp(mode, "prefix")) return;
    struct nv_rs_gsp_radix3 *r = radix_state;
    size_t gsp_pages = (expected_len+4095)/4096;
    size_t lvl2 = (gsp_pages+511)/512;
    size_t lvl1 = (gsp_pages+262143)/262144;
    size_t expected_lvl2 = min_t(size_t, acquired_tables, lvl2);
    size_t expected_lvl1 = acquired_tables > lvl2 ?
        min_t(size_t, acquired_tables-lvl2, lvl1) : 0;
    assert(r->num_data == acquired_data);
    assert(r->num_lvl2 == expected_lvl2);
    assert(r->num_lvl1 == expected_lvl1);
}
static int exercise(size_t len, int injected) {
    struct nv_rs_pci pci = {0};
    u8 *fw = malloc(len);
    assert(fw);
    for (size_t i = 0; i < len; ++i) fw[i] = (u8)(i*37+11);
    calls = published = zero_pages = full_pages = 0; fail_at = injected;
    expected_fw = fw; expected_len = len; mapped_bytes = 0;
    radix_state = NULL;
    bulk_bytes = bulk_calls = scalar_writes = acquired_tables = acquired_data = 0;
    u64 dma = 123; void *handle = (void *)1;
    int rc = nv_rs_gsp_radix3_alloc(&pci, fw, len, &dma, &handle);
    radix_state = NULL;
    if (injected) {
        assert(rc < 0 && dma == 0 && handle == NULL && published == 0);
    } else {
        assert(rc == 0 && handle && published == 1);
        struct nv_rs_gsp_radix3 *r = handle;
        assert(dma == r->lvl0_dma && leases == 1);
        assert(mapped_bytes == len);
        if (!strcmp(mode, "zero")) {
            assert(zero_pages == (len % PAGE_SIZE != 0));
            assert(full_pages == len / PAGE_SIZE);
        }
        if (!strcmp(mode, "bulk")) {
            assert(scalar_writes == 0);
            assert(bulk_bytes == len);
            assert(bulk_calls == (len+PAGE_SIZE-1)/PAGE_SIZE);
        }
        assert(r->num_data == (len+PAGE_SIZE-1)/PAGE_SIZE);
        size_t gsp_pages = (len+4095)/4096;
        assert(r->num_lvl2 == (gsp_pages+511)/512);
        assert(r->num_lvl1 == (gsp_pages+262143)/262144);

        for (size_t i = 0; i < r->num_data; ++i) {
            size_t n = min_t(size_t,PAGE_SIZE,len-i*PAGE_SIZE);
            assert(!memcmp(r->data_pages[i]->bytes,fw+i*PAGE_SIZE,n));
            for (size_t j = n; j < PAGE_SIZE; ++j)
                assert(r->data_pages[i]->bytes[j] == 0);
        }
        for (size_t i = 0; i < (len+4095)/4096; ++i) {
            u64 *l1 = (u64 *)(uintptr_t)((u64 *)(uintptr_t)dma)[i>>18];
            u64 *l2 = (u64 *)(uintptr_t)l1[(i>>9)&511];
            assert(l2[i&511] == r->data_dmas[(i*4096)/PAGE_SIZE]+(i*4096)%PAGE_SIZE);
        }
        nv_rs_gsp_radix3_free(handle);
    }
    assert(leases == 0 && allocations == 0 && mappings == 0);
    expected_fw = NULL;
    free(fw);
    return calls;
}
int main(int argc, char **argv) {
    assert(argc == 2);
    mode = argv[1];
    exercise(1,0); exercise(PAGE_SIZE,0); exercise(PAGE_SIZE+1,0);
    exercise(2*1024*1024+7,0);
    /* Large planned image, failure before any data page exists. */
    exercise(72*1024*1024+7,9);

    int n = exercise(2*PAGE_SIZE+7,0);
    for (int i = 1; i <= n; ++i) exercise(2*PAGE_SIZE+7,i);
    return 0;
}
"""


class Radix3AdapterTests(unittest.TestCase):
    def run_fixture(self, mode):
        # An explicit source override lets reviewers run the identical fixture
        # against a pinned master revision or a locally mutated candidate.
        source_path = Path(os.environ.get(
            "NV_GSP_RADIX3_SOURCE", ROOT / "kernel-open/nvidia/gsp_dma_adapter.c"))
        source = source_path.read_text()
        source = source[source.index("#define NV_GSP_PAGE_SHIFT"):
                        source.index("struct nv_rs_gsp_queue {")]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "fixture.c").write_text(PRELUDE + source + MAIN)
            for shift in (12, 14, 16):
                with self.subTest(host_page_shift=shift):
                    subprocess.run([os.environ.get("CC", "cc"), "-std=c11",
                                    "-O2", f"-DPAGE_SHIFT={shift}", str(p / "fixture.c"),
                                    "-o", str(p / "fixture")], check=True)
                    subprocess.run([str(p / "fixture"), mode], check=True)

    def test_page_layout_copy_and_all_partial_failures(self):
        self.run_fixture("semantics")

    def test_bulk_copy_per_host_page(self):
        self.run_fixture("bulk")

    def test_only_partial_page_requests_zeroing(self):
        self.run_fixture("zero")

    def test_acquired_prefix_counts_at_allocation_boundaries(self):
        self.run_fixture("prefix")


if __name__ == "__main__":
    unittest.main()
