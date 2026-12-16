/*
 * C oracle for nv_rs_core::uvm::managed::prefetch_compute: the pages stock nvidia-uvm 620.73.04 prefetches for a fault
 * batch, computed by the stock functions themselves (uvm_perf_prefetch_compute_ats -> init_bitmap_tree_from_region ->
 * compute_prefetch_mask -> compute_prefetch_region over the bitmap tree, uvm_perf_prefetch.c).
 *
 * Run it through tools/gen_uvm_prefetch_vectors.py, never by hand. That driver extracts the stock types, macros and
 * functions verbatim into prefetch_stock_extract.h and compiles this file against it.
 *
 * Everything below the stubs only sets up inputs and prints what the stock code produced; no prefetch logic lives
 * here. The stubs are the Linux bitmap library calls the extracted page-mask helpers make, the kernel's ilog2 /
 * roundup_pow_of_two / min, and the module tunables at their defaults (uvm_perf_prefetch_enable=1; the threshold is
 * varied per case, default 51). UVM_ASSERT aborts, so the stock asserts are live.
 *
 * Output: Rust source for src/nvidia/src/uvm/prefetch_vectors.rs on stdout.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- stubs for the kernel environment of the extracted code ---- */

typedef uint8_t NvU8;
typedef uint16_t NvU16;
typedef uint32_t NvU32;
typedef uint64_t NvU64;
typedef int8_t s8;
#define NV_U8_MAX 0xFFu
#define NV_U16_MAX 0xFFFFu

#define PAGE_SIZE 4096ul
#define UVM_VA_BLOCK_SIZE (1ull << 21)
#define PAGES_PER_UVM_VA_BLOCK (UVM_VA_BLOCK_SIZE / PAGE_SIZE)
#define UVM_BIG_PAGE_SIZE (64ul * 1024)

#define BITS_PER_LONG 64
#define BITS_TO_LONGS(n) (((n) + BITS_PER_LONG - 1) / BITS_PER_LONG)
#define DECLARE_BITMAP(name, bits) unsigned long name[BITS_TO_LONGS(bits)]

#define UVM_ASSERT(c) do { if (!(c)) { fprintf(stderr, "assert %s:%d\n", __FILE__, __LINE__); abort(); } } while (0)
#define UVM_ASSERT_MSG(c, ...) UVM_ASSERT(c)
#define BUILD_BUG_ON(c) ((void)sizeof(char[1 - 2 * !!(c)]))
#define UVM_ALIGN_DOWN(x, a) ((x) & ~((typeof(x))(a) - 1))
#define min(a, b) ({ typeof(a) a_ = (a); typeof(b) b_ = (b); a_ < b_ ? a_ : b_; })

static int test_bit(const unsigned long *map, unsigned long bit)
{
    return (map[bit / BITS_PER_LONG] >> (bit % BITS_PER_LONG)) & 1;
}

static void set_bit_(unsigned long *map, unsigned long bit)
{
    map[bit / BITS_PER_LONG] |= 1ul << (bit % BITS_PER_LONG);
}

static unsigned bitmap_weight(const unsigned long *map, unsigned long nbits)
{
    unsigned w = 0;
    for (unsigned long i = 0; i < nbits; i++)
        w += test_bit(map, i);
    return w;
}

static unsigned long find_next_bit(const unsigned long *map, unsigned long size, unsigned long offset)
{
    for (unsigned long i = offset; i < size; i++)
        if (test_bit(map, i))
            return i;
    return size;
}

static void bitmap_set(unsigned long *map, unsigned long start, unsigned long n)
{
    for (unsigned long i = start; i < start + n; i++)
        set_bit_(map, i);
}

static void bitmap_zero(unsigned long *map, unsigned long nbits)
{
    memset(map, 0, BITS_TO_LONGS(nbits) * sizeof(unsigned long));
}

static void bitmap_copy(unsigned long *dst, const unsigned long *src, unsigned long nbits)
{
    memmove(dst, src, BITS_TO_LONGS(nbits) * sizeof(unsigned long));
}

static void bitmap_or(unsigned long *dst, const unsigned long *a, const unsigned long *b, unsigned long nbits)
{
    for (unsigned long i = 0; i < BITS_TO_LONGS(nbits); i++)
        dst[i] = a[i] | b[i];
}

/* lib/bitmap.c semantics: bit i of dst is bit i + shift (right) / i - shift (left) of src, within nbits */
static void bitmap_shift_right(unsigned long *dst, const unsigned long *src, unsigned shift, unsigned long nbits)
{
    DECLARE_BITMAP(tmp, 1024);
    memset(tmp, 0, sizeof(tmp));
    for (unsigned long i = 0; i + shift < nbits; i++)
        if (test_bit(src, i + shift))
            set_bit_(tmp, i);
    memcpy(dst, tmp, BITS_TO_LONGS(nbits) * sizeof(unsigned long));
}

static void bitmap_shift_left(unsigned long *dst, const unsigned long *src, unsigned shift, unsigned long nbits)
{
    DECLARE_BITMAP(tmp, 1024);
    memset(tmp, 0, sizeof(tmp));
    for (unsigned long i = shift; i < nbits; i++)
        if (test_bit(src, i - shift))
            set_bit_(tmp, i);
    memcpy(dst, tmp, BITS_TO_LONGS(nbits) * sizeof(unsigned long));
}

static unsigned ilog2(unsigned long v)
{
    unsigned r = 0;
    while (v >>= 1)
        r++;
    return r;
}

static unsigned long roundup_pow_of_two(unsigned long v)
{
    unsigned long p = 1;
    while (p < v)
        p <<= 1;
    return p;
}

/* What uvm_perf_prefetch_enabled reads. */
typedef struct {
    struct {
        bool page_prefetch_enabled;
    } test;
} uvm_va_space_t;

/* Not used by uvm_perf_prefetch_compute_ats (the va_block path of grow_fault_granularity). */
typedef struct uvm_va_block_struct uvm_va_block_t;
typedef struct uvm_va_block_context_struct uvm_va_block_context_t;
typedef int uvm_processor_id_t;

/* The module parameters' g_ copies (uvm_perf_prefetch_init): enabled, threshold set per case. */
static bool g_uvm_perf_prefetch_enable = true;
static unsigned g_uvm_perf_prefetch_threshold;

#include "prefetch_stock_extract.h"

/* ---- cases ---- */

static uint64_t rng_state = 0x243f6a8885a308d3ull;

static uint64_t rng(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return rng_state;
}

static void print_mask(const char *field, const uvm_page_mask_t *m)
{
    printf("        %s: [", field);
    for (int i = 0; i < 8; i++)
        printf("%s0x%016lx", i ? ", " : "", m->bitmap[i]);
    printf("],\n");
}

/* A random mask of `region` with roughly `density`/16 of its pages set, in runs as faults come (whole 64 KiB groups
   now and then). */
static void random_mask(uvm_page_mask_t *m, unsigned first, unsigned outer, unsigned density)
{
    uvm_page_mask_zero(m);
    for (unsigned p = first; p < outer; p++) {
        uint64_t r = rng();
        if ((r & 15) < density)
            set_bit_(m->bitmap, p);
        if ((r >> 8) % 97 == 0)
            for (unsigned q = p; q < outer && q < p + 16; q++)
                set_bit_(m->bitmap, q);
    }
}

#define CASES 240

int main(void)
{
    static const unsigned thresholds[] = { UVM_PREFETCH_THRESHOLD_DEFAULT, UVM_PREFETCH_THRESHOLD_DEFAULT, 75, 1, 100 };
    uvm_va_space_t va_space = { .test = { .page_prefetch_enabled = true } };

    printf("/// One `uvm_perf_prefetch_compute_ats` call (uvm_perf_prefetch.c): the `uvm_perf_prefetch_threshold`, the\n"
           "/// block region prefetch may cover (`max_prefetch_region`), the faulted region and pages, the pages already\n"
           "/// resident at the destination (`None`: no residency mask), and the stock result (`out_prefetch_mask`).\n"
           "pub struct PrefetchCase {\n"
           "    pub threshold: u32,\n"
           "    pub max_region: (u16, u16),\n"
           "    pub faulted_region: (u16, u16),\n"
           "    pub faulted: [u64; 8],\n"
           "    pub resident: Option<[u64; 8]>,\n"
           "    pub prefetch: [u64; 8],\n"
           "}\n\n"
           "pub static PREFETCH_CASES: [PrefetchCase; %d] = [\n", CASES);
    for (int c = 0; c < CASES; c++) {
        uvm_page_mask_t faulted, resident, out;
        uvm_perf_prefetch_bitmap_tree_t tree;
        unsigned max_first = 0, max_outer = PAGES_PER_UVM_VA_BLOCK, f_first, f_outer;
        bool with_resident = (c % 3) != 0;

        g_uvm_perf_prefetch_threshold = thresholds[c % 5];
        if (c % 4 == 3) {
            /* a block clipped by its range: the region does not start at page 0 or end at 512 */
            max_first = (unsigned)(rng() % 400);
            max_outer = max_first + 1 + (unsigned)(rng() % (PAGES_PER_UVM_VA_BLOCK - max_first));
        }
        f_first = max_first + (unsigned)(rng() % (max_outer - max_first));
        f_outer = f_first + 1 + (unsigned)(rng() % (max_outer - f_first));
        random_mask(&faulted, f_first, f_outer, (unsigned)(1 + c % 12));
        set_bit_(faulted.bitmap, f_first); /* at least one fault */
        random_mask(&resident, 0, PAGES_PER_UVM_VA_BLOCK, (unsigned)(c % 9));
        memset(&tree, 0, sizeof(tree));
        uvm_perf_prefetch_compute_ats(&va_space, &faulted, uvm_va_block_region(f_first, f_outer),
                                      uvm_va_block_region(max_first, max_outer), with_resident ? &resident : NULL,
                                      &tree, &out);
        printf("    PrefetchCase {\n        threshold: %u,\n        max_region: (%u, %u),\n"
               "        faulted_region: (%u, %u),\n",
               g_uvm_perf_prefetch_threshold, max_first, max_outer, f_first, f_outer);
        print_mask("faulted", &faulted);
        if (with_resident) {
            printf("        resident: Some([");
            for (int i = 0; i < 8; i++)
                printf("%s0x%016lx", i ? ", " : "", resident.bitmap[i]);
            printf("]),\n");
        } else {
            printf("        resident: None,\n");
        }
        print_mask("prefetch", &out);
        printf("    },\n");
    }
    printf("];\n");
    return 0;
}
