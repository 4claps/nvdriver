/* Actual collector and BAR-index functions, with ordinary-RAM Linux boundaries.
 * Mapping creation/staleness is exercised separately by pci-fixtures.c. */
#include <assert.h>
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef uint64_t u64;
typedef uint32_t u32;
#define ARRAY_SIZE(x) (sizeof(x) / sizeof((x)[0]))
#define IORESOURCE_MEM_64 0x00100000
#define CHECK(x) do { checks++; assert(x); } while (0)
struct resource { u64 start, end, flags; struct resource *parent; };
struct pci_bus { unsigned int domain; };
struct pci_dev {
    struct pci_bus *bus;
    unsigned int vendor, device, subsystem_vendor, subsystem_device, id;
    struct resource resource[6];
};
struct nv_rs_pci { struct pci_dev *pdev; int removed, reads, disappear; };
static struct resource window;
static unsigned int checks, mapping_reads;
static int missing_window, mapping_error;
static u64 mapped = 1, mapped_physical, mapped_bytes, bus_offset;

static int nv_rs_pci_bar0_info(struct nv_rs_pci *p, u64 *m, u64 *physical, u64 *bytes)
{
    assert(p);
    mapping_reads++;
    if (mapping_error)
        return mapping_error;
    *m = mapped;
    *physical = mapped_physical;
    *bytes = mapped_bytes;
    return 0;
}
static struct pci_dev *nv_rs_pci_pdev(struct nv_rs_pci *p) { return p->pdev; }
static int nv_rs_pci_is_removed(struct nv_rs_pci *p)
{
    return p->removed || (++p->reads > 1 && p->disappear);
}
static unsigned int pci_domain_nr(struct pci_bus *p) { return p->domain; }
static unsigned int pci_dev_id(struct pci_dev *p) { return p->id; }
static u64 pci_resource_start(struct pci_dev *p, unsigned int i) { assert(i < 6); return p->resource[i].start; }
static u64 pci_resource_len(struct pci_dev *p, unsigned int i) { assert(i < 6); return p->resource[i].end - p->resource[i].start + 1; }
static u64 pci_resource_flags(struct pci_dev *p, unsigned int i) { assert(i < 6); return p->resource[i].flags; }
static u64 pci_bus_address(struct pci_dev *p, unsigned int i) { return pci_resource_start(p, i) - bus_offset; }
static struct resource *pci_find_parent_resource(struct pci_dev *p, struct resource *r)
{
    assert(p && r >= &p->resource[0] && r < &p->resource[6]);
    /* A containing aperture alone is deliberately insufficient: production
     * must compare it to the resource's actual allocation parent. */
    return missing_window ? NULL : &window;
}
static u64 resource_size(struct resource *r) { return r->end - r->start + 1; }
#include "bar_resources_production.inc"

_Static_assert(sizeof(struct nv_rs_bar_range) == 32, "Range ABI");
_Static_assert(sizeof(struct nv_rs_bar_resources) == 192, "Resources ABI");
_Static_assert(offsetof(struct nv_rs_bar_resources, parents) == 96, "parents ABI");
_Static_assert(offsetof(struct nv_rs_bar_resources, domain) == 160, "domain ABI");
_Static_assert(offsetof(struct nv_rs_bar_resources, bdf) == 164, "BDF ABI");
_Static_assert(offsetof(struct nv_rs_bar_resources, identity) == 168, "identity ABI");
_Static_assert(offsetof(struct nv_rs_bar_resources, subsystem) == 172, "subsystem ABI");
_Static_assert(offsetof(struct nv_rs_bar_resources, mapped_bar0) == 176, "mapping ABI");

static void layout(unsigned int wide)
{
    struct pci_bus bus = {.domain = 7};
    struct pci_dev dev = {.bus = &bus, .vendor = 0x10de, .device = 0x1f42,
                         .subsystem_vendor = 0x1043, .subsystem_device = 0x871d, .id = 0xc00};
    struct nv_rs_pci pci = {.pdev = &dev};
    struct nv_rs_bar_resources out, before;
    unsigned int i, indices[3] = {0, wide ? 2 : 1, wide ? 4 : 3};
    u32 identity = 0;
    for (i = 0; i < 6; i++)
        dev.resource[i] = (struct resource){.start = 0x10000000ull * (i + 1),
            .end = 0x10000000ull * (i + 2) - 1, .flags = 0x2200, .parent = &window};
    dev.resource[indices[1]].flags |= IORESOURCE_MEM_64;
    if (wide)
        dev.resource[0].flags |= IORESOURCE_MEM_64;
    window = (struct resource){.start = 0x10000000, .end = 0xffffffff, .flags = 0x2200};
    mapped_physical = dev.resource[0].start;
    mapped_bytes = 0x10000000;
    bus_offset = 0x100000;
    CHECK(nv_rs_ga10x_pci_identity(&pci, &identity) == 0 && identity == 0x1f4210de);
    CHECK(nv_rs_ga10x_pci_identity(&pci, NULL) == -ENODEV);
    CHECK(nv_rs_ga10x_pci_identity(NULL, &identity) == -ENODEV);
    memset(&out, 0xa5, sizeof(out));
    CHECK(nv_rs_ga10x_bar_resources(&pci, &out) == 0);
    CHECK(out.identity == 0x1f4210de && out.subsystem == 0x871d1043 && out.bdf == 0xc00 && out.domain == 7);
    for (i = 0; i < 3; i++) {
        CHECK(nv_rs_pci_bar_index(&dev, i) == (int)indices[i]);
        CHECK(out.bars[i].start == dev.resource[indices[i]].start);
        CHECK(out.bars[i].bus == out.bars[i].start - bus_offset);
        CHECK(out.bars[i].bytes == 0x10000000 && out.bars[i].flags == dev.resource[indices[i]].flags);
    }
    for (i = 0; i < 2; i++)
        CHECK(out.parents[i].start == window.start && out.parents[i].bytes == 0xf0000000 &&
              out.parents[i].bus == 0 && out.parents[i].flags == window.flags);
    CHECK(out.mapped_bar0[0] == mapped_physical && out.mapped_bar0[1] == mapped_bytes);
    before = out;
    mapping_reads = 0;
    CHECK(nv_rs_ga10x_bar_resources(NULL, &out) == -ENODEV);
    CHECK(nv_rs_ga10x_bar_resources(&pci, NULL) == -ENODEV);
    pci.removed = 1;
    CHECK(nv_rs_ga10x_bar_resources(&pci, &out) == -ENODEV);
    CHECK(nv_rs_ga10x_pci_identity(&pci, &identity) == -ENODEV);
    pci.removed = 0;
    dev.bus = NULL;
    CHECK(nv_rs_ga10x_bar_resources(&pci, &out) == -ENODEV);
    dev.bus = &bus;
    CHECK(mapping_reads == 0 && memcmp(&before, &out, sizeof(out)) == 0);
    missing_window = 1;
    CHECK(nv_rs_ga10x_bar_resources(&pci, &out) == -EIO);
    missing_window = 0;
    for (i = 1; i < 3; i++) {
        dev.resource[indices[i]].parent = NULL;
        CHECK(nv_rs_ga10x_bar_resources(&pci, &out) == -EIO);
        dev.resource[indices[i]].parent = &dev.resource[0];
        CHECK(nv_rs_ga10x_bar_resources(&pci, &out) == -EIO);
        dev.resource[indices[i]].parent = &window;
    }
    window.end = window.start - 1;
    CHECK(nv_rs_ga10x_bar_resources(&pci, &out) == -EIO);
    window.end = 0xffffffff;
    mapped_physical += 4096;
    CHECK(nv_rs_ga10x_bar_resources(&pci, &out) == -EIO);
    mapped_physical -= 4096;
    mapped_bytes -= 4096;
    CHECK(nv_rs_ga10x_bar_resources(&pci, &out) == -EIO);
    mapped_bytes += 4096;
    mapping_error = -ENODEV;
    CHECK(nv_rs_ga10x_bar_resources(&pci, &out) == -EIO);
    mapping_error = 0;
    mapped = 0;
    CHECK(nv_rs_ga10x_bar_resources(&pci, &out) == -EIO);
    mapped = 1;
    CHECK(nv_rs_ga10x_bar_resources(&pci, &out) == 0);
    CHECK(memcmp(&before, &out, sizeof(out)) == 0);
    pci.reads = 0;
    pci.disappear = 1;
    CHECK(nv_rs_ga10x_bar_resources(&pci, &out) == -ENODEV);
}

int main(void)
{
    layout(0);
    layout(1);
    printf("{\"collector_checks\":%u,\"physical_device_access\":false}\n", checks);
    return 0;
}
