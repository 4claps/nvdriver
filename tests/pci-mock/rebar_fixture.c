/* Host fixture exercising the production PCIe ReBAR guard, fallback, and rollback path. */
#define NV_RS_PCI_HOST_FIXTURE
#define NV_RS_PCI_TEST_REBAR
#include "../../../kernel-open/nvidia/pci_adapter.c"
#include <stdio.h>

static struct pci_driver own = {"nvidia_rs"};
static unsigned int checks;
#define CHECK(v) do { assert(v); checks++; } while (0)

static void set_bar_len(struct resource *r, resource_size_t len)
{
    r->end = r->start + len - 1;
}

static struct pci_dev base_rebar_dev(void)
{
    struct pci_dev p = {0};
    p.driver = &own;
    p.vendor = 0x10de;
    p.class = 0x030000;
    p.references = 1;
    p.start = 0x100000;
    p.length = sizeof mmio;
    p.flags = IORESOURCE_MEM;
    /* Start with 256 MiB BAR1 (ReBAR size 8, 64-bit as on real GPUs, so BAR3 is resource 3) and 32 MiB BAR3. */
    set_bar_len(&p.resource[1], 256ULL << 20);
    p.resource[1].flags = IORESOURCE_MEM | IORESOURCE_MEM_64;
    set_bar_len(&p.resource[3], 32ULL << 20);
    p.resource[3].flags = IORESOURCE_MEM;
    return p;
}

static struct pci_dev gb202_rebar_dev(void)
{
    /* RTX PRO 6000 Blackwell Server Edition (GB202, 10de:2bb5): BAR0 is 64-bit, so BAR1 is resource 2
     * (128 GiB) and BAR3 is resource 4. Resource 1 is the upper half of BAR0 and has no length. */
    struct pci_dev p = base_rebar_dev();
    p.flags = IORESOURCE_MEM | IORESOURCE_MEM_64;
    p.resource[2].start = 0x2000000000ULL;
    set_bar_len(&p.resource[2], 128ULL << 30);
    p.resource[2].flags = IORESOURCE_MEM | IORESOURCE_MEM_64;
    p.resource[4] = p.resource[3];
    p.resource[4].start = 0x2ef064000000ULL;
    set_bar_len(&p.resource[4], 32ULL << 20);
    p.resource[1] = (struct resource){0};
    p.resource[3] = (struct resource){0};
    return p;
}

static void reset_rebar_mocks(struct pci_dev *p)
{
    current = p;
    rebar_possible_sizes = (1UL << 8) | (1UL << 12) | (1UL << 14); /* 256M, 4G, 16G */
    rebar_host_bridge.preserve_config = false;
    rebar_vga_default = NULL;
    rebar_video_primary = false;
    rebar_pci_cmd = PCI_COMMAND_MEMORY | 0x04;
    rebar_cmd_writes = 0;
    rebar_releases = 0;
    rebar_release_mask = 0;
    rebar_resize_calls = 0;
    rebar_assign_calls = 0;
    memset(rebar_resize_history, 0xff, sizeof rebar_resize_history);
    rebar_enospc_above_size = -1;
    rebar_resize_error_size = -1;
    rebar_assign_leaves_bar1_unset = false;
    rebar_assign_leaves_bar3_unset = false;
    rebar_assign_fail_once = false;
    rebar_assign_zeroes_bar1_flags = false;
    rebar_assign_zeroes_bar3_flags = false;
    rebar_cmd_read_fail = false;
    rebar_cmd_write_fail_at = 0;
    dev_infos = 0;
    dev_warns = 0;
    dev_errs = 0;
}

int main(void)
{
    struct pci_dev p;
    struct nv_rs_pci *lease = NULL;
    struct resource child_fb = {0};

    /* 1. Default VGA primary GPU: never disables PCI_COMMAND_MEMORY or releases BAR1/BAR3. */
    p = base_rebar_dev();
    reset_rebar_mocks(&p);
    rebar_vga_default = &p;
    rebar_video_primary = false;
    CHECK(!nv_rs_pci_open(&p, &lease));
    CHECK(rebar_cmd_writes == 0 && rebar_releases == 0 && rebar_resize_calls == 0);
    CHECK(rebar_pci_cmd == (PCI_COMMAND_MEMORY | 0x04));
    CHECK(pci_resource_len(&p, 1) == (256ULL << 20));
    CHECK(dev_infos == 1);
    nv_rs_pci_put(lease);

#if defined(NV_RS_HAVE_VIDEO_IS_PRIMARY_DEVICE) && IS_ENABLED(CONFIG_VIDEO)
    /* 2. Primary display reported via video_is_primary_device() when CONFIG_VIDEO=y. */
    p = base_rebar_dev();
    reset_rebar_mocks(&p);
    rebar_video_primary = true;
    CHECK(!nv_rs_pci_open(&p, &lease));
    CHECK(rebar_cmd_writes == 0 && rebar_releases == 0 && rebar_resize_calls == 0);
    CHECK(dev_infos == 1);
    nv_rs_pci_put(lease);
#endif

    /* 3. Claimed BAR1 child resource (e.g. simpledrm/efifb): skips resize completely. */
    p = base_rebar_dev();
    reset_rebar_mocks(&p);
    p.resource[1].child = &child_fb;
    CHECK(!nv_rs_pci_open(&p, &lease));
    CHECK(rebar_cmd_writes == 0 && rebar_releases == 0 && rebar_resize_calls == 0);
    CHECK(pci_resource_len(&p, 1) == (256ULL << 20));
    CHECK(dev_infos == 1);
    nv_rs_pci_put(lease);

    /* 4. Claimed BAR3 child resource: skips resize completely. */
    p = base_rebar_dev();
    reset_rebar_mocks(&p);
    p.resource[3].child = &child_fb;
    CHECK(!nv_rs_pci_open(&p, &lease));
    CHECK(rebar_cmd_writes == 0 && rebar_releases == 0 && rebar_resize_calls == 0);
    CHECK(dev_infos == 1);
    nv_rs_pci_put(lease);

    /* 5. preserve_config host bridge: skips resize silently. */
    p = base_rebar_dev();
    reset_rebar_mocks(&p);
    rebar_host_bridge.preserve_config = true;
    CHECK(!nv_rs_pci_open(&p, &lease));
    CHECK(rebar_cmd_writes == 0 && rebar_releases == 0 && rebar_resize_calls == 0);
    CHECK(dev_infos == 0);
    nv_rs_pci_put(lease);

    /* The current BAR is already the largest supported size, or ReBAR is hidden. */
    {
        const unsigned long masks[] = {
            (1UL << 6) | (1UL << 7) | (1UL << 8),
            1UL << 8,
            0,
        };
        for (unsigned int i = 0; i < sizeof masks / sizeof masks[0]; i++) {
            p = base_rebar_dev();
            reset_rebar_mocks(&p);
            rebar_possible_sizes = masks[i];
            CHECK(!nv_rs_pci_open(&p, &lease));
            CHECK(rebar_cmd_writes == 0 && rebar_releases == 0);
            CHECK(rebar_resize_calls == 0 && rebar_assign_calls == 0);
            CHECK(rebar_pci_cmd == (PCI_COMMAND_MEMORY | 0x04));
            CHECK(pci_resource_len(&p, 1) == (256ULL << 20));
            CHECK(dev_infos == 0 && dev_warns == 0);
            nv_rs_pci_put(lease);
        }
    }

    /* A 64 MiB BAR grows to 256 MiB when the size mask permits it. */
    p = base_rebar_dev();
    reset_rebar_mocks(&p);
    set_bar_len(&p.resource[1], 64ULL << 20);
    rebar_possible_sizes = (1UL << 6) | (1UL << 7) | (1UL << 8);
    CHECK(!nv_rs_pci_open(&p, &lease));
    CHECK(rebar_resize_calls == 1 && rebar_resize_history[0] == 8);
    CHECK(rebar_release_mask == ((1u << 1) | (1u << 3)));
    CHECK(rebar_assign_calls == 1 && pci_resource_len(&p, 1) == (256ULL << 20));
    CHECK(!(p.resource[1].flags & IORESOURCE_UNSET) && !(p.resource[3].flags & IORESOURCE_UNSET));
    CHECK(rebar_cmd_writes == 2 && rebar_pci_cmd == (PCI_COMMAND_MEMORY | 0x04));
    CHECK(dev_warns == 0);
    nv_rs_pci_put(lease);

    /* With no room for larger sizes, retain the original BARs and command. */
    p = base_rebar_dev();
    reset_rebar_mocks(&p);
    rebar_enospc_above_size = 8;
    CHECK(!nv_rs_pci_open(&p, &lease));
    CHECK(rebar_resize_calls == 2 && rebar_resize_history[0] == 14 && rebar_resize_history[1] == 12);
    CHECK(rebar_release_mask == ((1u << 1) | (1u << 3)) && rebar_assign_calls == 1);
    CHECK(pci_resource_len(&p, 1) == (256ULL << 20));
    CHECK(pci_resource_len(&p, 3) == (32ULL << 20));
    CHECK(!(p.resource[1].flags & IORESOURCE_UNSET) && !(p.resource[3].flags & IORESOURCE_UNSET));
    CHECK(rebar_cmd_writes == 2 && rebar_pci_cmd == (PCI_COMMAND_MEMORY | 0x04));
    CHECK(dev_warns == 0);
    nv_rs_pci_put(lease);

    CHECK(pci_rebar_bytes_to_size(512ULL << 10) == 0);
    CHECK(pci_rebar_bytes_to_size(65ULL << 20) == 7);
    CHECK(pci_rebar_bytes_to_size(1ULL << 51) == 31);

    /* The resize mock rejects enabled memory decoding and unsupported sizes. */
    p = base_rebar_dev();
    reset_rebar_mocks(&p);
    p.resource[1].flags |= IORESOURCE_UNSET;
    CHECK(pci_resize_resource(&p, 1, 12) == -EBUSY);
    rebar_pci_cmd &= ~PCI_COMMAND_MEMORY;
    CHECK(pci_resize_resource(&p, 1, 7) == -EINVAL);
    CHECK(pci_resource_len(&p, 1) == (256ULL << 20));

    /* 6. Non-primary GPU with -ENOSPC on 16G falls back to 4G and restores PCI_COMMAND. */
    p = base_rebar_dev();
    reset_rebar_mocks(&p);
    rebar_enospc_above_size = 12; /* 16G (14) -> -ENOSPC; 4G (12) -> succeeds */
    CHECK(!nv_rs_pci_open(&p, &lease));
    CHECK(rebar_cmd_writes == 2);
    CHECK(rebar_pci_cmd == (PCI_COMMAND_MEMORY | 0x04));
    CHECK(rebar_release_mask == ((1u << 1) | (1u << 3)));
    CHECK(rebar_resize_calls == 2);
    CHECK(rebar_resize_history[0] == 14 && rebar_resize_history[1] == 12);
    CHECK(rebar_assign_calls == 1);
    CHECK(pci_resource_len(&p, 1) == (4096ULL << 20));
    CHECK(!(p.resource[1].flags & IORESOURCE_UNSET));
    CHECK(!(p.resource[3].flags & IORESOURCE_UNSET));
    CHECK(dev_warns == 0);
    nv_rs_pci_put(lease);

    /* 7. Assignment failure on BAR1 triggers rollback to old_size (256M) and restores PCI_COMMAND. */
    p = base_rebar_dev();
    reset_rebar_mocks(&p);
    rebar_assign_leaves_bar1_unset = true;
    rebar_assign_fail_once = true;
    CHECK(!nv_rs_pci_open(&p, &lease));
    CHECK(rebar_resize_calls == 2);
    CHECK(rebar_resize_history[0] == 14 && rebar_resize_history[1] == 8);
    CHECK(rebar_assign_calls == 2);
    CHECK(pci_resource_len(&p, 1) == (256ULL << 20));
    CHECK(!(p.resource[1].flags & IORESOURCE_UNSET));
    CHECK(rebar_pci_cmd == (PCI_COMMAND_MEMORY | 0x04));
    CHECK(dev_warns == 0);
    nv_rs_pci_put(lease);

    /* 8. Assignment failure on BAR3 also triggers rollback to old_size and restores PCI_COMMAND. */
    p = base_rebar_dev();
    reset_rebar_mocks(&p);
    rebar_assign_leaves_bar3_unset = true;
    rebar_assign_fail_once = true;
    CHECK(!nv_rs_pci_open(&p, &lease));
    CHECK(rebar_resize_calls == 2);
    CHECK(rebar_resize_history[0] == 14 && rebar_resize_history[1] == 8);
    CHECK(rebar_assign_calls == 2);
    CHECK(pci_resource_len(&p, 1) == (256ULL << 20));
    CHECK(!(p.resource[3].flags & IORESOURCE_UNSET));
    CHECK(rebar_pci_cmd == (PCI_COMMAND_MEMORY | 0x04));
    nv_rs_pci_put(lease);

    /* 9. Persistent BAR1 unassigned after failed restore logs warnings and still restores PCI_COMMAND. */
    p = base_rebar_dev();
    reset_rebar_mocks(&p);
    rebar_assign_leaves_bar1_unset = true;
    rebar_assign_fail_once = false;
    rebar_resize_error_size = 8;
    CHECK(!nv_rs_pci_open(&p, &lease));
    CHECK(rebar_resize_calls == 2);
    CHECK(rebar_resize_history[0] == 14 && rebar_resize_history[1] == 8);
    CHECK(rebar_assign_calls == 2);
    CHECK(dev_warns == 2);
    CHECK(rebar_pci_cmd == (PCI_COMMAND_MEMORY | 0x04));
    nv_rs_pci_put(lease);

    /* 9. BAR index helper. The usual layout has a 32-bit BAR0, so BAR1 is resource 1 and BAR3 is resource 3. */
    p = base_rebar_dev();
    CHECK(nv_rs_pci_bar_index(&p, 0) == 0);
    CHECK(nv_rs_pci_bar_index(&p, 1) == 1);
    CHECK(nv_rs_pci_bar_index(&p, 2) == 3);

    /* 10. RTX PRO 6000 Blackwell Server Edition (GB202, 10de:2bb5): BAR0 is 64-bit, so BAR1 is resource 2
     * (128 GiB) and BAR3 is resource 4. Resource 1 is the upper half of BAR0 and has no length. */
    p = base_rebar_dev();
    reset_rebar_mocks(&p);
    p.flags = IORESOURCE_MEM | IORESOURCE_MEM_64;
    p.resource[2].start = 0x2000000000ULL;
    set_bar_len(&p.resource[2], 128ULL << 30);
    p.resource[2].flags = IORESOURCE_MEM | IORESOURCE_MEM_64;
    p.resource[4] = p.resource[3];
    p.resource[4].start = 0x2ef064000000ULL;
    set_bar_len(&p.resource[4], 32ULL << 20);
    p.resource[1] = (struct resource){0};
    p.resource[3] = (struct resource){0};
    CHECK(nv_rs_pci_bar_index(&p, 1) == 2);
    CHECK(nv_rs_pci_bar_index(&p, 2) == 4);
    CHECK(!nv_rs_pci_open(&p, &lease));
    {
        u64 bar1_bytes = 0;
        CHECK(!nv_rs_pci_bar1_bytes(lease, &bar1_bytes));
        CHECK(bar1_bytes == (128ULL << 30));
    }
    /* The BAR1 and BAR3 mappings use resources 2 and 4, not the empty resources 1 and 3. */
    CHECK(!nv_rs_pci_bar1_map(lease, 0, 2ULL << 20) && last_iomap_bar == 2);
    nv_rs_pci_bar1_unmap(lease);
    CHECK(!nv_rs_pci_bar2_map(lease, 32ULL << 20) && last_iomap_bar == 4);
    nv_rs_pci_bar2_unmap(lease);
    CHECK(rebar_resize_calls == 0);
    nv_rs_pci_put(lease);

    /* 11. GB202 layout with a larger ReBAR size (256 GiB): the grow path releases and resizes
     * resources 2 and 4, never the empty resources 1 and 3. */
    p = gb202_rebar_dev();
    reset_rebar_mocks(&p);
    rebar_possible_sizes = (1UL << 8) | (1UL << 17) | (1UL << 18); /* 256M, 128G, 256G */
    CHECK(!nv_rs_pci_open(&p, &lease));
    CHECK(rebar_release_mask == ((1u << 2) | (1u << 4)));
    CHECK(rebar_resize_calls == 1 && rebar_resize_history[0] == 18);
    CHECK(rebar_assign_calls == 1);
    CHECK(pci_resource_len(&p, 2) == (256ULL << 30));
    CHECK(!(p.resource[2].flags & IORESOURCE_UNSET) && !(p.resource[4].flags & IORESOURCE_UNSET));
    CHECK(rebar_pci_cmd == (PCI_COMMAND_MEMORY | 0x04));
    CHECK(dev_warns == 0);
    nv_rs_pci_put(lease);

    /* 12. Linux 6.18+ zeroes the flags of a BAR it fails to assign. The rollback must see that as a
     * lost BAR1 (it has no IORESOURCE_UNSET bit), put back its flags (with IORESOURCE_MEM_64, so BAR3
     * stays at resource 4) and restore the old 128 GiB size. */
    p = gb202_rebar_dev();
    reset_rebar_mocks(&p);
    rebar_possible_sizes = (1UL << 8) | (1UL << 17) | (1UL << 18);
    rebar_assign_zeroes_bar1_flags = true;
    rebar_assign_fail_once = true;
    CHECK(!nv_rs_pci_open(&p, &lease));
    CHECK(rebar_resize_calls == 2);
    CHECK(rebar_resize_history[0] == 18 && rebar_resize_history[1] == 17);
    CHECK(rebar_assign_calls == 2);
    CHECK((p.resource[2].flags & (IORESOURCE_MEM | IORESOURCE_MEM_64)) == (IORESOURCE_MEM | IORESOURCE_MEM_64));
    CHECK(!(p.resource[2].flags & IORESOURCE_UNSET));
    CHECK(pci_resource_len(&p, 2) == (128ULL << 30));
    CHECK(nv_rs_pci_bar_index(&p, 1) == 2 && nv_rs_pci_bar_index(&p, 2) == 4);
    CHECK(!(p.resource[4].flags & IORESOURCE_UNSET));
    CHECK(rebar_pci_cmd == (PCI_COMMAND_MEMORY | 0x04));
    CHECK(dev_warns == 0);
    nv_rs_pci_put(lease);

    /* 13. The same for BAR3: flags zeroed by a failed assignment still count as unassigned, so the
     * rollback restores the old BAR1 size and BAR3 gets its flags back. */
    p = gb202_rebar_dev();
    reset_rebar_mocks(&p);
    rebar_possible_sizes = (1UL << 8) | (1UL << 17) | (1UL << 18);
    rebar_assign_zeroes_bar3_flags = true;
    rebar_assign_fail_once = true;
    CHECK(!nv_rs_pci_open(&p, &lease));
    CHECK(rebar_resize_calls == 2);
    CHECK(rebar_resize_history[0] == 18 && rebar_resize_history[1] == 17);
    CHECK(rebar_assign_calls == 2);
    CHECK((p.resource[4].flags & IORESOURCE_MEM) && !(p.resource[4].flags & IORESOURCE_UNSET));
    CHECK(pci_resource_len(&p, 4) == (32ULL << 20));
    CHECK(rebar_pci_cmd == (PCI_COMMAND_MEMORY | 0x04));
    CHECK(dev_warns == 0);
    nv_rs_pci_put(lease);

    /* 14. BAR1 zeroed and no resize to undo (the resize failed with -EIO): BAR1 keeps its 128 GiB size and
     * its flags for a later assignment, and the warning says it is still unassigned. */
    p = gb202_rebar_dev();
    reset_rebar_mocks(&p);
    rebar_possible_sizes = (1UL << 8) | (1UL << 17) | (1UL << 18);
    rebar_resize_error_size = 18;
    rebar_assign_zeroes_bar1_flags = true;
    rebar_assign_fail_once = true;
    CHECK(!nv_rs_pci_open(&p, &lease));
    CHECK(rebar_resize_calls == 1 && rebar_assign_calls == 1);
    CHECK((p.resource[2].flags & (IORESOURCE_MEM | IORESOURCE_MEM_64 | IORESOURCE_UNSET)) ==
          (IORESOURCE_MEM | IORESOURCE_MEM_64 | IORESOURCE_UNSET));
    CHECK(pci_resource_len(&p, 2) == (128ULL << 30));
    CHECK(nv_rs_pci_bar_index(&p, 2) == 4);
    CHECK(rebar_pci_cmd == (PCI_COMMAND_MEMORY | 0x04));
    CHECK(dev_warns == 1);
    nv_rs_pci_put(lease);

    /* 15. The grow resize works, the assignment resets BAR1, and the resize back to 128 GiB fails before it
     * writes the ReBAR register: the card still decodes 256 GiB, so BAR1 must be put back at 256 GiB, not at
     * the old size, before the second assignment. */
    p = gb202_rebar_dev();
    reset_rebar_mocks(&p);
    rebar_possible_sizes = (1UL << 8) | (1UL << 17) | (1UL << 18);
    rebar_resize_error_size = 17;
    rebar_assign_zeroes_bar1_flags = true;
    rebar_assign_fail_once = true;
    CHECK(!nv_rs_pci_open(&p, &lease));
    CHECK(rebar_resize_calls == 2 && rebar_resize_history[0] == 18 && rebar_resize_history[1] == 17);
    CHECK(rebar_assign_calls == 2);
    CHECK((p.resource[2].flags & (IORESOURCE_MEM | IORESOURCE_MEM_64)) == (IORESOURCE_MEM | IORESOURCE_MEM_64));
    CHECK(!(p.resource[2].flags & IORESOURCE_UNSET));
    CHECK(pci_resource_len(&p, 2) == (256ULL << 30));
    CHECK(nv_rs_pci_bar_index(&p, 2) == 4);
    CHECK(dev_warns == 1);
    nv_rs_pci_put(lease);

    /* 16. As 15, but every assignment resets BAR1: the second reset must also restore 256 GiB. */
    p = gb202_rebar_dev();
    reset_rebar_mocks(&p);
    rebar_possible_sizes = (1UL << 8) | (1UL << 17) | (1UL << 18);
    rebar_resize_error_size = 17;
    rebar_assign_zeroes_bar1_flags = true;
    CHECK(!nv_rs_pci_open(&p, &lease));
    CHECK(rebar_resize_calls == 2 && rebar_assign_calls == 2);
    CHECK((p.resource[2].flags & (IORESOURCE_MEM | IORESOURCE_MEM_64 | IORESOURCE_UNSET)) ==
          (IORESOURCE_MEM | IORESOURCE_MEM_64 | IORESOURCE_UNSET));
    CHECK(pci_resource_len(&p, 2) == (256ULL << 30));
    CHECK(dev_warns == 2);
    nv_rs_pci_put(lease);

    /* 17. The resize back to 128 GiB works but the second assignment resets BAR1 again: it comes back at
     * 128 GiB, the size the card now decodes. */
    p = gb202_rebar_dev();
    reset_rebar_mocks(&p);
    rebar_possible_sizes = (1UL << 8) | (1UL << 17) | (1UL << 18);
    rebar_assign_zeroes_bar1_flags = true;
    CHECK(!nv_rs_pci_open(&p, &lease));
    CHECK(rebar_resize_calls == 2 && rebar_resize_history[1] == 17 && rebar_assign_calls == 2);
    CHECK(p.resource[2].flags & IORESOURCE_UNSET);
    CHECK(pci_resource_len(&p, 2) == (128ULL << 30));
    CHECK(dev_warns == 1);
    nv_rs_pci_put(lease);

    /* 18. PCI_COMMAND cannot be read: nothing is released or resized, and BAR1 keeps its 128 GiB placement. */
    p = gb202_rebar_dev();
    reset_rebar_mocks(&p);
    rebar_possible_sizes = (1UL << 8) | (1UL << 17) | (1UL << 18);
    rebar_cmd_read_fail = true;
    CHECK(!nv_rs_pci_open(&p, &lease));
    CHECK(rebar_resize_calls == 0 && rebar_releases == 0 && rebar_cmd_writes == 0);
    CHECK(!(p.resource[2].flags & IORESOURCE_UNSET) && pci_resource_len(&p, 2) == (128ULL << 30));
    CHECK(dev_warns == 1 && dev_errs == 0);
    nv_rs_pci_put(lease);

    /* 19. Memory decoding cannot be turned off: nothing is released or resized. */
    p = gb202_rebar_dev();
    reset_rebar_mocks(&p);
    rebar_possible_sizes = (1UL << 8) | (1UL << 17) | (1UL << 18);
    rebar_cmd_write_fail_at = 1;
    CHECK(!nv_rs_pci_open(&p, &lease));
    CHECK(rebar_resize_calls == 0 && rebar_releases == 0 && rebar_cmd_writes == 1);
    CHECK(rebar_pci_cmd & PCI_COMMAND_MEMORY);
    CHECK(!(p.resource[2].flags & IORESOURCE_UNSET) && pci_resource_len(&p, 2) == (128ULL << 30));
    CHECK(dev_warns == 1 && dev_errs == 0);
    nv_rs_pci_put(lease);

    /* 20. The grow works but PCI_COMMAND cannot be written back: probe fails instead of running with memory
     * decoding off. */
    p = gb202_rebar_dev();
    reset_rebar_mocks(&p);
    rebar_possible_sizes = (1UL << 8) | (1UL << 17) | (1UL << 18);
    rebar_cmd_write_fail_at = 2;
    lease = NULL;
    CHECK(nv_rs_pci_open(&p, &lease) == -EIO);
    CHECK(lease == NULL && rebar_resize_calls == 1 && rebar_cmd_writes == 2);
    CHECK(dev_errs == 1);

    CHECK(allocations == 0 && warnings == 0);
    printf("{\"production_rebar_checks\":%u,\"physical_device_access\":false}\n", checks);
    return 0;
}
