// SPDX-License-Identifier: GPL-2.0
/*
 * m10bar: move the Tesla M10's 64-bit prefetchable windows below 1 TiB.
 *
 * The BIOS places the four GM107 dies' BAR1 (256 MiB) and BAR3 (32 MiB) near the top of the
 * 46-bit space (0x3fff8...). Maxwell system-memory PTEs carry 40 address bits, so one die cannot
 * target another die's BAR1. pci=resource_alignment on the root port moves them, but the kernel
 * then sizes the root-port window at 1152 MiB where 1536 MiB is needed and the last die loses BAR1.
 *
 * This module places the windows by hand, with no driver bound to any die:
 *   root port and switch upstream port: [base, base + 4 * 512 MiB)
 *   downstream port k / die k:          [base + k * 512 MiB, +512 MiB)
 *     BAR1 at +0 (256 MiB), BAR3 at +256 MiB (32 MiB)
 * It releases the old resources bottom-up, claims the new ones top-down in the kernel's resource
 * tree, and writes the bridge prefetchable base/limit and the BAR registers. Config-space writes
 * only: no GPU register is touched. It does its work at load and can then be unloaded.
 */
#include <linux/module.h>
#include <linux/pci.h>

static char *rp = "0000:00:02.0";
module_param(rp, charp, 0444);
MODULE_PARM_DESC(rp, "root port above the M10 switch");
static unsigned long long base = 0x1000000000ULL;
module_param(base, ullong, 0444);
MODULE_PARM_DESC(base, "new window base (512 MiB aligned, below 1 TiB)");
static bool dry_run;
module_param(dry_run, bool, 0444);

#define SLOT_SZ  0x20000000ULL  /* 512 MiB per die */
#define BAR1_SZ  0x10000000ULL
#define BAR3_SZ  0x02000000ULL
#define NDIE 4
#define PREF (PCI_BRIDGE_RESOURCES + 2)

static struct pci_dev *rpd, *usp, *dsp[NDIE], *die[NDIE];

static int find_topology(void)
{
	unsigned int dom, bus, dev, fn;
	struct pci_dev *d;
	int n = 0, i;

	if (sscanf(rp, "%x:%x:%x.%x", &dom, &bus, &dev, &fn) != 4)
		return -EINVAL;
	rpd = pci_get_domain_bus_and_slot(dom, bus, PCI_DEVFN(dev, fn));
	if (!rpd || !rpd->subordinate)
		return -ENODEV;
	list_for_each_entry(d, &rpd->subordinate->devices, bus_list) {
		if (usp || !d->subordinate)
			return -ENODEV;
		usp = d;
	}
	if (!usp)
		return -ENODEV;
	list_for_each_entry(d, &usp->subordinate->devices, bus_list) {
		if (n >= NDIE || !d->subordinate)
			return -ENODEV;
		dsp[n++] = d;
	}
	if (n != NDIE)
		return -ENODEV;
	for (i = 0; i < NDIE; i++) {
		struct pci_dev *g = NULL, *x;
		list_for_each_entry(x, &dsp[i]->subordinate->devices, bus_list) {
			if (g)
				return -ENODEV;
			g = x;
		}
		if (!g || g->vendor != PCI_VENDOR_ID_NVIDIA)
			return -ENODEV;
		if (g->driver) {
			pci_err(g, "m10bar: unbind the driver first\n");
			return -EBUSY;
		}
		if (pci_resource_len(g, 1) != BAR1_SZ || pci_resource_len(g, 3) != BAR3_SZ ||
		    !(pci_resource_flags(g, 1) & IORESOURCE_MEM_64) ||
		    !(pci_resource_flags(g, 3) & IORESOURCE_MEM_64))
			return -ENODEV;
		die[i] = g;
	}
	return 0;
}

static void set_range(struct resource *r, u64 s, u64 len)
{
	r->start = s;
	r->end = s + len - 1;
	r->flags &= ~IORESOURCE_UNSET;
}

static void write_pref_window(struct pci_dev *b)
{
	struct pci_bus_region reg;
	u32 l;

	pcibios_resource_to_bus(b->bus, &reg, &b->resource[PREF]);
	l = ((reg.start >> 16) & 0xfff0) | (reg.end & 0xfff00000);
	pci_write_config_dword(b, PCI_PREF_LIMIT_UPPER32, 0);
	pci_write_config_dword(b, PCI_PREF_MEMORY_BASE, l);
	pci_write_config_dword(b, PCI_PREF_BASE_UPPER32, upper_32_bits(reg.start));
	pci_write_config_dword(b, PCI_PREF_LIMIT_UPPER32, upper_32_bits(reg.end));
}

static void write_bar64(struct pci_dev *g, int resno)
{
	struct pci_bus_region reg;
	int off = PCI_BASE_ADDRESS_0 + 4 * resno;
	u32 lo;

	pcibios_resource_to_bus(g->bus, &reg, &g->resource[resno]);
	pci_read_config_dword(g, off, &lo);
	pci_write_config_dword(g, off, lower_32_bits(reg.start) | (lo & 0xf));
	pci_write_config_dword(g, off + 4, upper_32_bits(reg.start));
}

static int claim(struct pci_dev *d, int resno)
{
	int e = pci_claim_resource(d, resno);
	if (e)
		pci_err(d, "m10bar: claim %d %pR failed %d\n", resno, &d->resource[resno], e);
	return e;
}

static int __init m10bar_init(void)
{
	u16 cmd[NDIE];
	int i, e;

	if ((base & (SLOT_SZ - 1)) || base + NDIE * SLOT_SZ > (1ULL << 40))
		return -EINVAL;
	pci_lock_rescan_remove();
	e = find_topology();
	if (e) {
		pr_err("m10bar: topology check failed %d\n", e);
		goto out;
	}
	pci_info(rpd, "m10bar: now %pR, moving to %#llx-%#llx%s\n", &rpd->resource[PREF], base,
		 base + NDIE * SLOT_SZ - 1, dry_run ? " (dry run)" : "");
	if (dry_run)
		goto out;

	/* bottom-up: decode off, release the old resources */
	for (i = 0; i < NDIE; i++) {
		pci_read_config_word(die[i], PCI_COMMAND, &cmd[i]);
		pci_write_config_word(die[i], PCI_COMMAND, cmd[i] & ~PCI_COMMAND_MEMORY);
		release_resource(&die[i]->resource[3]);
		release_resource(&die[i]->resource[1]);
	}
	for (i = 0; i < NDIE; i++)
		release_resource(&dsp[i]->resource[PREF]);
	release_resource(&usp->resource[PREF]);
	release_resource(&rpd->resource[PREF]);

	/* top-down: new ranges, claim, program */
	set_range(&rpd->resource[PREF], base, NDIE * SLOT_SZ);
	set_range(&usp->resource[PREF], base, NDIE * SLOT_SZ);
	e = claim(rpd, PREF) ?: claim(usp, PREF);
	if (e)
		goto bad;
	write_pref_window(rpd);
	write_pref_window(usp);
	for (i = 0; i < NDIE; i++) {
		u64 s = base + i * SLOT_SZ;
		set_range(&dsp[i]->resource[PREF], s, SLOT_SZ);
		set_range(&die[i]->resource[1], s, BAR1_SZ);
		set_range(&die[i]->resource[3], s + BAR1_SZ, BAR3_SZ);
		e = claim(dsp[i], PREF) ?: claim(die[i], 1) ?: claim(die[i], 3);
		if (e)
			goto bad;
		write_pref_window(dsp[i]);
		write_bar64(die[i], 1);
		write_bar64(die[i], 3);
		pci_write_config_word(die[i], PCI_COMMAND, cmd[i]);
		pci_info(die[i], "m10bar: BAR1 %pR BAR3 %pR\n", &die[i]->resource[1],
			 &die[i]->resource[3]);
	}
	pr_info("m10bar: done\n");
	goto out;
bad:
	pr_err("m10bar: FAILED midway (%d): resource tree inconsistent, reboot to restore\n", e);
out:
	pci_unlock_rescan_remove();
	pci_dev_put(rpd);
	return e;
}

static void __exit m10bar_exit(void) {}
module_init(m10bar_init);
module_exit(m10bar_exit);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("Move Tesla M10 64-bit windows below 1 TiB");
