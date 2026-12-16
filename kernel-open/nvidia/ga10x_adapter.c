// SPDX-License-Identifier: MIT
/* Linux services for the GA10x GSP-RM client (src/nvidia/kernel/ga10x_*.rs): log lines, a sleeping wait, PCI facts
 * and config space, a BAR0 fill, the CPU clocks, the caller's credentials, module parameters. No GPU logic lives here. */
#include <linux/acpi.h>
#include <linux/capability.h>
#include <linux/delay.h>
#include <linux/fs.h>
#include <linux/io.h>
#include <linux/ktime.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/namei.h>
#include <linux/pci.h>
#include <linux/sched.h>
#include <linux/slab.h>
#include <linux/timekeeping.h>
#include <linux/utsname.h>
#include <linux/version.h>
#include <linux/vgaarb.h>
#ifdef NV_RS_HAVE_VIDEO_IS_PRIMARY_DEVICE
#include <asm/video.h>
#endif
#ifdef CONFIG_X86
#include <asm/processor.h>
#include <asm/tsc.h>
#endif
#include "pci_adapter.h"
#include "rmapi_node.h"

static int gsp_passthru = -1;
module_param(gsp_passthru, int, 0444);
MODULE_PARM_DESC(gsp_passthru, "GspSystemInfo.bIsPassthru: -1 = detect (default; x86 hypervisor flag, 0 on other architectures), 0 or 1 = force");

static bool ga10x_gsp = true;
module_param(ga10x_gsp, bool, 0444);
MODULE_PARM_DESC(ga10x_gsp, "GA10x: boot GSP-RM and run the kernel-side RM in ga10x*.rs; 0 = gsp_bringup's own path (default: 1)");
static bool ga10x_events = true;
module_param(ga10x_events, bool, 0444);
MODULE_PARM_DESC(ga10x_events, "GA10x and GV100: RM events from the engines' non-stall interrupts (default: 1)");
static bool gsp_route_trace;
module_param(gsp_route_trace, bool, 0644);
MODULE_PARM_DESC(gsp_route_trace, "Log GA10x GSP-RM routing: controls, mirrored allocs and frees (default: 0)");

static char *ga10x_gsp_rm = "580";
module_param(ga10x_gsp_rm, charp, 0444);
MODULE_PARM_DESC(ga10x_gsp_rm, "GA10x path: GSP-RM release to boot. 580 (580.178.04, default); a release with a "
                 "compiled-in driver profile (e.g. 615.71.09, firmware nvidia/<release>/{gsp,ucodes}_ga10x.bin); "
                 "its major (615: the newest profile of it); or auto (the newest profile whose firmware is "
                 "installed). Also selects that release's userspace interface. See docs/DRIVER_PROFILES.md");

bool nv_rs_ga10x_gsp_enabled(void);
bool nv_rs_ga10x_gsp_enabled(void)
{
    return ga10x_gsp;
}

const char *nv_rs_ga10x_gsp_rm(void);
const char *nv_rs_ga10x_gsp_rm(void)
{
    const char *want = ga10x_gsp_rm ? ga10x_gsp_rm : "580";

    /* a driver profile is a GSP-RM release of the ga10x_gsp=1 path: without that path no GPU boots it, so its
     * userspace interface is not selected either */
    if (!ga10x_gsp && strcmp(want, "580") != 0) {
        pr_warn("nvidia_rs: ga10x_gsp_rm=%s needs ga10x_gsp=1; keeping 580.178.04\n", want);
        return "580";
    }
    return want;
}

/* firmware_class.path (the loader's custom first search directory, empty when unset) into buf; false when unset or
 * unreadable */
static bool nv_rs_fw_custom_path(char *buf, size_t len)
{
    struct file *f;
    loff_t pos = 0;
    ssize_t n;

    f = filp_open("/sys/module/firmware_class/parameters/path", O_RDONLY, 0);
    if (IS_ERR(f))
        return false;
    n = kernel_read(f, buf, len - 1, &pos);
    filp_close(f, NULL);
    if (n <= 0)
        return false;
    buf[n] = '\0';
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '/'))
        buf[--n] = '\0';
    return n > 0;
}

/* Whether a firmware file (path below the firmware directory, NUL-terminated) is installed, for
 * ga10x_gsp_rm=auto, without loading it. The directories are the ones request_firmware() reads directly, in its
 * order (fw_path[] of drivers/base/firmware_loader/main.c): firmware_class.path when set, then
 * /lib/firmware/updates/<release>, /lib/firmware/updates, /lib/firmware/<release>, /lib/firmware. Each is tried
 * with the file itself and the compressed forms this kernel's loader decompresses (.zst with
 * CONFIG_FW_LOADER_COMPRESS_ZSTD, .xz with CONFIG_FW_LOADER_COMPRESS_XZ, or with CONFIG_FW_LOADER_COMPRESS before
 * 5.19, which meant XZ only). */
bool nv_rs_firmware_installed(const u8 *name);
bool nv_rs_firmware_installed(const u8 *name)
{
    static const char *const suffixes[] = {
        "",
#if defined(CONFIG_FW_LOADER_COMPRESS_ZSTD)
        ".zst",
#endif
#if defined(CONFIG_FW_LOADER_COMPRESS_XZ) || \
    (defined(CONFIG_FW_LOADER_COMPRESS) && LINUX_VERSION_CODE < KERNEL_VERSION(5, 19, 0))
        ".xz",
#endif
    };
    const char *release = init_utsname()->release;
    char *full, *custom;
    struct path path;
    bool found = false;
    size_t i, j;

    if (!name || !name[0])
        return false;
    full = kmalloc(PATH_MAX, GFP_KERNEL);
    custom = kmalloc(PATH_MAX, GFP_KERNEL);
    if (!full || !custom) {
        kfree(full);
        kfree(custom);
        return false;
    }
    if (!nv_rs_fw_custom_path(custom, PATH_MAX))
        custom[0] = '\0';
    for (i = 0; i < 5 && !found; i++) {
        for (j = 0; j < ARRAY_SIZE(suffixes) && !found; j++) {
            int n;

            switch (i) {
            case 0:
                if (!custom[0])
                    continue;
                n = snprintf(full, PATH_MAX, "%s/%s%s", custom, (const char *)name, suffixes[j]);
                break;
            case 1:
                n = snprintf(full, PATH_MAX, "/lib/firmware/updates/%s/%s%s", release, (const char *)name,
                             suffixes[j]);
                break;
            case 2:
                n = snprintf(full, PATH_MAX, "/lib/firmware/updates/%s%s", (const char *)name, suffixes[j]);
                break;
            case 3:
                n = snprintf(full, PATH_MAX, "/lib/firmware/%s/%s%s", release, (const char *)name, suffixes[j]);
                break;
            default:
                n = snprintf(full, PATH_MAX, "/lib/firmware/%s%s", (const char *)name, suffixes[j]);
                break;
            }
            if (n >= PATH_MAX)
                continue;
            if (kern_path(full, LOOKUP_FOLLOW, &path) == 0) {
                found = d_is_reg(path.dentry);
                path_put(&path);
            }
        }
    }
    kfree(custom);
    kfree(full);
    return found;
}

bool nv_rs_ga10x_events_enabled(void);
bool nv_rs_ga10x_events_enabled(void)
{
    return ga10x_events;
}

bool nv_rs_ga10x_route_trace(void);
bool nv_rs_ga10x_route_trace(void)
{
    return READ_ONCE(gsp_route_trace);
}

/* "ga10x: <what> a b c d" (hex), on the GPU's device when there is one */
void nv_rs_ga10x_note(struct nv_rs_pci *pci, const char *what, u64 a, u64 b, u64 c, u64 d);
void nv_rs_ga10x_note(struct nv_rs_pci *pci, const char *what, u64 a, u64 b, u64 c, u64 d)
{
    struct device *dev = pci ? nv_rs_pci_device(pci) : NULL;

    if (dev)
        dev_info(dev, "ga10x: %s %llx %llx %llx %llx\n", what, a, b, c, d);
    else
        pr_info("nvidia_rs: ga10x: %s %llx %llx %llx %llx\n", what, a, b, c, d);
}

void nv_rs_ga10x_error(struct nv_rs_pci *pci, const char *what, u64 a, u64 b, u64 c, u64 d);
void nv_rs_ga10x_error(struct nv_rs_pci *pci, const char *what, u64 a, u64 b, u64 c, u64 d)
{
    struct device *dev = pci ? nv_rs_pci_device(pci) : NULL;

    if (dev)
        dev_err(dev, "ga10x: %s %llx %llx %llx %llx\n", what, a, b, c, d);
    else
        pr_err("nvidia_rs: ga10x: %s %llx %llx %llx %llx\n", what, a, b, c, d);
}

/* a message with three numbers and a text from the GPU (GSP-RM's error log) */
void nv_rs_ga10x_text(struct nv_rs_pci *pci, const char *what, u32 a, u32 b, u32 c, const u8 *text, u32 len);
void nv_rs_ga10x_text(struct nv_rs_pci *pci, const char *what, u32 a, u32 b, u32 c, const u8 *text, u32 len)
{
    struct device *dev = pci ? nv_rs_pci_device(pci) : NULL;

    if (!text)
        len = 0;
    if (dev)
        dev_err(dev, "ga10x: %s %u %u %u: %.*s\n", what ? what : "", a, b, c,
                (int)min_t(u32, len, 256), text ? (const char *)text : "");
}

/* one stock-format "NVRM: Xid (PCI:...): ..." line (krcReportXid), built and rate-limited per GPU by gsp_xid.rs */
void nv_rs_ga10x_xid(const u8 *line, u32 len);
void nv_rs_ga10x_xid(const u8 *line, u32 len)
{
    if (line && len)
        pr_err("%.*s\n", (int)min_t(u32, len, 512), (const char *)line);
}

/* process context only */
void nv_rs_os_sleep_us(u32 us);
void nv_rs_os_sleep_us(u32 us)
{
    if (us < 10)
        udelay(us);
    else if (us <= 20000)
        usleep_range(us, us + us / 4);
    else
        msleep(DIV_ROUND_UP(us, 1000));
}

/* Read-only facts for gpu/bar_admission.rs. The caller retains the PCI lease;
 * these values do not acquire ownership or establish physical BAR decoding. */
struct nv_rs_bar_range { u64 start, bus, bytes, flags; };
struct nv_rs_bar_resources {
    struct nv_rs_bar_range bars[3], parents[2];
    u32 domain, bdf, identity, subsystem;
    u64 mapped_bar0[2];
};

int nv_rs_ga10x_pci_identity(struct nv_rs_pci *pci, u32 *identity);
int nv_rs_ga10x_pci_identity(struct nv_rs_pci *pci, u32 *identity)
{
    struct pci_dev *pdev = pci ? nv_rs_pci_pdev(pci) : NULL;

    if (!pdev || !identity || nv_rs_pci_is_removed(pci))
        return -ENODEV;
    *identity = pdev->vendor | ((u32)pdev->device << 16);
    return 0;
}

int nv_rs_ga10x_bar_resources(struct nv_rs_pci *pci, struct nv_rs_bar_resources *out);
int nv_rs_ga10x_bar_resources(struct nv_rs_pci *pci, struct nv_rs_bar_resources *out)
{
    struct pci_dev *pdev = pci ? nv_rs_pci_pdev(pci) : NULL;
    unsigned int i;
    u64 mapped;

    if (!pdev || !out || nv_rs_pci_is_removed(pci) || !pdev->bus)
        return -ENODEV;
    memset(out, 0, sizeof(*out));
    if (nv_rs_pci_bar0_info(pci, &mapped, &out->mapped_bar0[0], &out->mapped_bar0[1]) || !mapped)
        return -EIO;
    out->domain = pci_domain_nr(pdev->bus);
    out->bdf = pci_dev_id(pdev);
    out->identity = pdev->vendor | ((u32)pdev->device << 16);
    out->subsystem = pdev->subsystem_vendor | ((u32)pdev->subsystem_device << 16);
    for (i = 0; i < ARRAY_SIZE(out->bars); i++) {
        int index = nv_rs_pci_bar_index(pdev, i);
        struct resource *parent;

        out->bars[i].start = pci_resource_start(pdev, index);
        out->bars[i].bus = pci_bus_address(pdev, index);
        out->bars[i].bytes = pci_resource_len(pdev, index);
        out->bars[i].flags = pci_resource_flags(pdev, index);
        if (!i)
            continue;
        parent = pdev->resource[index].parent;
        if (!parent || parent != pci_find_parent_resource(pdev, &pdev->resource[index]) ||
            parent->end < parent->start)
            return -EIO;
        out->parents[i - 1].start = parent->start;
        out->parents[i - 1].bytes = resource_size(parent);
        out->parents[i - 1].flags = parent->flags;
    }
    if (out->mapped_bar0[0] != out->bars[0].start || out->mapped_bar0[1] != out->bars[0].bytes)
        return -EIO;
    return nv_rs_pci_is_removed(pci) ? -ENODEV : 0;
}

struct nv_rs_ga10x_pci_info {
    u64 bar[6];
    u64 bar_len[6];
    u32 io_bars;
    u16 vendor, device, subsystem_vendor, subsystem_device;
    u8 revision, flr_supported, bar0_64b, behind_bridge;
    u32 dev_id;
    u64 max_user_va;
    u64 page_size;
    u32 domain;
    u32 link_cap;
    u32 hypervisor_type;
    u8 is_passthru;
    u8 oor_arch;
    u8 upstream_l0s_unsupported;
    u8 upstream_l1_unsupported;
    u8 upstream_address_valid;
    u8 fhb_revision_id;
    u16 fhb_device_id;
    u16 fhb_vendor_id;
    u16 fhb_subdevice_id;
    u16 fhb_subvendor_id;
    u8 primary_vga;
    u8 pad2[5];
    u64 console_fb_size;
    u32 pf0_device_control2;
    u32 chipset_l1ss_enable;
    u32 pcie_atomics_cpl_dev_cap_mask;
    u32 pad3;
    u64 pcie_atomics_op_mask;
};
static_assert(sizeof(struct nv_rs_ga10x_pci_info) == 200,
              "struct nv_rs_ga10x_pci_info must match Rust PciInfo (200 bytes)");

/* Match 580.178.04 hypervisor.c:_hypervisorDetection_HVM & nv-hypervisor.h:
 * 0 = XEN, 1 = VMWARE, 2 = HYPERV, 3 = KVM, 4 = OS_HYPERVISOR_UNKNOWN (bare metal). */
static u32 nv_rs_ga10x_detect_hypervisor(void)
{
#ifdef CONFIG_X86
    u32 base, leaf = 0, detected = 4u;
    if (!boot_cpu_has(X86_FEATURE_HYPERVISOR))
        return 4u;
    for (base = 0x40000000u; base < 0x40001000u; base += 0x100u) {
        u32 eax = 0, sig[3] = { 0, 0, 0 };
        cpuid(base, &eax, &sig[0], &sig[1], &sig[2]);
        if (memcmp(sig, "XenVMMXenVMM", 12) == 0 && base > leaf) {
            leaf = base;
            detected = 0u;
        } else if (memcmp(sig, "VMwareVMware", 12) == 0 && base > leaf) {
            leaf = base;
            detected = 1u;
        } else if (memcmp(sig, "Microsoft Hv", 12) == 0 && base > leaf) {
            leaf = base;
            detected = 2u;
        } else if (memcmp(sig, "KVMKVMKVM\0\0\0", 12) == 0 && base > leaf) {
            leaf = base;
            detected = 3u;
        }
    }
    return detected;
#else
    return 4u;
#endif
}

int nv_rs_ga10x_pci_info(struct nv_rs_pci *pci, struct nv_rs_ga10x_pci_info *out);
int nv_rs_ga10x_pci_info(struct nv_rs_pci *pci, struct nv_rs_ga10x_pci_info *out)
{
    struct pci_dev *pdev = pci ? nv_rs_pci_pdev(pci) : NULL;
    struct pci_dev *fhb = NULL;
    u16 cmd = 0;
    u32 devcap = 0;
    int i;

    if (!pdev || !out)
        return -ENODEV;
    memset(out, 0, sizeof(*out));
    pci_read_config_word(pdev, PCI_COMMAND, &cmd);
    for (i = 0; i < 6; i++) {
        out->bar[i] = pci_resource_start(pdev, i);
        out->bar_len[i] = pci_resource_len(pdev, i);
        if ((pci_resource_flags(pdev, i) & IORESOURCE_IO) && (cmd & PCI_COMMAND_IO))
            out->io_bars |= 1u << i;
    }
    /* bar[1] and bar[3] are GPU BAR1 and BAR3, wherever a 64-bit BAR0 puts them. */
    out->bar[1] = pci_resource_start(pdev, nv_rs_pci_bar_index(pdev, 1));
    out->bar_len[1] = pci_resource_len(pdev, nv_rs_pci_bar_index(pdev, 1));
    out->bar[3] = pci_resource_start(pdev, nv_rs_pci_bar_index(pdev, 2));
    out->bar_len[3] = pci_resource_len(pdev, nv_rs_pci_bar_index(pdev, 2));
    out->vendor = pdev->vendor;
    out->device = pdev->device;
    out->subsystem_vendor = pdev->subsystem_vendor;
    out->subsystem_device = pdev->subsystem_device;
    out->revision = pdev->revision;
    if (pcie_capability_read_dword(pdev, PCI_EXP_DEVCAP, &devcap) == 0)
        out->flr_supported = (devcap & PCI_EXP_DEVCAP_FLR) ? 1u : 0u;
    out->bar0_64b = (pci_resource_flags(pdev, 0) & IORESOURCE_MEM_64) ? 1u : 0u;
    if (pdev->bus && pdev->bus->self) {
        struct pci_dev *bridge = pdev->bus->self;
        bool intervening_bridge =
            !pci_is_pcie(bridge) || (pci_pcie_type(bridge) != PCI_EXP_TYPE_ROOT_PORT);
        out->behind_bridge = 1u;
        out->upstream_address_valid = 1u;
        /* Match chipset_pcie.c:1313-1356: only derive upstream ASPM disable flags
         * when an intervening bridge/switch separates the root port from the GPU. */
        if (intervening_bridge) {
            u32 up_lnkcap = 0;
            if (pcie_capability_read_dword(bridge, PCI_EXP_LNKCAP, &up_lnkcap) == 0) {
                out->upstream_l0s_unsupported = (up_lnkcap & 0x400u) ? 0u : 1u;
                out->upstream_l1_unsupported = (up_lnkcap & 0x800u) ? 0u : 1u;
            } else {
                out->upstream_l0s_unsupported = 1u;
                out->upstream_l1_unsupported = 1u;
            }
        }
    }
    fhb = pci_get_domain_bus_and_slot(pci_domain_nr(pdev->bus), 0, PCI_DEVFN(0, 0));
    if (fhb) {
        out->fhb_device_id = fhb->device;
        out->fhb_vendor_id = fhb->vendor;
        out->fhb_subdevice_id = fhb->subsystem_device;
        out->fhb_subvendor_id = fhb->subsystem_vendor;
        out->fhb_revision_id = fhb->revision;
        pci_dev_put(fhb);
    }
    out->dev_id = pci_dev_id(pdev);
    out->max_user_va = TASK_SIZE;
    out->page_size = PAGE_SIZE;
    out->domain = (u32)pci_domain_nr(pdev->bus);
    pcie_capability_read_dword(pdev, PCI_EXP_LNKCAP, &out->link_cap);
    /* Match Stock kernel_bif.c / kernel_bif_gh100.c / kernel_bif_gb100.c / chipset_pcie.c:
     * collect PF0 Device Control 2 (32-bit config dword), root-port L1SS Control 1,
     * GPU PCIe completer atomics capability mask, and read-only requester atomics op mask. */
    if (pci_is_pcie(pdev)) {
        int pcie_cap = pci_pcie_cap(pdev);
        u32 devcap2 = 0;
        struct pci_dev *rp;

        if (pcie_cap > 0) {
            u32 devctl2 = 0;
            if (pci_read_config_dword(pdev, pcie_cap + PCI_EXP_DEVCTL2, &devctl2) == 0)
                out->pf0_device_control2 = devctl2;
        }
        if (pcie_capability_read_dword(pdev, PCI_EXP_DEVCAP2, &devcap2) == 0) {
            u32 cpl = 0;
            if (devcap2 & PCI_EXP_DEVCAP2_ATOMIC_COMP32)
                cpl |= (1u << 0) | (1u << 2) | (1u << 4); /* FETCHADD_32 | SWAP_32 | CAS_32 */
            if (devcap2 & PCI_EXP_DEVCAP2_ATOMIC_COMP64)
                cpl |= (1u << 1) | (1u << 3) | (1u << 5); /* FETCHADD_64 | SWAP_64 | CAS_64 */
            if (devcap2 & PCI_EXP_DEVCAP2_ATOMIC_COMP128)
                cpl |= (1u << 6); /* CAS_128 */
            out->pcie_atomics_cpl_dev_cap_mask = cpl;
        }
        rp = pcie_find_root_port(pdev);
        if (rp) {
#ifdef PCI_EXT_CAP_ID_L1SS
            int l1ss = pci_find_ext_capability(rp, PCI_EXT_CAP_ID_L1SS);
            if (l1ss > 0) {
                u32 l1ss_ctl1 = 0;
                if (pci_read_config_dword(rp, l1ss + PCI_L1SS_CTL1, &l1ss_ctl1) == 0)
                    out->chipset_l1ss_enable = l1ss_ctl1;
            }
#endif
#ifndef PCI_EXP_DEVCTL2_ATOMIC_EGRESS_BLOCK
#define PCI_EXP_DEVCTL2_ATOMIC_EGRESS_BLOCK 0x0080
#endif
            if (out->pf0_device_control2 & PCI_EXP_DEVCTL2_ATOMIC_REQ) {
                bool routing_ok = true;
                struct pci_dev *up = pci_upstream_bridge(pdev);

                /* Verify every intervening switch/bridge supports PCIe AtomicOp routing
                 * and does not block AtomicOp egress. */
                while (up && up != rp) {
                    u32 br_devcap2 = 0;
                    u16 br_devctl2 = 0;

                    if (!pci_is_pcie(up) ||
                        pcie_capability_read_dword(up, PCI_EXP_DEVCAP2, &br_devcap2) != 0 ||
                        !(br_devcap2 & PCI_EXP_DEVCAP2_ATOMIC_ROUTE) ||
                        pcie_capability_read_word(up, PCI_EXP_DEVCTL2, &br_devctl2) != 0 ||
                        (br_devctl2 & PCI_EXP_DEVCTL2_ATOMIC_EGRESS_BLOCK)) {
                        routing_ok = false;
                        break;
                    }
                    up = pci_upstream_bridge(up);
                }
                if (routing_ok) {
                    u32 rp_devcap2 = 0;

                    if (pcie_capability_read_dword(rp, PCI_EXP_DEVCAP2, &rp_devcap2) == 0) {
                        u64 op = 0;
                        if (rp_devcap2 & PCI_EXP_DEVCAP2_ATOMIC_COMP32)
                            op |= (1ULL << 0); /* OS_PCIE_CAP_MASK_REQ_ATOMICS_32 */
                        if (rp_devcap2 & PCI_EXP_DEVCAP2_ATOMIC_COMP64)
                            op |= (1ULL << 1); /* OS_PCIE_CAP_MASK_REQ_ATOMICS_64 */
                        if (rp_devcap2 & PCI_EXP_DEVCAP2_ATOMIC_COMP128)
                            op |= (1ULL << 2); /* OS_PCIE_CAP_MASK_REQ_ATOMICS_128 */
                        out->pcie_atomics_op_mask = op;
                    }
                }
            }
        }
    }
#if defined(CONFIG_X86_64)
    out->oor_arch = 0u; /* OOR_ARCH_X86_64 */
#elif defined(CONFIG_ARM64)
    out->oor_arch = 3u; /* OOR_ARCH_AARCH64 */
#else
    out->oor_arch = 4u; /* OOR_ARCH_NONE */
#endif
    out->hypervisor_type = nv_rs_ga10x_detect_hypervisor();
#ifdef CONFIG_X86
    out->is_passthru = boot_cpu_has(X86_FEATURE_HYPERVISOR) ? 1u : 0u;
#endif
    if (gsp_passthru >= 0)
        out->is_passthru = gsp_passthru != 0;
    out->primary_vga = nv_rs_rmapi_primary_vga(pdev) ? 1u : 0u;
    out->console_fb_size = nv_rs_rmapi_console_size(pdev);
    return 0;
}

/* Populate GspSystemInfo.acpiMethodData (0xa0..0x344) and bIsPrimary (0x380),
 * matching Linux nouveau r570_gsp_acpi_info / r570_gsp_set_system_info for
 * mobile/Optimus GPUs. */
static int gsp_primary = -1;
module_param(gsp_primary, int, 0444);
MODULE_PARM_DESC(gsp_primary, "GspSystemInfo.bIsPrimary: -1 = detect (default), 0 or 1 = force");

static bool nv_rs_ga10x_is_primary(struct pci_dev *pdev)
{
    if (gsp_primary >= 0)
        return gsp_primary != 0;
#ifdef NV_RS_HAVE_VIDEO_IS_PRIMARY_DEVICE
    return video_is_primary_device(&pdev->dev);
#else
    /* before 6.9 (asm/video.h): the VGA arbiter's default device (NULL without CONFIG_VGA_ARB) */
    return vga_default_device() == pdev;
#endif
}

void nv_rs_ga10x_fill_acpi_sysinfo(struct nv_rs_pci *pci, u8 *sysinfo, u32 len);
void nv_rs_ga10x_fill_acpi_sysinfo(struct nv_rs_pci *pci, u8 *sysinfo, u32 len)
{
    struct pci_dev *pdev = pci ? nv_rs_pci_pdev(pci) : NULL;
    u8 primary;

    if (!pdev || !sysinfo || len < 0x3a8u)
        return;

    primary = nv_rs_ga10x_is_primary(pdev) ? 1u : 0u;
    sysinfo[0x380] = primary;

#if defined(CONFIG_ACPI) && defined(CONFIG_X86)
    {
        acpi_handle handle = ACPI_HANDLE(&pdev->dev);
        u32 dod_status = 0xffffu, dod_len = 0;
        u32 jt_status = 0xffffu, jt_caps = 0;
        u32 opt_status = 0xffffu, opt_caps = 0;

        if (handle) {
            struct acpi_buffer dod_out = { ACPI_ALLOCATE_BUFFER, NULL };
            acpi_status ast;
            static const guid_t jt_guid = GUID_INIT(
                0xCBECA351u, 0x067Bu, 0x4924u,
                0x9Cu, 0xBDu, 0xB4u, 0x6Bu, 0x00u, 0xB8u, 0x6Fu, 0x34u);
            static const guid_t nvop_guid = GUID_INIT(
                0xA486D8F8u, 0x0BDAu, 0x471Bu,
                0xA7u, 0x2Bu, 0x60u, 0x42u, 0xA6u, 0xB5u, 0xBEu, 0xE0u);
            union acpi_object argv4;
            union acpi_object *obj;
            u32 in_buf;

            /* acpiMethodData.bValid */
            sysinfo[0x0a0] = 1u;

            /* dodMethodData at 0x0a4: { status(4), acpiIdListLen(4), acpiIdList[16](64) } */
            ast = acpi_evaluate_object(handle, "_DOD", NULL, &dod_out);
            if (ACPI_SUCCESS(ast) && dod_out.pointer) {
                union acpi_object *dod = dod_out.pointer;
                if (dod->type == ACPI_TYPE_PACKAGE && dod->package.count <= 16 &&
                    (!dod->package.count || dod->package.elements)) {
                    u32 i;
                    bool ok = true;
                    for (i = 0; i < dod->package.count; i++) {
                        u32 id;
                        if (dod->package.elements[i].type != ACPI_TYPE_INTEGER) {
                            ok = false;
                            break;
                        }
                        id = (u32)dod->package.elements[i].integer.value;
                        memcpy(sysinfo + 0x0ac + i * 4, &id, sizeof(id));
                        dod_len += 4;
                    }
                    if (ok) {
                        dod_status = 0;
                    } else {
                        /* no partial list: status says invalid, and the ids written so far go */
                        memset(sysinfo + 0x0ac, 0, 16 * 4);
                        dod_len = 0;
                    }
                }
                kfree(dod_out.pointer);
            }
            memcpy(sysinfo + 0x0a4, &dod_status, sizeof(dod_status));
            memcpy(sysinfo + 0x0a8, &dod_len, sizeof(dod_len));

            /* jtMethodData at 0x0ec: { status(4), jtCaps(4), jtRevId(2), bSBIOSCaps(1) } */
            in_buf = 0;
            argv4.buffer.type = ACPI_TYPE_BUFFER;
            argv4.buffer.length = sizeof(in_buf);
            argv4.buffer.pointer = (u8 *)&in_buf;
            obj = acpi_evaluate_dsm(handle, &jt_guid, 0x103u, 0x1u, &argv4);
            if (obj) {
                if (obj->type == ACPI_TYPE_BUFFER && obj->buffer.length == 4 &&
                    obj->buffer.pointer) {
                    u16 rev;
                    jt_status = 0;
                    memcpy(&jt_caps, obj->buffer.pointer, sizeof(jt_caps));
                    rev = (u16)((jt_caps & 0xfff00000u) >> 20);
                    memcpy(sysinfo + 0x0f0, &jt_caps, sizeof(jt_caps));
                    memcpy(sysinfo + 0x0f4, &rev, sizeof(rev));
                    /* Match gpuSetGC6SBIOSCapabilities_IMPL: JT_ENABLED bit 0 and rev 1.03/2.00 */
                    sysinfo[0x0f6] = ((jt_caps & 1u) != 0 && (rev == 0x103u || rev == 0x200u)) ? 1u : 0u;
                }
                ACPI_FREE(obj);
            }
            memcpy(sysinfo + 0x0ec, &jt_status, sizeof(jt_status));

            /* capsMethodData at 0x33c: { status(4), optimusCaps(4) } */
            if (acpi_check_dsm(handle, &nvop_guid, 0x100u, BIT_ULL(0x1a))) {
                in_buf = 0;
                argv4.buffer.type = ACPI_TYPE_BUFFER;
                argv4.buffer.length = sizeof(in_buf);
                argv4.buffer.pointer = (u8 *)&in_buf;
                obj = acpi_evaluate_dsm(handle, &nvop_guid, 0x100u, 0x1au, &argv4);
                if (obj) {
                    if (obj->type == ACPI_TYPE_BUFFER && obj->buffer.length == 4 &&
                        obj->buffer.pointer) {
                        opt_status = 0;
                        memcpy(&opt_caps, obj->buffer.pointer, sizeof(opt_caps));
                        memcpy(sysinfo + 0x340, &opt_caps, sizeof(opt_caps));
                    }
                    ACPI_FREE(obj);
                }
            }
            memcpy(sysinfo + 0x33c, &opt_status, sizeof(opt_status));

            dev_info(&pdev->dev,
                     "ga10x: ACPI sysinfo: primary=%u dod=%x(n=%u) jt=%x(caps=%x) opt=%x(caps=%x)\n",
                     primary, dod_status, dod_len / 4, jt_status, jt_caps, opt_status, opt_caps);
        }
    }
#endif
}

int nv_rs_ga10x_cfg_read32(struct nv_rs_pci *pci, u32 offset, u32 *value);
int nv_rs_ga10x_cfg_read32(struct nv_rs_pci *pci, u32 offset, u32 *value)
{
    struct pci_dev *pdev = pci ? nv_rs_pci_pdev(pci) : NULL;

    if (!pdev || !value || nv_rs_pci_is_removed(pci))
        return -ENODEV;
    return pcibios_err_to_errno(pci_read_config_dword(pdev, offset, value));
}

static u32 nv_rs_read_pcie_link_ctrl_status(struct pci_dev *dev)
{
    u16 ctl = 0, sta = 0;

    if (!dev)
        return 0;
    if (pcie_capability_read_word(dev, PCI_EXP_LNKCTL, &ctl) != 0)
        return 0;
    if (pcie_capability_read_word(dev, PCI_EXP_LNKSTA, &sta) != 0)
        return 0;
    return ((u32)sta << 16) | (u32)ctl;
}

/* The PCIe Link Capabilities (`PCI_EXP_LNKCAP`) and Link Control/Status
 * (`PCI_EXP_LNKCTL | (PCI_EXP_LNKSTA << 16)`) registers NVIDIA's CPU-RM (580.178.04
 * and 620.73.04) reads for `NV2080_CTRL_CMD_BUS_GET_INFO(_V2)` (`kbifControlGetPCIEInfo`,
 * `kernel_bif.c:1256-1312, 1583-1675`): the GPU's own and, for ROOT/DOWNSTREAM indices
 * without a BR03/BR04, the root port's: `objClFindRootPort` walks the upstream bridges,
 * skipping those without a PCIe capability, until a root port. 0 for a register that
 * cannot be read. Read-only config cycles. */
void nv_rs_ga10x_link_caps(struct nv_rs_pci *pci, u32 *gpu, u32 *root,
                           u32 *gpu_ctrl_status, u32 *root_ctrl_status);
void nv_rs_ga10x_link_caps(struct nv_rs_pci *pci, u32 *gpu, u32 *root,
                           u32 *gpu_ctrl_status, u32 *root_ctrl_status)
{
    struct pci_dev *pdev = pci ? nv_rs_pci_pdev(pci) : NULL;
    struct pci_dev *up;

    if (gpu)
        *gpu = 0;
    if (root)
        *root = 0;
    if (gpu_ctrl_status)
        *gpu_ctrl_status = 0;
    if (root_ctrl_status)
        *root_ctrl_status = 0;
    if (!pdev || nv_rs_pci_is_removed(pci))
        return;
    if (gpu && pcie_capability_read_dword(pdev, PCI_EXP_LNKCAP, gpu) != 0)
        *gpu = 0;
    if (gpu_ctrl_status)
        *gpu_ctrl_status = nv_rs_read_pcie_link_ctrl_status(pdev);
    if (!root && !root_ctrl_status)
        return;
    for (up = pci_upstream_bridge(pdev); up; up = pci_upstream_bridge(up)) {
        if (pci_is_pcie(up) && pci_pcie_type(up) == PCI_EXP_TYPE_ROOT_PORT) {
            if (root && pcie_capability_read_dword(up, PCI_EXP_LNKCAP, root) != 0)
                *root = 0;
            if (root_ctrl_status)
                *root_ctrl_status = nv_rs_read_pcie_link_ctrl_status(up);
            return;
        }
    }
}

int nv_rs_ga10x_cfg_write32(struct nv_rs_pci *pci, u32 offset, u32 value);
int nv_rs_ga10x_cfg_write32(struct nv_rs_pci *pci, u32 offset, u32 value)
{
    struct pci_dev *pdev = pci ? nv_rs_pci_pdev(pci) : NULL;

    if (!pdev || nv_rs_pci_is_removed(pci))
        return -ENODEV;
    return pcibios_err_to_errno(pci_write_config_dword(pdev, offset, value));
}

/* `count` dwords of `value` from BAR0 offset `offset` (zeroing video memory through the BAR0 window) */
int nv_rs_ga10x_bar0_fill32(struct nv_rs_pci *pci, u64 offset, u32 value, u32 count);
int nv_rs_ga10x_bar0_fill32(struct nv_rs_pci *pci, u64 offset, u32 value, u32 count)
{
    return nv_rs_pci_bar0_fill32(pci, offset, value, count);
}

int nv_rs_ga10x_bar0_write_vram_ptes(struct nv_rs_pci *pci, u64 offset, u64 phys_start,
                                     u64 step_bytes, u64 flags, u32 count);
int nv_rs_ga10x_bar0_write_vram_ptes(struct nv_rs_pci *pci, u64 offset, u64 phys_start,
                                     u64 step_bytes, u64 flags, u32 count)
{
    return nv_rs_pci_bar0_write_vram_ptes(pci, offset, phys_start, step_bytes, flags, count);
}

int nv_rs_ga10x_bar0_write_sysmem_ptes(struct nv_rs_pci *pci, u64 offset, const u64 *dmas,
                                       u64 flags, u32 count);
int nv_rs_ga10x_bar0_write_sysmem_ptes(struct nv_rs_pci *pci, u64 offset, const u64 *dmas,
                                       u64 flags, u32 count)
{
    return nv_rs_pci_bar0_write_sysmem_ptes(pci, offset, dmas, flags, count);
}

bool nv_rs_os_capable_admin(void);
bool nv_rs_os_capable_admin(void)
{
    return capable(CAP_SYS_ADMIN);
}

u32 nv_rs_os_tgid(void);
u32 nv_rs_os_tgid(void)
{
    return task_tgid_nr(current);
}

/* CPU clocks for GPU / CPU time correlation: 1 = wall clock (us since the epoch), 2 = TSC, 3 = monotonic raw (ns) */
u64 nv_rs_os_cpu_clock(u32 which);
u64 nv_rs_os_cpu_clock(u32 which)
{
    switch (which) {
    case 1:
        return ktime_get_real_ns() / 1000;
#ifdef CONFIG_X86
    case 2:
        return rdtsc_ordered();
#endif
    case 3:
        return ktime_get_raw_ns();
    default:
        return 0;
    }
}
