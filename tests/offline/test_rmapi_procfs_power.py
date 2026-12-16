"""Golden check of /proc/driver/nvidia/gpus/<bdf>/power (rmapi_node.c nv_rs_proc_gpu_power_show).

The show function and its helpers are compiled as written against a mock seq_file, a mock FADT and the
node table. The output must start with stock 580.178.04 nv_procfs_read_power's text, byte for byte, built
here from its format strings (kernel-open/nvidia/nv-procfs.c) and the values rm_get_power_info gives for
the same state, and nvdriver's own lines must follow it after a blank line.
"""

import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "kernel-open/nvidia/rmapi_node.c"

FUNCTIONS = (
    "nv_rs_idle_pstate_mode_str",
    "nv_rs_platform_supports_s0ix",
    "nv_rs_supported_str",
    "nv_rs_proc_gpu_power_show",
    "nv_rs_rmapi_live_gpu_node_locked",
    "nv_rs_rmapi_set_gcx_support",
)

FIXTURE = r"""
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int64_t s64;
typedef struct { int counter; } atomic_t;
typedef struct { s64 counter; } atomic64_t;
#define atomic_read(a) ((a)->counter)
#define atomic_set(a, v) ((a)->counter = (v))
#define atomic64_read(a) ((a)->counter)
#define atomic64_set(a, v) ((a)->counter = (v))
#define spin_lock_irqsave(lock, flags) ((void)(lock), (flags) = 0)
#define spin_unlock_irqrestore(lock, flags) ((void)(lock), (void)(flags))

#define CONFIG_ACPI 1
#define ACPI_FADT_LOW_POWER_S0 (1u << 21) /* include/acpi/actbl.h */
static struct { u32 flags; } acpi_gbl_FADT;

#define NV_RS_RMAPI_MAX_GPUS 4
%(defines)s
struct nv_rs_rmapi_gpu_node {
    bool live;
    u32 gpu_id;
    atomic_t gcx_support;
    atomic_t idle_pstate_mode;
    atomic64_t idle_pstate_transitions;
    atomic64_t idle_pstate_total_secs;
    atomic64_t power_cap_mw;
};
static struct nv_rs_rmapi_gpu_node nv_rs_rmapi_gpu_nodes[NV_RS_RMAPI_MAX_GPUS];
static int nv_rs_rmapi_gpu_dev_lock;
static bool idle_pstate;
static bool nv_rs_idle_pstate(void) { return idle_pstate; }

struct seq_file { void *private; char buf[4096]; size_t len; };
static void seq_puts(struct seq_file *m, const char *s)
{
    size_t n = strlen(s);
    memcpy(m->buf + m->len, s, n);
    m->len += n;
}
__attribute__((format(printf, 2, 3)))
static void seq_printf(struct seq_file *m, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    m->len += (size_t)vsnprintf(m->buf + m->len, sizeof(m->buf) - m->len, fmt, ap);
    va_end(ap);
}
"""

MAIN = r"""
static void show(struct nv_rs_rmapi_gpu_node *node)
{
    struct seq_file m = { .private = node };
    nv_rs_proc_gpu_power_show(&m, NULL);
    fwrite(m.buf, 1, m.len, stdout);
    fputs("\x1e", stdout);
}

int main(void)
{
    struct nv_rs_rmapi_gpu_node *node = &nv_rs_rmapi_gpu_nodes[1];

    node->live = true;
    node->gpu_id = 0x100;
    nv_rs_rmapi_gpu_nodes[2].gpu_id = 0x200;
    /* 0: a GPU without a GSP-RM static config, no S0 idle in the FADT */
    show(node);
    /* 1: GC6 and GC-OFF, S0 idle, a power cap and a running idle governor */
    acpi_gbl_FADT.flags = ACPI_FADT_LOW_POWER_S0 | 1u;
    nv_rs_rmapi_set_gcx_support(0x100, true, true);
    idle_pstate = true;
    atomic_set(&node->idle_pstate_mode, 1);
    atomic64_set(&node->idle_pstate_transitions, 7);
    atomic64_set(&node->idle_pstate_total_secs, 42);
    atomic64_set(&node->power_cap_mw, 35250);
    show(node);
    /* 2: GC-OFF only; FADT flags without LOW_POWER_S0 */
    acpi_gbl_FADT.flags = ~ACPI_FADT_LOW_POWER_S0;
    nv_rs_rmapi_set_gcx_support(0x100, false, true);
    show(node);
    /* 3: a GPU that is not live is not updated */
    nv_rs_rmapi_set_gcx_support(0x200, true, true);
    show(&nv_rs_rmapi_gpu_nodes[2]);
    /* 4: GC6 only */
    nv_rs_rmapi_set_gcx_support(0x100, true, false);
    show(node);
    return 0;
}
"""


def stock(gc6, gcoff, s0ix_platform):
    """nv_procfs_read_power of 580.178.04, with rm_get_power_info's values for this driver: RTD3 never enabled
    ("Not supported"), GC-OFF never entered ("Active"), s0ix_pm_enabled clear ("Disabled"), NVPCF
    GET_SUPPORTED answered NOT_SUPPORTED ("Not Supported")."""
    supported = lambda b: "Supported" if b else "Not Supported"
    return (
        "Runtime D3 status:          %s\n" % "Not supported"
        + "Video Memory:               %s\n\n" % "Active"
        + "GPU Hardware Support:\n"
        + " Video Memory Self Refresh: %s\n" % supported(gc6)
        + " Video Memory Off:          %s\n\n" % supported(gcoff)
        + "S0ix Power Management:\n"
        + " Platform Support:          %s\n" % supported(s0ix_platform)
        + " Status:                    %s\n\n" % "Disabled"
        + "Notebook Dynamic Boost:     %s\n" % "Not Supported"
    )


def extras(governor, transitions, seconds, cap):
    return (
        "\nIdle P-State Governor:      %s\n" % governor
        + "Idle P-State Transitions:   %d\n" % transitions
        + "Idle P-State Total Seconds: %d\n" % seconds
        + "Power Limit Override:       %s\n" % cap
    )


def function(source, name):
    match = re.search(rf"(?m)^[^\n;{{}}]*\b{name}\([^;\n]*\)\n\{{[\s\S]*?\n\}}", source)
    if match is None:
        raise AssertionError(f"{name} not found in {SOURCE.name}")
    return match.group()


class ProcfsPowerTest(unittest.TestCase):
    def test_power_matches_stock_then_nvdriver_lines(self):
        source = SOURCE.read_text()
        defines = "\n".join(re.findall(r"(?m)^#define NV_RS_RMAPI_GCX_\w+ .*$", source))
        self.assertEqual(defines.count("#define"), 2)
        program = "\n".join(
            [FIXTURE % {"defines": defines}] + [function(source, name) for name in FUNCTIONS] + [MAIN]
        )
        out = ROOT / "target/procfs-power"
        out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out) as work:
            src = Path(work) / "procfs-power.c"
            binary = Path(work) / "procfs-power"
            src.write_text(program)
            subprocess.run(
                [os.environ.get("CC", "cc"), "-std=gnu11", "-Wall", "-Wextra", "-Werror", src, "-o", binary],
                check=True,
            )
            shown = subprocess.run([binary], check=True, timeout=5, capture_output=True, text=True).stdout
        cases = shown.split("\x1e")[:-1]
        default = extras("disabled", 0, 0, "Default")
        running = extras("low-power", 7, 42, "35.250 W (35250 mW)")
        self.assertEqual(
            cases,
            [
                stock(False, False, False) + default,
                stock(True, True, True) + running,
                stock(False, True, False) + running,
                stock(False, False, False) + extras("active", 0, 0, "Default"),
                stock(True, False, False) + running,
            ],
        )


if __name__ == "__main__":
    unittest.main()
