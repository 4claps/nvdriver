"""Host check of the attach snapshot loop in rmapi_node.c (nv_rs_rmapi_read_attach_registers).

The loop body is compiled as written against a mock register reader. Only the entry the
Rust side marks optional (node::attach_register_optional: the temperature) may fail and
still publish; it is then passed on as all ones. Any other failed read publishes nothing.
"""

import os
from pathlib import Path
import re
import subprocess
import tempfile

from test_rmapi_workqueues import ROOT, function


FIXTURE = r"""
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

typedef uint32_t u32;
typedef uint64_t u64;
#define U32_MAX UINT32_MAX
#define NV_RS_RMAPI_ATTACH_REGISTERS %(capacity)s

/* node::ATTACH_REGISTERS has 41 entries; the temperature is ATTACH_TEMPERATURE (29). */
#define COUNT 41u
#define TEMPERATURE 29u
#define GPU 3
#define STALE 0xbadf5040u

struct nv_rs_rmapi_gpu_node { int (*read32)(void *cookie, u64 offset, u32 *value); void *cookie; };

static int state, cookie;
static void *nv_rs_rmapi_state = &state;
static bool fails[COUNT];
static unsigned reads, published;
static u32 seen[COUNT];

static u32 offset_of(u32 index) { return 0x20000u + index * 4u; }
static u32 word_of(u32 index) { return 0x5a000000u | index; }

static u32 nv_rs_rmapi_attach_register_count(void) { return COUNT; }
static bool nv_rs_rmapi_gpu_needs_registers(void *node, u32 minor)
{
    assert(node == &state && minor == GPU);
    return true;
}
static u32 nv_rs_rmapi_attach_register(void *node, u32 minor, u32 index, bool *optional)
{
    assert(node == &state && minor == GPU && index < COUNT && optional && !*optional);
    *optional = index == TEMPERATURE;
    return offset_of(index);
}
static int nv_rs_rmapi_gpu_attach_registers(void *node, u32 minor, const u32 *values, u32 count)
{
    assert(node == &state && minor == GPU && count == COUNT);
    memcpy(seen, values, sizeof(seen));
    published++;
    return 0;
}
static int read32(void *c, u64 offset, u32 *value)
{
    u32 index = (u32)((offset - 0x20000u) / 4u);
    assert(c == &cookie && index < COUNT && offset == offset_of(index));
    reads++;
    /* A failed read leaves a stale word behind: the loop must not pass it on. */
    *value = fails[index] ? STALE : word_of(index);
    return fails[index] ? -34 : 0;
}
"""

CHECKS = r"""
static void attach(u32 fail_a, u32 fail_b)
{
    struct nv_rs_rmapi_gpu_node node = { read32, &cookie };
    memset(fails, 0, sizeof(fails));
    memset(seen, 0, sizeof(seen));
    reads = published = 0;
    if (fail_a < COUNT)
        fails[fail_a] = true;
    if (fail_b < COUNT)
        fails[fail_b] = true;
    nv_rs_rmapi_read_attach_registers(&node, GPU);
}

static void assert_published(u32 temperature)
{
    u32 index;
    assert(published == 1 && reads == COUNT);
    for (index = 0; index < COUNT; index++)
        assert(seen[index] == (index == TEMPERATURE ? temperature : word_of(index)));
}

int main(void)
{
    attach(COUNT, COUNT);
    assert_published(word_of(TEMPERATURE));
    /* (a) + (c): a failed temperature read publishes the other words; the temperature is all ones. */
    attach(TEMPERATURE, COUNT);
    assert_published(U32_MAX);
    /* (b): any other failed read publishes nothing, before or after the temperature. */
    attach(0, COUNT);
    assert(published == 0 && reads == 1);
    attach(COUNT - 1, COUNT);
    assert(published == 0 && reads == COUNT);
    attach(TEMPERATURE, TEMPERATURE + 1);
    assert(published == 0 && reads == TEMPERATURE + 2);
    return 0;
}
"""


if __name__ == "__main__":
    rmapi = (ROOT / "kernel-open/nvidia/rmapi_node.c").read_text()
    capacity = re.search(r"(?m)^#define NV_RS_RMAPI_ATTACH_REGISTERS (\d+)$", rmapi).group(1)
    out = ROOT / "target/pci-bridge"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory(dir=out) as work:
        src = Path(tmp) / "rmapi-attach-registers.c"
        binary = Path(work) / "rmapi-attach-registers"
        src.write_text("\n".join((
            FIXTURE % {"capacity": capacity},
            function("rmapi_node.c", "nv_rs_rmapi_read_attach_registers"),
            CHECKS,
        )))
        subprocess.run(
            [os.environ.get("CC", "cc"), "-std=c11", "-Wall", "-Wextra", "-Werror", src, "-o", binary],
            check=True,
        )
        subprocess.run([binary], check=True, timeout=5)
        print("attach snapshot: optional temperature failure publishes all ones; other failures publish nothing")
