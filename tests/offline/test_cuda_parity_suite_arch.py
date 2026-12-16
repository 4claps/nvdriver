#!/usr/bin/env python3
"""Offline tests for the pre-Volta PTX retargeting in tools/cuda_parity_suite.c.

The suite's inline PTX is written for sm_70. These tests build a small harness that includes
the suite source and check that ptx_for_device():
  - leaves the PTX byte-identical on sm_70 and newer (so Volta+ output does not change), and
  - lowers only the `.target` line to the device's own sm_XY on Maxwell/Pascal.
No GPU or CUDA library is needed; the harness never calls main().
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUITE = ROOT / "tools" / "cuda_parity_suite.c"

HARNESS = r"""
#define main parity_suite_main
#include "SUITE_PATH"
#undef main

static int check(const char *name, const char *src, int major, int minor, const char *want_target) {
    char *out = ptx_for_device(src, major, minor);
    int ok = 1;
    if (want_target == NULL) {
        ok = strcmp(out, src) == 0;
    } else {
        size_t n = strlen(src);
        ok = strlen(out) == n && strstr(out, want_target) != NULL && strstr(out, ".target sm_70") == NULL;
        /* every byte outside the two arch digits must be unchanged */
        const char *t = strstr(src, ".target sm_70\n");
        size_t at = t ? (size_t)(t - src) + sizeof(".target sm_") - 1 : 0;
        for (size_t i = 0; ok && i < n; i++)
            if ((i < at || i > at + 1) && out[i] != src[i]) ok = 0;
    }
    printf("%s %d.%d %s\n", name, major, minor, ok ? "ok" : "FAIL");
    free(out);
    return ok;
}

int main(void) {
    const struct { const char *name; const char *src; } ptx[] = {
        {"shmem_atomic", PTX_SHMEM_ATOMIC},
        {"fp64_3d_dynshmem", PTX_FP64_3D_DYNSHMEM},
        {"global_and_tex", PTX_GLOBAL_AND_TEX},
        {"wmma_shfl", PTX_WMMA_SHFL},
    };
    int ok = 1;
    for (size_t i = 0; i < sizeof(ptx) / sizeof(ptx[0]); i++) {
        const char *first = strstr(ptx[i].src, ".target sm_70\n");
        if (!first || strstr(first + 1, ".target ")) {
            printf("%s: expected exactly one .target sm_70 line\n", ptx[i].name);
            ok = 0;
        }
        ok &= check(ptx[i].name, ptx[i].src, 7, 0, NULL);
        ok &= check(ptx[i].name, ptx[i].src, 8, 6, NULL);
        ok &= check(ptx[i].name, ptx[i].src, 12, 0, NULL);
        ok &= check(ptx[i].name, ptx[i].src, 6, 1, ".target sm_61\n");
        ok &= check(ptx[i].name, ptx[i].src, 6, 0, ".target sm_60\n");
        ok &= check(ptx[i].name, ptx[i].src, 5, 2, ".target sm_52\n");
    }
    return ok ? 0 : 1;
}
"""


@unittest.skipUnless(shutil.which("cc"), "needs a C compiler")
class CudaParitySuiteArchTests(unittest.TestCase):
    def _build_and_run(self) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "harness.c"
            exe = Path(tmp) / "harness"
            src.write_text(HARNESS.replace("SUITE_PATH", str(SUITE)), encoding="utf-8")
            build = subprocess.run(
                ["cc", "-O1", "-Wall", "-Wno-unused-function", str(src), "-ldl", "-o", str(exe)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(build.returncode, 0, build.stderr)
            return subprocess.run([str(exe)], capture_output=True, text=True, check=False, env=dict(os.environ))

    def test_ptx_retargeting(self) -> None:
        run = self._build_and_run()
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertNotIn("FAIL", run.stdout)

    def test_suite_builds_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            build = subprocess.run(
                ["cc", "-O2", "-Wall", "-Wextra", "-Werror", str(SUITE), "-ldl", "-o", str(Path(tmp) / "suite")],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(build.returncode, 0, build.stderr)

    def test_wmma_and_nvrtc_follow_device_arch(self) -> None:
        text = SUITE.read_text(encoding="utf-8")
        self.assertIn("const int wmma_skipped = cc_major < 7;", text)
        self.assertIn("if (!wmma_skipped) {", text)
        self.assertIn('"--gpu-architecture=compute_%d%d", cc_major, cc_minor', text)
        # The skip marker is printed only when skipped, so sm_70+ JSON keeps its key set.
        self.assertIn('if (wmma_skipped)\n        printf("\\"wmma_shfl_skipped\\":true,");', text)
        # Cooperative launch (section 1n) is gated on the device attribute, not on cc.
        self.assertIn("CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH */) coop_supported = attr_vals[i];", text)
        self.assertIn("if (!coop_skipped) {", text)
        self.assertIn('if (coop_skipped)\n        printf("\\"coop_skipped\\":true,");', text)
        # Stream-ordered allocation (section 1r) is gated on the device attribute: Maxwell reports 0.
        self.assertIn("CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED */, dev));", text)
        self.assertIn("if (!mempool_skipped) {", text)
        self.assertIn('if (mempool_skipped)\n        printf("\\"mempool_skipped\\":true,");', text)


if __name__ == "__main__":
    unittest.main()
