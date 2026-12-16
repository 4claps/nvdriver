"""run_gl_egl_gbm_probe of tools/verify_desktop_acceptance.sh: the probe must name the expected renderer."""
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[2] / "tools/verify_desktop_acceptance.sh"
TEXT = SCRIPT.read_text(encoding="utf-8")
FUNC = re.search(r"^run_gl_egl_gbm_probe\(\) \{.*?^\}\n", TEXT, re.S | re.M).group(0)
VEND = re.search(r"^nvidia_egl_vendor_json\(\) \{.*?^\}\n", TEXT, re.S | re.M).group(0)
FIND = re.search(r"^find_nvidia_drm_card\(\) \{.*?^\}\n\n.*?^find_nvidia_render_node\(\) \{.*?^\}\n", TEXT, re.S | re.M)
OK_PIXEL = "gl_pixel=64,128,191,255"


class GlProbeTests(unittest.TestCase):
    def run_probe(self, output, node=True, fail_rc=0, pattern="NVIDIA"):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            probe = tmp / "probe"
            rnode = tmp / "renderD129"
            # the probe must get the node the function printed (discovery itself: test_discovery_*), not renderD128
            probe.write_text('#!/bin/sh\n[ "$1" = "%s" ] || { echo "wrong node $1" >&2; exit 9; }\ncat <<\'EOF\'\n' % rnode
                             + output + "\nEOF\nexit %d\n" % fail_rc)
            probe.chmod(0o755)
            if node:
                rnode.touch()
            script = (f'set -euo pipefail\nEXPECTED_GPU_PATTERN=\'{pattern}\'\nEXPECTED_RENDER_NODE="{rnode}"\n'
                      f'PROBE="{probe}"\n{FIND.group(0)}\n{VEND}\n{FUNC}\nrun_gl_egl_gbm_probe\n')
            return subprocess.run(["bash", "-c", script], capture_output=True, text=True).returncode

    def test_discovery_picks_the_nvidia_render_node(self):
        with tempfile.TemporaryDirectory() as tmp:
            for card, vendor, render in (("card0", "0x1002", "renderD128"), ("card1", "0x10de", "renderD129")):
                dev = Path(tmp) / card / "device"
                (dev / "drm" / render).mkdir(parents=True)
                (dev / "vendor").write_text(vendor + "\n")
            script = f'set -euo pipefail\nunset EXPECTED_RENDER_NODE EXPECTED_DRM_CARD\nDRM_SYSFS_ROOT="{tmp}"\n{FIND.group(0)}\nfind_nvidia_render_node\n'
            out = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
            self.assertEqual((out.returncode, out.stdout), (0, "/dev/dri/renderD129\n"))
            (Path(tmp) / "card1" / "device" / "vendor").write_text("0x1002\n")   # no NVIDIA card: nothing is guessed
            out = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
            self.assertNotEqual(out.returncode, 0)

    def test_expected_renderer_passes(self):
        self.assertEqual(self.run_probe(OK_PIXEL + "\ngles_result=PASS renderer=NVIDIA GeForce RTX 4060"), 0)

    def test_other_renderer_fails(self):
        self.assertNotEqual(self.run_probe(OK_PIXEL + "\ngles_result=PASS renderer=llvmpipe (LLVM 19)"), 0)

    def test_stale_probe_without_gles_result_fails(self):
        self.assertNotEqual(self.run_probe(OK_PIXEL), 0)

    def test_failed_gles_result_fails(self):
        self.assertNotEqual(self.run_probe(OK_PIXEL + "\ngles_result=FAIL renderer=NVIDIA"), 0)

    def test_anchored_pattern_matches_the_renderer_name(self):
        self.assertEqual(self.run_probe(OK_PIXEL + "\ngles_result=PASS renderer=NVIDIA GeForce RTX 4060", pattern="^NVIDIA GeForce"), 0)
        self.assertNotEqual(self.run_probe(OK_PIXEL + "\ngles_result=PASS renderer=AMD NVIDIA", pattern="^NVIDIA"), 0)

    def test_wrong_pixel_fails(self):
        self.assertNotEqual(self.run_probe("gl_pixel=0,0,0,255\ngles_result=PASS renderer=NVIDIA"), 0)

    def test_probe_exit_status_and_missing_node_fail(self):
        self.assertNotEqual(self.run_probe(OK_PIXEL + "\ngles_result=PASS renderer=NVIDIA", fail_rc=3), 0)
        self.assertNotEqual(self.run_probe(OK_PIXEL + "\ngles_result=PASS renderer=NVIDIA", node=False), 0)


if __name__ == "__main__":
    unittest.main()
