"""Exercise the parser's display callback with four software NV12 surfaces."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class MediaFrameOrderTests(unittest.TestCase):
    def test_only_the_expected_frame_sequence_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            probe = Path(directory) / "frames"
            source = Path(__file__).with_name("media_frame_order.c")
            subprocess.run([os.environ.get("CC", "cc"), "-O2", "-Wall", "-Wextra", "-Werror", str(source),
                            "-ldl", "-o", str(probe)], check=True)
            valid = ("original", "lossy")
            invalid = ("repeat", "swap", "flat", "stale-u", "stale-v", "gray", "muted-u", "swap-uv")
            for mode in valid + invalid:
                with self.subTest(mode=mode):
                    result = subprocess.run([str(probe), mode], capture_output=True, text=True)
                    self.assertEqual(result.returncode, int(mode in invalid), result.stderr)
