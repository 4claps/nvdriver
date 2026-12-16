"""Offline checks for tools/verify_desktop_acceptance.sh."""

from pathlib import Path
import re
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools/verify_desktop_acceptance.sh"


def _source_helpers_snippet() -> str:
    """Extract only the probe helper definitions from verify_desktop_acceptance.sh."""
    text = SCRIPT.read_text(encoding="utf-8")
    body = text.split('EXPECTED_GPU_PATTERN=', 1)[1]
    return "set -euo pipefail\nEXPECTED_GPU_PATTERN=" + body.split(
        'echo "=== 0. Machine safety pre-check ==="', 1
    )[0]


class VerifyDesktopAcceptanceTests(unittest.TestCase):
    def test_bash_syntax_is_valid(self) -> None:
        subprocess.run(["bash", "-n", str(SCRIPT)], check=True)

    def test_no_hardcoded_single_gpu_or_resolution(self) -> None:
        text = SCRIPT.read_text(encoding="utf-8")
        self.assertNotIn("RTX 3080 Ti", text)
        self.assertNotIn("3840x2160", text)
        self.assertIn("EXPECTED_GPU_PATTERN", text)
        self.assertIn("EXPECTED_MODE_PATTERN", text)
        self.assertIn("vaapi_nvdec_profiles", text)
        self.assertIn("hda_hdmi_dp_eld_valid", text)

    def test_vulkan_probe_matches_devices_section_only(self) -> None:
        helpers = _source_helpers_snippet()
        fake_llvmpipe = (
            "Instance Layers: count = 1\n"
            "\tVK_LAYER_NV_optimus NVIDIA Optimus layer\n\n"
            "Devices:\n"
            "========\n"
            "GPU0:\n"
            "\tdeviceName = llvmpipe (LLVM 19.1.0, 256 bits)\n"
        )
        fake_nvidia = (
            "Devices:\n"
            "========\n"
            "GPU0:\n"
            "\tdeviceName = NVIDIA GeForce RTX 4060\n"
        )
        for sample, expected_rc in ((fake_llvmpipe, 1), (fake_nvidia, 0)):
            proc = subprocess.run(
                ["bash", "-c", f'{helpers}\nprintf "%s" "$1" | extract_vulkan_device_names | grep -qE -- "$EXPECTED_GPU_PATTERN"', "test", sample],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, expected_rc, proc.stderr)

    def test_connected_mode_probe_scopes_to_nvidia_card_and_no_shell_eval(self) -> None:
        helpers = _source_helpers_snippet()
        with tempfile.TemporaryDirectory() as tmp:
            drm = Path(tmp)
            # Non-NVIDIA card0 has 1920x1080; NVIDIA card1 has only 1280x720.
            (drm / "card0/device").mkdir(parents=True)
            (drm / "card0/device/vendor").write_text("0x8086\n")
            (drm / "card0-HDMI-A-1").mkdir(parents=True)
            (drm / "card0-HDMI-A-1/modes").write_text("1920x1080\n")
            (drm / "card1/device").mkdir(parents=True)
            (drm / "card1/device/vendor").write_text("0x10de\n")
            (drm / "card1-DP-1").mkdir(parents=True)
            (drm / "card1-DP-1/modes").write_text("1280x720\n")

            # Must not match card0's mode when looking for 1920x1080 on NVIDIA card1.
            p_miss = subprocess.run(
                ["bash", "-c", f'DRM_SYSFS_ROOT="{drm}" EXPECTED_MODE_PATTERN="1920x1080"\n{helpers}\nrun_connected_mode_probe'],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(p_miss.returncode, 0)

            # Must match NVIDIA card1's mode and never execute shell metacharacters.
            marker = drm / "pwned"
            p_safe = subprocess.run(
                ["bash", "-c", f'{helpers}\nrun_connected_mode_probe'],
                env={
                    "PATH": "/usr/bin:/bin",
                    "DRM_SYSFS_ROOT": str(drm),
                    "EXPECTED_MODE_PATTERN": f"1280x720|$(touch {marker})",
                },
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_safe.returncode, 0, p_safe.stderr)
            self.assertFalse(marker.exists())

    def test_hda_eld_probe_rejects_disconnected_pin_and_accepts_valid_eld(self) -> None:
        helpers = _source_helpers_snippet()
        with tempfile.TemporaryDirectory() as tmp:
            asound = Path(tmp)
            card = asound / "card1"
            card.mkdir()
            (card / "eld#0.0").write_text("monitor_present\t0\neld_valid\t0\n")
            p_empty = subprocess.run(
                ["bash", "-c", f'ASOUND_PROC_ROOT="{asound}"\n{helpers}\nrun_hda_eld_probe'],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(p_empty.returncode, 0)

            (card / "eld#0.1").write_text("monitor_present\t1\neld_valid\t1\nmonitor_name\tDELL\n")
            p_ok = subprocess.run(
                ["bash", "-c", f'ASOUND_PROC_ROOT="{asound}"\n{helpers}\nrun_hda_eld_probe'],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_ok.returncode, 0, p_ok.stderr)

    def test_find_nvidia_render_node_continues_past_card_without_render_node(self) -> None:
        helpers = _source_helpers_snippet()
        with tempfile.TemporaryDirectory() as tmp:
            drm = Path(tmp)
            # First NVIDIA card has no render node; second NVIDIA card has renderD129.
            (drm / "card0/device/drm").mkdir(parents=True)
            (drm / "card0/device/vendor").write_text("0x10de\n")
            (drm / "card1/device/drm/renderD129").mkdir(parents=True)
            (drm / "card1/device/vendor").write_text("0x10de\n")
            p = subprocess.run(
                ["bash", "-c", f'DRM_SYSFS_ROOT="{drm}"\n{helpers}\nfind_nvidia_render_node'],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(p.stdout.strip(), "/dev/dri/renderD129")

    def test_mode_card_and_render_node_are_the_same_card(self) -> None:
        helpers = _source_helpers_snippet()
        with tempfile.TemporaryDirectory() as tmp:
            drm = Path(tmp)
            # card0: NVIDIA, no render node; card1: NVIDIA with renderD129 -> both helpers must name card1
            (drm / "card0/device/drm").mkdir(parents=True)
            (drm / "card0/device/vendor").write_text("0x10de\n")
            (drm / "card1/device/drm/renderD129").mkdir(parents=True)
            (drm / "card1/device/vendor").write_text("0x10de\n")
            p = subprocess.run(
                ["bash", "-c", f'DRM_SYSFS_ROOT="{drm}"\n{helpers}\nfind_nvidia_drm_card; find_nvidia_render_node'],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p.stdout.split(), ["card1", "/dev/dri/renderD129"], p.stderr)
            # no render node anywhere: the card is still found (mode check), the render node is not
            (drm / "card1/device/drm/renderD129").rmdir()
            p = subprocess.run(
                ["bash", "-c", f'DRM_SYSFS_ROOT="{drm}"\n{helpers}\nfind_nvidia_drm_card; find_nvidia_render_node'],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p.stdout.split(), ["card0"], p.stderr)
            self.assertNotEqual(p.returncode, 0)

    def test_two_nvidia_cards_are_ambiguous_for_egl_vulkan_cuda(self) -> None:
        text = SCRIPT.read_text(encoding="utf-8")
        for name in ("gl_depth_stencil_clear", "vulkan_nvidia_device", "cuda_coexistence_h2d_d2h"):
            self.assertIn(f'check_one_card --gpu "{name}"', text)
        helpers = _source_helpers_snippet()
        with tempfile.TemporaryDirectory() as tmp:
            pci = Path(tmp)
            # two NVIDIA display functions (one of them without any DRM card) + an NVIDIA audio function + an AMD GPU
            for dev, vendor, cls in (("0000:01:00.0", "0x10de", "0x030000"), ("0000:02:00.0", "0x10de", "0x030200"),
                                     ("0000:01:00.1", "0x10de", "0x040300"), ("0000:03:00.0", "0x1002", "0x030000")):
                (pci / dev).mkdir()
                (pci / dev / "vendor").write_text(vendor + "\n")
                (pci / dev / "class").write_text(cls + "\n")
            check_fn = re.search(r"^check\(\) \{.*?^\}\n", text, re.S | re.M).group(0)
            script = (f'PCI_SYSFS_ROOT="{pci}"\n{check_fn}\n{helpers}\nPASS=0\nFAIL=0\nGPU_PROBE_ABORTED=0\n'
                      'check_one_card --gpu "x_probe" true\necho "n=$(nvidia_card_count) fail=${FAIL} pass=${PASS}"\n')
            p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False)
            self.assertIn("FAIL: x_probe (2 NVIDIA cards: the tested card is ambiguous)", p.stdout, p.stderr)
            self.assertIn("n=2 fail=1 pass=0", p.stdout)
            (pci / "0000:02:00.0/vendor").write_text("0x1002\n")  # one NVIDIA display function: runs the check
            p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False)
            self.assertIn("PASS: x_probe", p.stdout, p.stderr)
            self.assertIn("n=1 fail=0 pass=1", p.stdout)

    def test_gpu_probes_use_kill_after_timeout(self) -> None:
        text = SCRIPT.read_text(encoding="utf-8")
        self.assertNotIn("timeout 15 ", text)
        self.assertIn("timeout -k 2 15 vulkaninfo", text)
        self.assertIn("timeout -k 2 15 vainfo", text)
        self.assertIn('[ "${vaapi_rc}" -eq 137 ]', text)


if __name__ == "__main__":
    unittest.main()
