#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

SPEC = importlib.util.spec_from_file_location(
    "pcie_link_profile", Path(__file__).resolve().parents[2] / "tools/pcie_link_profile.py"
)
probe = importlib.util.module_from_spec(SPEC)
with mock.patch.object(sys, "path", [str(Path(SPEC.origin).parent), *sys.path]):
    SPEC.loader.exec_module(probe)


class LinkProfileTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        bus = self.root / "bus/pci/devices"
        bus.mkdir(parents=True)
        self.bridge = self.root / "devices/pci0000:00/0000:00:01.0"
        self.gpu = self.bridge / "0000:01:00.0"
        self.gpu.mkdir(parents=True)
        (bus / self.gpu.name).symlink_to(self.gpu)
        (self.gpu / "driver").symlink_to("/sys/bus/pci/drivers/nvidia_rs")
        self.write(self.gpu, "8.0 GT/s PCIe", "16")
        self.write(self.bridge, "8.0 GT/s PCIe", "4")

    def write(self, path, speed, width):
        (path / "current_link_speed").write_text(speed)
        (path / "current_link_width").write_text(width)
        (path / "max_link_speed").write_text("8.0 GT/s PCIe")
        (path / "max_link_width").write_text("16")

    def test_exact_encoding_and_unknown_values(self):
        for rate, width, expected in [
            ("2.5 GT/s PCIe", "16", 4.0),
            ("5.0 GT/s", "16", 8.0),
            ("8.0 GT/s PCIe", "4", 4 * 128 / 130),
            ("8.0 GT/s PCIe", "16", 16 * 128 / 130),
            ("16.0 GT/s PCIe", "8", 16 * 128 / 130),
        ]:
            self.assertAlmostEqual(probe.encoded_ceiling_gbps(rate, width), expected)
        for rate, width in [(None, "16"), ("Unknown", "16"), ("64.0 GT/s PCIe", "16"),
                            ("8.0 GT/s PCIe", "0"), ("8.0 GT/s PCIe", "unknown")]:
            self.assertIsNone(probe.encoded_ceiling_gbps(rate, width))

    def test_samples_both_endpoint_and_ancestor_and_keeps_transitions(self):
        tick = [0.0]
        def sleep(seconds):
            tick[0] += seconds
            self.write(self.gpu, "2.5 GT/s PCIe", "16")
        out = probe.profile(self.gpu.name, 2, .25, self.root,
                            clock=lambda: tick[0], sleep=sleep)
        first, second = out["samples"]
        self.assertEqual([link["bdf"] for link in first["links"]],
                         [self.gpu.name, self.bridge.name])
        self.assertEqual(first["links"][0]["driver"], "nvidia_rs")
        self.assertAlmostEqual(first["links"][1]["current_encoded_ceiling_GBps"], 4 * 128 / 130)
        self.assertEqual(second["elapsed_s"], .25)
        self.assertEqual(second["links"][0]["current_encoded_ceiling_GBps"], 4.0)
        self.assertEqual(second["links"][0]["max_link_width"], "16")
        self.assertNotIn(str(self.root), str(out))

    def test_missing_readings_do_not_become_gen1(self):
        (self.gpu / "current_link_speed").unlink()
        (self.gpu / "current_link_width").unlink()
        link = probe.profile(self.gpu.name, 1, .25, self.root)["samples"][0]["links"][0]
        self.assertIsNone(link["current_link_speed"])
        self.assertIsNone(link["current_encoded_ceiling_GBps"])
        self.assertAlmostEqual(link["max_encoded_ceiling_GBps"], 16 * 128 / 130)

    def test_path_ceiling_and_unknown_link_are_distinct(self):
        first = probe.profile(self.gpu.name, 1, .25, self.root)["samples"][0]
        self.assertAlmostEqual(first["known_path_ceiling_GBps"], 4 * 128 / 130)
        self.assertTrue(first["all_path_links_known"])
        (self.bridge / "current_link_width").unlink()
        second = probe.profile(self.gpu.name, 1, .25, self.root)["samples"][0]
        self.assertAlmostEqual(second["known_path_ceiling_GBps"], 16 * 128 / 130)
        self.assertFalse(second["all_path_links_known"])
        (self.gpu / "current_link_width").unlink()
        third = probe.profile(self.gpu.name, 1, .25, self.root)["samples"][0]
        self.assertIsNone(third["known_path_ceiling_GBps"])
        self.assertFalse(third["all_path_links_known"])

    def test_identifies_each_observation_limiting_the_known_path(self):
        def limiting():
            return probe.profile(self.gpu.name, 1, .25, self.root)["samples"][0]["known_ceiling_bdfs"]

        self.assertEqual(limiting(), [self.bridge.name])
        self.write(self.gpu, "8.0 GT/s PCIe", "4")
        self.assertEqual(limiting(), [self.gpu.name, self.bridge.name])
        (self.bridge / "current_link_speed").unlink()
        self.assertEqual(limiting(), [self.gpu.name])
        (self.gpu / "current_link_width").unlink()
        self.assertEqual(limiting(), [])

    def test_sampling_brackets_and_clock_domain(self):
        ticks = iter([100.0, 100.1, 100.12])
        out = probe.profile(self.gpu.name, 1, .25, self.root,
                            clock=lambda: next(ticks))
        self.assertEqual(out["schema"], 2)
        self.assertEqual(out["clock"], "time.monotonic (same host only)")
        sample = out["samples"][0]
        self.assertAlmostEqual(sample["elapsed_s"], .1)
        self.assertEqual(sample["monotonic_start_s"], 100.1)
        self.assertEqual(sample["monotonic_end_s"], 100.12)

    def test_clock_domain_hash_and_missing_identity(self):
        import hashlib
        boot = self.root / "boot_id"
        boot.write_text("ephemeral-fixture\n")
        report = probe.profile(self.gpu.name, 1, .25, self.root, boot_id_path=boot)
        self.assertEqual(report["boot_id_sha256"], hashlib.sha256(b"ephemeral-fixture").hexdigest())
        self.assertNotIn("ephemeral-fixture", str(report))
        boot.unlink()
        report = probe.profile(self.gpu.name, 1, .25, self.root, boot_id_path=boot)
        self.assertIsNone(report["boot_id_sha256"])

    def test_zero_padded_domains_use_the_sysfs_endpoint(self):
        report = probe.profile("00000000:01:00.0", 1, .25, self.root)
        self.assertEqual(report["endpoint"], self.gpu.name)
        self.assertEqual([link["bdf"] for link in report["samples"][0]["links"]],
                         [self.gpu.name, self.bridge.name])
        with self.assertRaises(FileNotFoundError):
            probe.profile("00010000:01:00.0", 1, .25, self.root)

    def test_padded_address_still_checks_resolved_identity(self):
        alias = self.root / "bus/pci/devices/0000:02:00.0"
        alias.symlink_to(self.gpu)
        with self.assertRaisesRegex(ValueError, "identity"):
            probe.profile("00000000:02:00.0", 1, .25, self.root)

    def test_invalid_input(self):
        for name in ("../01:00.0", "01:00.0", "0000:01:00.8"):
            with self.assertRaises(ValueError):
                probe.profile(name, 1, .25, self.root)
        for count, interval in [(0, .25), (1, 0), (1, float("nan")), (1, float("inf"))]:
            with self.assertRaises(ValueError):
                probe.profile(self.gpu.name, count, interval, self.root)
        with self.assertRaises(FileNotFoundError):
            probe.profile("0000:02:00.0", 1, .25, self.root)


if __name__ == "__main__":
    unittest.main()
