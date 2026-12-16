# SPDX-License-Identifier: MIT
import unittest
from identity import normalize_bdf, reported_bdf

class Tests(unittest.TestCase):
    def test_bdf(self):
        self.assertEqual(normalize_bdf("00000000:0D:00.0"),"0000:0d:00.0")
    def test_invalid(self):
        for v in ("../../foo","00010000:00:00.0","0000:00:ff.0","0000:00:00.8"):
            with self.assertRaises(ValueError): normalize_bdf(v)
    def test_report(self):
        self.assertEqual(reported_bdf("pci_bdf=0000:0D:00.0\ninfo"),"0000:0d:00.0")
        with self.assertRaises(ValueError): reported_bdf("")
        with self.assertRaises(ValueError): reported_bdf("pci_bdf=0000:0d:00.0\npci_bdf=0000:0d:00.0")
