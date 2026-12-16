# SPDX-License-Identifier: MIT
import unittest
from collections import Counter
from paired_plan import plan

class Tests(unittest.TestCase):
    def test_deterministic_balanced(self):
        p=plan(1302,8,100)
        self.assertEqual(p,plan(1302,8,100))
        self.assertNotEqual(p,plan(1303,8,100))
        self.assertEqual(len(p["entries"]),288)
        counts=Counter((e["case"],e["order"]) for e in p["entries"])
        self.assertEqual(len(counts),72)
        self.assertEqual(set(counts.values()),{4})
        self.assertEqual(len({(e["case"],e["pair"]) for e in p["entries"]}),288)
    def test_invalid(self):
        for pairs,rounds in [(7,100),(9,100),(8,0)]:
            with self.assertRaises(ValueError): plan(1,pairs,rounds)
