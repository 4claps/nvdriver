# SPDX-License-Identifier: MIT
import unittest
from unittest.mock import patch
from pathlib import Path
from paired_analysis import median_ci, compare

class Tests(unittest.TestCase):
    def test_ci(self):
        r=median_ci(list(range(1,9)))
        self.assertEqual(r["median_ratio"],4.5)
        self.assertEqual(r["interval_95"],[1,8])
        self.assertGreaterEqual(r["nominal_coverage"],.95)
    def test_invalid(self):
        for values in ([1]*7,[1]*7+[0],[1]*7+[float("nan")]):
            with self.assertRaises(ValueError): median_ci(values)
    def test_pairs(self):
        entries=[{"case":"stream-1-idle","pair":i,"mode":"stream","waiters":1,"pattern":"idle","rounds":10,
                  "order":["stock","nvdriver"] if i%2==0 else ["nvdriver","stock"]} for i in range(8)]
        def fixture(p):
            i=int(p.parent.name);arm=p.name
            b={"pci_bdf":"0000:01:00.0","pci_driver":"nvidia" if arm=="stock" else "nvidia_rs"}
            m={"status":"validated","returncode":0,"binding_before":b,"binding_after":b,"pair_id":i,"arm":arm,
               "mode":"stream","waiters":1,"pattern":"idle","rounds":10,"matched_config":{"clocks":"fixed","stock_version":"580.178.04"},
               "kernel":"k","binary_sha256":"b","source_sha256":"s","runner_sha256":"r","shader_sha256":None,
               "gpu_bdf_uuid_name_driver_util_clocks_temp":["bdf","uuid","GPU","580.178.04","0","100","100","42"] if arm=="stock" else None,
               "label":arm,"utc_epoch":i*10+entries[i]["order"].index(arm)}
            v=20 if arm=="stock" else 10
            s={"completion_interval_ns":dict.fromkeys(("p50","p95","p99"),v),
               "median_host_batch_ns":v,"median_process_cpu_ns":v}
            return m,s
        with patch("paired_analysis.read_run",side_effect=fixture):
            r=compare(entries,Path("/unused"),"stream-1-idle")
            self.assertEqual(r["metrics"]["completion_p50"]["median_ratio"],2)
            with self.assertRaises(ValueError): compare(entries[:-1],Path("/unused"),"stream-1-idle")
            with self.assertRaises(ValueError): compare(entries+entries[:1],Path("/unused"),"stream-1-idle")
