#!/usr/bin/env python3
"""Static security-invariant gate covering proactive hardening Pillars 1, 2, and 3."""

from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[2]


class TestSecurityInvariants(unittest.TestCase):
    def test_pillar1_reserved_internal_clients_central_guard(self):
        server = (ROOT / "src/nvidia/src/rmapi/server.rs").read_text(encoding="utf-8")
        self.assertIn("pub const fn is_reserved_internal_client(handle: u32) -> bool", server)
        self.assertIn("is_reserved_internal_client(request.root)", server)
        # Every INTERNAL_CLIENT_* constant must fall inside INTERNAL_CLIENT_FIRST..=INTERNAL_CLIENT_LAST.
        first = int(re.search(r"pub const INTERNAL_CLIENT_FIRST:\s*u32\s*=\s*(0x[0-9a-fA-F_]+);", server).group(1).replace("_", ""), 16)
        last = int(re.search(r"pub const INTERNAL_CLIENT_LAST:\s*u32\s*=\s*(0x[0-9a-fA-F_]+);", server).group(1).replace("_", ""), 16)
        for name, val_s in re.findall(r"pub const (INTERNAL_CLIENT_(?!FIRST\b|LAST\b)\w+):\s*u32\s*=\s*(0x[0-9a-fA-F_]+);", server):
            val = int(val_s.replace("_", ""), 16)
            self.assertTrue(first <= val <= last, f"{name}={val:#x} outside [{first:#x}, {last:#x}]")

    def test_pillar1_r580_and_r620_privilege_and_pointer_controls_enforced(self):
        server = (ROOT / "src/nvidia/src/rmapi/server.rs").read_text(encoding="utf-8")
        self.assertIn("method.caller_check(caller.priv_level())", server)
        self.assertIn("user_control_access(method, caller.admin)", server)

        route = (ROOT / "src/nvidia/kernel/gsp_route.rs").read_text(encoding="utf-8")
        self.assertIn("nv_rs_core::rmapi::abi::gss_legacy_privileged(cmd) && !admin", route)
        self.assertIn("ga10x_route_forwards_flat(cmd, nested.is_empty())", route)
        self.assertIn("holds_user_pointer(abi, cmd)", route)

    def test_pillar2_user_allocations_use_gfp_kernel_account(self):
        uvm_c = (ROOT / "kernel-open/nvidia/uvm_node.c").read_text(encoding="utf-8")
        self.assertNotIn("alloc_pages(GFP_KERNEL | __GFP_ZERO, 2)", uvm_c)
        self.assertNotIn("kvmalloc(size ? size : 1, GFP_KERNEL)", uvm_c)

        rmapi_c = (ROOT / "kernel-open/nvidia/rmapi_node.c").read_text(encoding="utf-8")
        unaccounted = []
        for idx, line in enumerate(rmapi_c.splitlines(), 1):
            if "nv_rs_rmapi_state_size()" in line:
                continue
            if re.search(r"\b(?:kvmalloc|kvzalloc|kvmalloc_array)\(.*GFP_KERNEL\)", line):
                unaccounted.append(f"rmapi_node.c:{idx}: {line.strip()}")
        self.assertEqual(unaccounted, [], "Unaccounted user-triggered allocations:\n" + "\n".join(unaccounted))

    def test_pillar2_gsp_route_mirror_per_owner_quota(self):
        route = (ROOT / "src/nvidia/kernel/gsp_route.rs").read_text(encoding="utf-8")
        self.assertIn("const MAX_MIRRORS_PER_OWNER: usize", route)
        self.assertIn("owned >= MAX_MIRRORS_PER_OWNER", route)

    def test_pillar3_pmgr_i2c_single_lock_ownership(self):
        pmu = (ROOT / "src/nvidia/kernel/pmu_bringup.rs").read_text(encoding="utf-8")
        self.assertIn("static PMGR_I2C_LOCK:", pmu)
        self.assertIn("fn with_pmgr_i2c_lock<R>", pmu)
        for fn_name in ("fn runtime_ina3221_init", "fn runtime_ina3221_poll"):
            idx = pmu.index(fn_name)
            snippet = pmu[idx : idx + 220]
            self.assertIn("with_pmgr_i2c_lock", snippet, f"{fn_name} must hold PMGR_I2C_LOCK")


if __name__ == "__main__":
    unittest.main()
