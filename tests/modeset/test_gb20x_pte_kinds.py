#!/usr/bin/env python3
"""Host test: on GB20x every DMA mapping's PTE kind goes through the GMK-only filter.

The GB20x MMU supports only PITCH, GENERIC_MEMORY and the compressible GENERIC_MEMORY kinds
(NVIDIA open RM `memmgrChooseKindZ_GB202` / `memmgrGetUncompressedKind_GB202`). nvdriver picks
Turing Z/S kinds for depth/stencil surfaces (`resources_for_arch`), and `map_dma_ga10x()` wrote
them into GB20x PTEs unchanged. On an RTX 5070 Ti (GB203) the first depth-tested draw then faulted
(GSP-RM RC on GR, `mmuFaultType` 0xc = UNSUPPORTED_KIND, in a kind-3 S8Z24 mapping) and
eglgears/KWin rendered nothing.

The kernel crate (`src/nvidia/kernel`) is not built by `cargo test`, so this checks the routing
in source: each of the three backings in `map_dma_ga10x()` (Video, System, UserPages) must pass
its resolved kind through `gpu_pte_kind()`, which applies `gmk_only_kind()` on GB20x.
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROUTE = ROOT / "src/nvidia/kernel/gsp_route.rs"
GA10X = ROOT / "src/nvidia/kernel/ga10x.rs"
MEMORY = ROOT / "src/nvidia/src/rmapi/memory.rs"
PROFILE = ROOT / "src/nvidia/src/gpu/gsp_resource_profile.rs"


def fn_body(src, name):
    m = re.search(rf"\nfn {name}\(.*?\n\}}\n", src, re.S)
    return m.group(0) if m else ""


class Gb20xPteKinds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.route = ROUTE.read_text()
        cls.map_dma = fn_body(cls.route, "map_dma_ga10x")

    def test_map_dma_found(self):
        self.assertTrue(self.map_dma)

    def test_every_backing_filters_its_kind(self):
        arms = re.split(r"nv_rs_core::rmapi::memory::Backing::", self.map_dma)[1:]
        names = [a.split(" ", 1)[0].split("{", 1)[0] for a in arms]
        for want in ("Video", "System", "UserPages"):
            self.assertIn(want, names)
        for name, arm in zip(names, arms):
            if name not in ("Video", "System", "UserPages"):
                continue
            resolved = arm.find("resolve_mapping_pte_attrs(")
            filtered = arm.find("let kind = gpu_pte_kind(g, kind);")
            self.assertNotEqual(resolved, -1, name)
            self.assertNotEqual(filtered, -1, f"{name}: kind not filtered for GB20x")
            self.assertLess(resolved, filtered, name)

    def test_system_backing_resolves_from_its_own_kind(self):
        arm = self.map_dma.split("nv_rs_core::rmapi::memory::Backing::System", 1)[1]
        m = re.search(r"resolve_mapping_pte_attrs\((.*?)\)", arm, re.S)
        assert m is not None, "System arm does not resolve its kind"
        args = [a.strip() for a in m.group(1).split(",") if a.strip()]
        self.assertEqual(args[5], "pte_kind", "backing kind of a system memory map")

    def test_filter_is_gmk_only_on_gb20x(self):
        helper = fn_body(self.route, "gpu_pte_kind")
        self.assertIn("g.gmk_only_kinds()", helper)
        self.assertIn("gmk_only_kind(kind)", helper)
        ga10x = GA10X.read_text()
        m = re.search(r"pub fn gmk_only_kinds\(&self\) -> bool \{(.*?)\n    \}", ga10x, re.S)
        assert m is not None, "gmk_only_kinds() not found"
        self.assertIn("MemoryKinds::for_existing_boot(self.boot_id()) == MemoryKinds::GenericOnly", m.group(1))
        profile = PROFILE.read_text()
        pm = re.search(
            r"impl MemoryKinds \{.*?pub const fn for_existing_boot\(boot: BootId\) -> Self \{(.*?)\n    \}",
            profile,
            re.S,
        )
        assert pm is not None, "MemoryKinds::for_existing_boot() not found"
        self.assertRegex(
            pm.group(1),
            r"if\s+matches!\(\s*boot\.arch_family\(\),\s*Some\(ArchFamily::Blackwell2\)\s*\)\s*\{\s*Self::GenericOnly\s*\}\s*else\s*\{\s*Self::Existing\s*\}",
        )

    def test_kind_table(self):
        mem = MEMORY.read_text()
        m = re.search(r"pub const fn gmk_only_kind\(kind: u8\) -> u8 \{(.*?)\n\}", mem, re.S)
        assert m is not None, "gmk_only_kind() not found"
        body = m.group(1)
        self.assertRegex(body, r"0x01\s*\.\.=\s*0x05\s*=>\s*0x06")
        self.assertRegex(body, r"0x0a\s*\.\.=\s*0x0e\s*=>\s*0x09")


if __name__ == "__main__":
    unittest.main()
