"""Read-only pinned user pages must be mapped DMA_TO_DEVICE in the IOMMU.

A user page pinned without FOLL_WRITE (`alloc->user_pinned && !alloc->writable`) can be a page-cache page of a
file the caller may only read. Every streaming map, unmap and sync of a DMA map record must use the direction the
record was created with, so the IOMMU (and a SWIOTLB bounce copy-back) never lets the device write such a page.
"""

import os
import re
import unittest
from pathlib import Path


ROOT = Path(os.environ.get("NV_RS_TEST_ROOT", Path(__file__).resolve().parents[2])).resolve()
RMAPI_C = ROOT / "kernel-open/nvidia/rmapi_node.c"
HELPER = "nv_rs_rmapi_alloc_dma_dir"
DMA_CALL = re.compile(
    r"\b(dma_map_sgtable|dma_unmap_sgtable|dma_map_page|dma_map_page_attrs|dma_unmap_page|dma_unmap_page_attrs"
    r"|dma_map_single|dma_unmap_single|dma_sync_single_for_device|dma_sync_single_for_cpu"
    r"|dma_sync_sgtable_for_device|dma_sync_sgtable_for_cpu)\s*\("
)


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m.group(0)), src, flags=re.S)
    return re.sub(r"//[^\n]*", "", src)


def call_args(src: str, open_paren: int) -> list[str]:
    """Top-level arguments of the call whose '(' is at `open_paren`."""
    depth, start, args = 0, open_paren + 1, []
    for i in range(open_paren, len(src)):
        c = src[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                args.append(src[start:i].strip())
                return args
        elif c == "," and depth == 1:
            args.append(src[start:i].strip())
            start = i + 1
    raise AssertionError("unbalanced call")


def body_of(src: str, header: re.Pattern) -> str:
    m = header.search(src)
    if not m:
        return ""
    i = src.index("{", m.end() - 1)
    depth = 0
    for j in range(i, len(src)):
        depth += {"{": 1, "}": -1}.get(src[j], 0)
        if depth == 0:
            return src[i:j + 1]
    raise AssertionError("unbalanced body")


class RmapiDmaDirectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = strip_comments(RMAPI_C.read_text())

    def test_record_keeps_its_direction(self) -> None:
        struct = body_of(self.src, re.compile(r"\bstruct\s+nv_rs_rmapi_dma_map\s*\{"))
        self.assertTrue(struct, "struct nv_rs_rmapi_dma_map not found")
        self.assertRegex(struct, r"\benum\s+dma_data_direction\s+dir\s*;")

    def test_helper_maps_read_only_pins_to_device(self) -> None:
        body = body_of(self.src, re.compile(
            rf"\bstatic\s+(?:inline\s+)?enum\s+dma_data_direction\s+{HELPER}\s*\(\s*const\s+struct\s+"
            r"nv_rs_rmapi_alloc\s*\*\s*alloc\s*\)\s*\{"))
        self.assertTrue(body, f"static enum dma_data_direction {HELPER}(const struct nv_rs_rmapi_alloc *alloc)")
        flat = re.sub(r"\s+", " ", body)
        self.assertRegex(flat, r"alloc->user_pinned\s*&&\s*!\s*alloc->writable")
        self.assertIn("DMA_TO_DEVICE", flat)
        self.assertIn("DMA_BIDIRECTIONAL", flat)
        self.assertLess(flat.index("DMA_TO_DEVICE"), flat.index("DMA_BIDIRECTIONAL"),
                        "the read-only case must give DMA_TO_DEVICE")

    def test_every_new_record_sets_its_direction(self) -> None:
        sites = [m.start() for m in re.finditer(r"\bdm->dev\s*=\s*dev\s*;", self.src)]
        self.assertGreaterEqual(len(sites), 3, "expected the three DMA map record creation sites")
        for pos in sites:
            window = self.src[pos:pos + 1500]
            line = self.src.count("\n", 0, pos) + 1
            self.assertTrue(re.search(rf"\bdm->dir\s*=\s*{HELPER}\s*\(\s*alloc\s*\)\s*;", window),
                            f"record created at rmapi_node.c:{line} does not set dm->dir")

    def test_cpu_writes_refuse_read_only_pins(self) -> None:
        # The kernel's own CPU writes (notifier and semaphore surfaces) must not store into a read-only user pin,
        # as the cmpxchg paths already refuse it.
        for name in ("nv_rs_rmapi_os_kernel_write", "nv_rs_rmapi_os_kernel_cmpxchg_u64",
                     "nv_rs_rmapi_os_kernel_cmpxchg_u32"):
            body = body_of(self.src, re.compile(rf"^u32\s+{name}\s*\([^)]*\)\s*\{{", re.M))
            self.assertTrue(body, f"{name} not found")
            flat = re.sub(r"\s+", " ", body)
            guard = re.search(r"if \(!alloc \|\|[^)]*\balloc->external_dma\b[^)]*\|\| !alloc->writable\)", flat)
            self.assertTrue(guard, f"{name} must refuse !alloc->writable with the external_dma check")

    def test_every_map_unmap_and_sync_uses_the_record_direction(self) -> None:
        calls = 0
        for m in DMA_CALL.finditer(self.src):
            args = call_args(self.src, m.end() - 1)
            owner = re.fullmatch(r"(\w+)->dev", args[0])
            if not owner:
                continue
            calls += 1
            line = self.src.count("\n", 0, m.start()) + 1
            directions = [a for a in args if "DMA_" in a and "DMA_ATTR" not in a or re.search(r"\bdir\b", a)]
            self.assertEqual(directions, [f"{owner.group(1)}->dir"],
                             f"rmapi_node.c:{line} {m.group(1)} must pass {owner.group(1)}->dir, got {directions}")
        self.assertGreaterEqual(calls, 15, "too few DMA calls found: the parser no longer matches the file")


if __name__ == "__main__":
    unittest.main()
