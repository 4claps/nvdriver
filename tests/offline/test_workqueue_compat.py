"""Offline guard against deprecated system_wq / system_unbound_wq usage."""

from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[2]
KERNEL_OPEN = ROOT / "kernel-open"
WQ_HEADER = KERNEL_OPEN / "nvidia/nv_rs_wq.h"

_BLOCK_COMMENT_RE = re.compile(r"/\*[\s\S]*?\*/")
_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_DEPRECATED_WQ_RE = re.compile(r"\b(system_wq|system_unbound_wq)\b")


def strip_c_comments(text: str) -> str:
    text = _BLOCK_COMMENT_RE.sub("", text)
    return _LINE_COMMENT_RE.sub("", text)


class WorkqueueCompatTests(unittest.TestCase):
    def test_shared_wq_header_defines_both_wrappers(self) -> None:
        header = WQ_HEADER.read_text(encoding="utf-8")
        self.assertIn("#ifdef NV_RS_HAVE_SYSTEM_DFL_WQ", header)
        self.assertIn("#define NV_RS_SYSTEM_DFL_WQ system_dfl_wq", header)
        self.assertIn("#define NV_RS_SYSTEM_DFL_WQ system_unbound_wq", header)
        self.assertIn("#ifdef NV_RS_HAVE_SYSTEM_PERCPU_WQ", header)
        self.assertIn("#define NV_RS_SYSTEM_PERCPU_WQ system_percpu_wq", header)
        self.assertIn("#define NV_RS_SYSTEM_PERCPU_WQ system_wq", header)

    def test_no_direct_deprecated_system_wq_in_kernel_open(self) -> None:
        offenders: list[str] = []
        for path in sorted(KERNEL_OPEN.rglob("*")):
            if (
                path.suffix not in {".c", ".h"}
                or path.name.endswith(".mod.c")
                or path == WQ_HEADER
            ):
                continue
            stripped = strip_c_comments(path.read_text(encoding="utf-8"))
            for match in _DEPRECATED_WQ_RE.finditer(stripped):
                line = stripped.count("\n", 0, match.start()) + 1
                rel = path.relative_to(ROOT)
                offenders.append(f"{rel}:{line}: {match.group(1)}")
        self.assertEqual(
            offenders,
            [],
            "Use NV_RS_SYSTEM_PERCPU_WQ / NV_RS_SYSTEM_DFL_WQ from nv_rs_wq.h:\n"
            + "\n".join(offenders),
        )

    def test_vm_build_scripts_copy_shared_wq_header(self) -> None:
        for rel in ("tools/vm/build_guest_test.sh", "tools/vm/test_acpi_psr.sh"):
            text = (ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("nv_rs_wq.h", text, f"{rel} must copy nv_rs_wq.h")


if __name__ == "__main__":
    unittest.main()
