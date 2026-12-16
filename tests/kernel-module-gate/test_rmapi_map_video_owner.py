"""A user BAR1 map returns the pin owner from the file that holds its record.

`nv_rs_rmapi_os_map_video` and `nv_rs_rmapi_os_map_video_scatter` attach an mmap record to the device file they
`fget`. The record outlives the unmap and the free of the object, so Rust pins the memory for that file's owner
token. The token must come from the same `fget` as the record (`*owner = context->owner` next to the insert): a
second lookup of the descriptor can name another file after a `dup2`, which keys the pin to the wrong file or to no
file. A context with no owner token is refused before any record is made.
"""

import os
import re
import unittest
from pathlib import Path


ROOT = Path(os.environ.get("NV_RS_TEST_ROOT", Path(__file__).resolve().parents[2])).resolve()
RMAPI_C = ROOT / "kernel-open/nvidia/rmapi_node.c"
MAPS = ("nv_rs_rmapi_os_map_video", "nv_rs_rmapi_os_map_video_scatter")


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m.group(0)), src, flags=re.S)
    return re.sub(r"//[^\n]*", "", src)


def c_body(src: str, name: str) -> str:
    """The body of the definition of `name` (the signature is not followed by `;`)."""
    for match in re.finditer(rf"\b{name}\s*\(", src):
        close = src.index(")", match.end())
        depth = 1
        i = match.end()
        while depth:
            if src[i] == "(":
                depth += 1
            elif src[i] == ")":
                depth -= 1
            i += 1
        rest = src[i:].lstrip()
        if not rest.startswith("{"):
            continue
        start = src.index("{", i)
        depth = 0
        for j in range(start, len(src)):
            if src[j] == "{":
                depth += 1
            elif src[j] == "}":
                depth -= 1
                if depth == 0:
                    return src[match.start():j + 1]
    raise AssertionError(f"no definition of {name}")


class TestMapVideoOwner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = strip_comments(RMAPI_C.read_text(encoding="utf-8"))

    def test_signature_carries_the_owner_out_parameter(self):
        for name in MAPS:
            with self.subTest(name=name):
                for match in re.finditer(rf"\b{name}\s*\(", self.src):
                    params = self.src[match.end():self.src.index(")", match.end())]
                    self.assertRegex(params, r"u64\s*\*\s*address\s*,\s*u64\s*\*\s*owner\s*$", name)

    def test_owner_is_returned_next_to_the_record_insert(self):
        for name in MAPS:
            with self.subTest(name=name):
                body = c_body(self.src, name)
                insert = re.search(r"nv_rs_file_map_insert_io(?:_scatter)?\s*\(\s*context->owner\b", body)
                self.assertTrue(insert, "the record is keyed by context->owner")
                store = re.search(r"\*owner\s*=\s*context->owner\s*;", body[insert.end():])
                self.assertTrue(store, "*owner is set from the same context after the insert")
                self.assertNotIn("nv_rs_rmapi_fd_owner", body, "no second descriptor lookup")

    def test_a_context_without_an_owner_is_refused_before_the_record(self):
        for name in MAPS:
            with self.subTest(name=name):
                body = c_body(self.src, name)
                refusal = re.search(r"if\s*\(\s*!context->owner\s*\)", body)
                self.assertTrue(refusal, "owner 0 is refused")
                insert = re.search(r"nv_rs_file_map_insert_io(?:_scatter)?\s*\(", body)
                self.assertLess(refusal.start(), insert.start(), "the refusal precedes the insert")
                self.assertIn("NV_RS_STATUS_INVALID_STATE", body[refusal.end():insert.start()])

    def test_each_map_function_calls_fget_once(self):
        for name in MAPS:
            with self.subTest(name=name):
                body = c_body(self.src, name)
                fgets = re.findall(r"\bfget\s*\(", body)
                self.assertEqual(
                    len(fgets),
                    1,
                    f"{name} must resolve the file descriptor with a single fget() (found {len(fgets)})",
                )


if __name__ == "__main__":
    unittest.main()
