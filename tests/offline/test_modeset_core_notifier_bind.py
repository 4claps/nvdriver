"""Offline verification that core notifier ctxdma is bound before push."""

from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[2]
MODESET_C = ROOT / "kernel-open/nvidia-modeset/nvidia_rs_modeset.c"


def extract_function(source: str, signature_prefix: str) -> str:
    pattern = re.compile(
        rf"(?m)^{re.escape(signature_prefix)}[^\n]*\n\{{[\s\S]*?\n\}}$"
    )
    match = pattern.search(source)
    if match is None:
        raise AssertionError(f"function not found: {signature_prefix}")
    return match.group(0)


class ModesetCoreNotifierBindTests(unittest.TestCase):
    def test_core_notifier_ctxdma_bound_before_push(self) -> None:
        source = MODESET_C.read_text(encoding="utf-8")
        init_fn = extract_function(
            source, "static void kms_init_rm_display_session("
        )

        not_c9_pos = init_fn.find("if (!nvdisp_core_is_c9_plus(dev))")
        self.assertGreater(not_c9_pos, 0)
        branch = init_fn[not_c9_pos:]

        bind_pos = branch.find("nv_rs_modeset_gsp_bind_ctxdma(")
        push_pos = branch.find("NVDISP_CORE_SET_CONTEXT_DMA_NOTIFIER")
        c9_else_pos = branch.find("NVDISP_CORE_SET_NOTIFIER_ADDR_HI")

        self.assertGreater(
            bind_pos,
            0,
            "core notifier ctxdma must be bound via nv_rs_modeset_gsp_bind_ctxdma",
        )
        self.assertGreater(
            push_pos,
            bind_pos,
            "nv_rs_modeset_gsp_bind_ctxdma must precede NVDISP_CORE_SET_CONTEXT_DMA_NOTIFIER",
        )
        self.assertGreater(
            c9_else_pos,
            push_pos,
            "bind and ctxdma push must stay inside the pre-C9+ branch",
        )

        between = branch[bind_pos:push_pos]
        self.assertIn("NV_KMS_H_CORE_CH", between)
        self.assertIn("NV_KMS_H_SYNC_PB_CTX", between)
        self.assertIn("if (bind_st == 0)", between)

        # Failed bind must skip pushing dependent window bounds and leave
        # core_init_ok false so hw_channels_ready is never marked ready.
        after_c9 = branch[c9_else_pos:]
        gate_pos = after_c9.find("if (notifier_ok)")
        kickoff_pos = after_c9.find("nvdisp_pb_kickoff(")
        self.assertIn("notifier_ok = false;", branch[push_pos:c9_else_pos])
        self.assertGreater(gate_pos, 0)
        self.assertGreater(kickoff_pos, gate_pos)


if __name__ == "__main__":
    unittest.main()
