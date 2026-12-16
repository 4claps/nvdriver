"""Offline host-compiled tests for HDMI/DP audio ELD parsing and RM control payloads."""

from pathlib import Path
import re
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
DRM_C = ROOT / "kernel-open/nvidia-drm/nvidia_rs_drm.c"
MODESET_C = ROOT / "kernel-open/nvidia-modeset/nvidia_rs_modeset.c"


def extract_function(source: str, signature_prefix: str) -> str:
    pattern = re.compile(
        rf"(?m)^{re.escape(signature_prefix)}[^;]*?\n\{{[\s\S]*?\n\}}$"
    )
    match = pattern.search(source)
    if match is None:
        raise AssertionError(f"function not found: {signature_prefix}")
    return match.group(0)


class ModesetAudioEldTests(unittest.TestCase):
    def test_eld_max_freq_and_modeset_rm_sequence(self) -> None:
        drm_src = DRM_C.read_text(encoding="utf-8")
        modeset_src = MODESET_C.read_text(encoding="utf-8")

        eld_max_freq_fn = extract_function(
            drm_src, "static u8 nv_rs_eld_max_freq_code("
        )
        modeset_fns = "\n\n".join(
            extract_function(modeset_src, sig)
            for sig in (
                "static u32 kms_set_hdmi_audio_mute_gsp(",
                "static u32 kms_set_dp_audio_mute_gsp(",
                "static u32 kms_set_dfp_audio_enable_gsp(",
                "static u32 kms_set_eld_audio_caps_gsp(",
                "static void kms_audio_disable_head(",
                "static void kms_audio_enable_head(",
            )
        )

        harness = (
            r"""
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef uint8_t u8;
typedef uint32_t u32;

#define NV_RS_KMS_ELD_MAX_BYTES 96U
#define NV_KMS_H_DISP_COMMON 0x00080003U
#define NV0073_CMD_SPECIFIC_SET_HDMI_AUDIO_MUTESTREAM 0x00730275U
#define NV0073_CMD_DFP_SET_ELD_AUDIO_CAPS             0x00731144U
#define NV0073_CMD_DFP_SET_AUDIO_ENABLE               0x00731150U
#define NV0073_CMD_DP_SET_AUDIO_MUTESTREAM            0x00731359U
#define min_t(type, a, b) ((type)(a) < (type)(b) ? (type)(a) : (type)(b))
#define pr_info(...) do {} while (0)
#define pr_warn_ratelimited(...) do {} while (0)

enum nv_rs_kms_connector_type {
    NV_RS_KMS_CONN_UNKNOWN = 0,
    NV_RS_KMS_CONN_DP      = 1,
    NV_RS_KMS_CONN_HDMI    = 2,
    NV_RS_KMS_CONN_EDP     = 3,
    NV_RS_KMS_CONN_DVI     = 4,
};

struct device { int dummy; };
struct pci_dev { struct device dev; };

#define NV_RS_KMS_MAX_HEADS             4U
#define NV_KMS_AUDIO_CLEANUP_ELD        (1U << 0)
#define NV_KMS_AUDIO_CLEANUP_MUTE       (1U << 1)
#define NV_KMS_AUDIO_CLEANUP_DP_DISABLE (1U << 2)

struct nv_rs_kms_head_state {
    bool hw_audio_active;
    u32  hw_audio_dpy_id;
    u32  hw_audio_conn_type;
    u8   hw_audio_eld[NV_RS_KMS_ELD_MAX_BYTES];
    u8   hw_audio_eld_len;
    u8   hw_audio_max_freq;
    u32  hw_audio_cleanup_mask;
    u32  hw_audio_cleanup_dpy_id;
    u32  hw_audio_cleanup_conn_type;
};
struct nv_rs_kms_device {
    u32 h_client;
    struct nv_rs_kms_head_state heads[NV_RS_KMS_MAX_HEADS];
};
struct nv_rs_kms_head_commit {
    u32 dpy_id;
    u32 connector_type;
    u8  audio_eld[NV_RS_KMS_ELD_MAX_BYTES];
    u8  audio_eld_len;
    u8  audio_max_freq;
};

struct rm_call {
    u32 cmd;
    u32 size;
    u8  payload[128];
    int pm_active_at_call;
};

static struct rm_call calls[32];
static int call_count;
static u32 fail_cmd;
static struct pci_dev fake_hda;
static int pm_refcount;
static int pm_get_rc;
static int hda_puts;

static struct pci_dev *kms_hda_sibling_get(struct nv_rs_kms_device *dev)
{
    (void)dev;
    return &fake_hda;
}

static int pm_runtime_resume_and_get(struct device *dev)
{
    assert(dev == &fake_hda.dev);
    if (pm_get_rc < 0)
        return pm_get_rc;
    pm_refcount++;
    return pm_get_rc;
}

static void pm_runtime_put_autosuspend(struct device *dev)
{
    assert(dev == &fake_hda.dev);
    assert(pm_refcount > 0);
    pm_refcount--;
}

static void pci_dev_put(struct pci_dev *pdev)
{
    assert(pdev == &fake_hda);
    hda_puts++;
}

static u32 kms_rm_control(u32 h_client, u32 h_object, u32 cmd, void *params, u32 size)
{
    assert(h_client == 0xc1d00001U);
    assert(h_object == NV_KMS_H_DISP_COMMON);
    assert(call_count < 32);
    assert(size <= sizeof(calls[0].payload));
    calls[call_count].cmd = cmd;
    calls[call_count].size = size;
    memcpy(calls[call_count].payload, params, size);
    calls[call_count].pm_active_at_call = pm_refcount;
    call_count++;
    if (fail_cmd != 0U && cmd == fail_cmd)
        return 0x0000001fU;
    return 0U;
}

"""
            + eld_max_freq_fn
            + "\n\n"
            + modeset_fns
            + r"""

static u32 rd32(const u8 *p)
{
    u32 v;
    memcpy(&v, p, sizeof(v));
    return v;
}

int main(void)
{
    /* 1. Test nv_rs_eld_max_freq_code across CEA-861 ELD vectors. */
    u8 eld[96];
    memset(eld, 0, sizeof(eld));
    assert(nv_rs_eld_max_freq_code(eld, 0) == 3U);
    assert(nv_rs_eld_max_freq_code(eld, 20) == 3U); /* invalid ver 0 -> basic 48kHz */

    eld[0] = (2U << 3); /* ELD_Ver = 2 */
    eld[2] = 7U;        /* Baseline len = 28 bytes (total 32) */
    eld[4] = (3U << 5) | 4U; /* CEA v3, MNL = 4 ("TEST") */
    eld[5] = (2U << 4); /* 2 SADs, HDMI */
    memcpy(eld + 20, "TEST", 4);
    /* SAD 0 at offset 24: LPCM 2ch, 32/44.1/48 kHz (bits 0..2 = 0x07) */
    eld[24] = 0x09; eld[25] = 0x07; eld[26] = 0x07;
    /* SAD 1 at offset 27: LPCM 2ch, up to 96 kHz (bit 4 = 0x10) */
    eld[27] = 0x09; eld[28] = 0x17; eld[29] = 0x07;
    assert(nv_rs_eld_max_freq_code(eld, 32) == 5U);

    /* Upgrade SAD 1 to 192 kHz (bit 6 = 0x40). */
    eld[28] = 0x7f;
    assert(nv_rs_eld_max_freq_code(eld, 32) == 7U);

    /* Basic audio (0 SADs) -> 48 kHz (code 3). */
    eld[5] = 0U;
    assert(nv_rs_eld_max_freq_code(eld, 32) == 3U);

    /* 2. Test HDMI enable + disable sequence & exact byte layout. */
    struct nv_rs_kms_device dev = { .h_client = 0xc1d00001U };
    struct nv_rs_kms_head_state hs;
    struct nv_rs_kms_head_commit commit;
    memset(&hs, 0, sizeof(hs));
    memset(&commit, 0, sizeof(commit));
    commit.dpy_id = 0x00000100U;
    commit.connector_type = NV_RS_KMS_CONN_HDMI;
    memcpy(commit.audio_eld, eld, sizeof(eld));
    commit.audio_eld_len = 96U;
    commit.audio_max_freq = 7U;

    call_count = 0; pm_refcount = 0; hda_puts = 0;
    kms_audio_enable_head(&dev, 0, &hs, &commit);
    assert(hs.hw_audio_active);
    assert(call_count == 2);
    assert(pm_refcount == 0 && hda_puts == 1);
    /* Call 0: HDMI unmute (0x00730275, 12B, dpy=+4, mute=+8=0). */
    assert(calls[0].cmd == NV0073_CMD_SPECIFIC_SET_HDMI_AUDIO_MUTESTREAM);
    assert(calls[0].size == 12U);
    assert(rd32(calls[0].payload + 4) == 0x00000100U);
    assert(calls[0].payload[8] == 0U);
    /* Call 1: SET_ELD_AUDIO_CAPS (0x00731144, 120B) while HDA PM active. */
    assert(calls[1].cmd == NV0073_CMD_DFP_SET_ELD_AUDIO_CAPS);
    assert(calls[1].size == 120U);
    assert(calls[1].pm_active_at_call == 1);
    assert(rd32(calls[1].payload + 0x00) == 0U);
    assert(rd32(calls[1].payload + 0x04) == 0x00000100U);
    assert(rd32(calls[1].payload + 0x08) == 96U);
    assert(memcmp(calls[1].payload + 0x0c, eld, 96U) == 0);
    assert(rd32(calls[1].payload + 0x6c) == 7U);
    assert(rd32(calls[1].payload + 0x70) == 3U); /* PD=1 | ELDV=1 */
    assert(rd32(calls[1].payload + 0x74) == 0U); /* deviceEntry=0 */

    /* HDMI power-off disable: SET_ELD_AUDIO_CAPS(ctrl=0,len=0) -> HDMI mute=1. */
    call_count = 0;
    kms_audio_disable_head(&dev, &hs, false);
    assert(!hs.hw_audio_active);
    assert(call_count == 2);
    assert(calls[0].cmd == NV0073_CMD_DFP_SET_ELD_AUDIO_CAPS);
    assert(rd32(calls[0].payload + 0x08) == 0U);
    assert(rd32(calls[0].payload + 0x70) == 0U); /* PD=0, ELDV=0 */
    assert(calls[1].cmd == NV0073_CMD_SPECIFIC_SET_HDMI_AUDIO_MUTESTREAM);
    assert(calls[1].payload[8] == 1U);

    /* 3. Test DP enable + pre-modeset disable sequence. */
    commit.dpy_id = 0x00000200U;
    commit.connector_type = NV_RS_KMS_CONN_DP;
    commit.audio_max_freq = 5U;
    call_count = 0;
    kms_audio_enable_head(&dev, 1, &hs, &commit);
    assert(hs.hw_audio_active);
    assert(call_count == 3);
    assert(calls[0].cmd == NV0073_CMD_DFP_SET_AUDIO_ENABLE && calls[0].size == 12U && calls[0].payload[8] == 1U);
    assert(calls[1].cmd == NV0073_CMD_DP_SET_AUDIO_MUTESTREAM && calls[1].size == 12U && rd32(calls[1].payload + 8) == 0U);
    assert(calls[2].cmd == NV0073_CMD_DFP_SET_ELD_AUDIO_CAPS && rd32(calls[2].payload + 0x70) == 3U);

    call_count = 0;
    kms_audio_disable_head(&dev, &hs, true);
    assert(!hs.hw_audio_active);
    assert(call_count == 3);
    assert(calls[0].cmd == NV0073_CMD_DFP_SET_ELD_AUDIO_CAPS && rd32(calls[0].payload + 0x70) == 1U); /* PD=1, ELDV=0 */
    assert(calls[1].cmd == NV0073_CMD_DP_SET_AUDIO_MUTESTREAM && rd32(calls[1].payload + 8) == 1U);
    assert(calls[2].cmd == NV0073_CMD_DFP_SET_AUDIO_ENABLE && calls[2].payload[8] == 0U);
    /* Pre-modeset kept PD=1, so the final PD=0 obligation remains pending until
     * replacement succeeds or a final disable sends ctrl=0. */
    assert(hs.hw_audio_cleanup_mask == NV_KMS_AUDIO_CLEANUP_ELD);
    assert(hs.hw_audio_cleanup_dpy_id == 0x00000200U);

    /* If replacement fails before kms_audio_enable_head, later final disable sends PD=0. */
    call_count = 0;
    kms_audio_disable_head(&dev, &hs, false);
    assert(call_count == 1);
    assert(calls[0].cmd == NV0073_CMD_DFP_SET_ELD_AUDIO_CAPS && rd32(calls[0].payload + 0x70) == 0U); /* PD=0, ELDV=0 */
    assert(hs.hw_audio_cleanup_mask == 0U && hs.hw_audio_cleanup_dpy_id == 0U);

    /* 4. eDP and DVI must never enable audio. */
    call_count = 0;
    commit.connector_type = NV_RS_KMS_CONN_EDP;
    kms_audio_enable_head(&dev, 0, &hs, &commit);
    commit.connector_type = NV_RS_KMS_CONN_DVI;
    kms_audio_enable_head(&dev, 0, &hs, &commit);
    assert(!hs.hw_audio_active && call_count == 0);

    /* 5. Partial enable failure must NOT mark active and must retain cleanup for progressed controls. */
    memset(&hs, 0, sizeof(hs));
    commit.dpy_id = 0x00000200U;
    commit.connector_type = NV_RS_KMS_CONN_DP;
    commit.audio_max_freq = 5U;
    call_count = 0;
    fail_cmd = NV0073_CMD_DP_SET_AUDIO_MUTESTREAM;
    kms_audio_enable_head(&dev, 1, &hs, &commit);
    assert(!hs.hw_audio_active);
    assert(call_count == 2); /* DP enable succeeded, DP unmute failed -> ELD skipped */
    assert(hs.hw_audio_cleanup_mask == NV_KMS_AUDIO_CLEANUP_DP_DISABLE);
    assert(hs.hw_audio_cleanup_dpy_id == 0x00000200U);

    /* Retrying disable clears the partial DP enable once RM succeeds. */
    fail_cmd = 0U;
    call_count = 0;
    kms_audio_disable_head(&dev, &hs, false);
    assert(call_count == 1 && calls[0].cmd == NV0073_CMD_DFP_SET_AUDIO_ENABLE && calls[0].payload[8] == 0U);
    assert(hs.hw_audio_cleanup_mask == 0U && hs.hw_audio_cleanup_dpy_id == 0U);

    /* 6. Failed disable control retains pending cleanup bit until retried. */
    commit.dpy_id = 0x00000100U;
    commit.connector_type = NV_RS_KMS_CONN_HDMI;
    call_count = 0;
    kms_audio_enable_head(&dev, 0, &hs, &commit);
    assert(hs.hw_audio_active);

    call_count = 0;
    fail_cmd = NV0073_CMD_SPECIFIC_SET_HDMI_AUDIO_MUTESTREAM;
    kms_audio_disable_head(&dev, &hs, false);
    assert(!hs.hw_audio_active);
    assert(hs.hw_audio_cleanup_mask == NV_KMS_AUDIO_CLEANUP_MUTE);
    assert(hs.hw_audio_cleanup_dpy_id == 0x00000100U);

    fail_cmd = 0U;
    call_count = 0;
    kms_audio_disable_head(&dev, &hs, false);
    assert(call_count == 1 && calls[0].cmd == NV0073_CMD_SPECIFIC_SET_HDMI_AUDIO_MUTESTREAM && calls[0].payload[8] == 1U);
    assert(hs.hw_audio_cleanup_mask == 0U && hs.hw_audio_cleanup_dpy_id == 0U);

    /* 7. Live ELD refresh failure on active HDMI preserves ELD + mute cleanup bits. */
    call_count = 0;
    kms_audio_enable_head(&dev, 0, &hs, &commit);
    assert(hs.hw_audio_active);
    fail_cmd = NV0073_CMD_DFP_SET_ELD_AUDIO_CAPS;
    call_count = 0;
    kms_audio_enable_head(&dev, 0, &hs, &commit);
    assert(!hs.hw_audio_active);
    assert(hs.hw_audio_cleanup_mask == (NV_KMS_AUDIO_CLEANUP_ELD | NV_KMS_AUDIO_CLEANUP_MUTE));
    assert(hs.hw_audio_cleanup_dpy_id == 0x00000100U);

    /* Switching to another display while prior cleanup still fails keeps old display ID intact. */
    commit.dpy_id = 0x00000200U;
    commit.connector_type = NV_RS_KMS_CONN_DP;
    kms_audio_enable_head(&dev, 0, &hs, &commit);
    assert(!hs.hw_audio_active);
    assert(hs.hw_audio_cleanup_dpy_id == 0x00000100U);
    assert(hs.hw_audio_cleanup_mask == NV_KMS_AUDIO_CLEANUP_ELD);

    /* Cross-head handoff transfers pending cleanup to successor if successor fails first control. */
    dev.heads[0] = hs;
    memset(&dev.heads[1], 0, sizeof(dev.heads[1]));
    commit.dpy_id = 0x00000100U;
    commit.connector_type = NV_RS_KMS_CONN_HDMI;
    fail_cmd = NV0073_CMD_SPECIFIC_SET_HDMI_AUDIO_MUTESTREAM;
    kms_audio_enable_head(&dev, 1, &dev.heads[1], &commit);
    assert(!dev.heads[1].hw_audio_active);
    assert(dev.heads[0].hw_audio_cleanup_mask == 0U && dev.heads[0].hw_audio_cleanup_dpy_id == 0U);
    assert(dev.heads[1].hw_audio_cleanup_mask == NV_KMS_AUDIO_CLEANUP_ELD);
    assert(dev.heads[1].hw_audio_cleanup_dpy_id == 0x00000100U);

    /* Retrying on successor clears transferred cleanup once RM succeeds. */
    fail_cmd = 0U;
    kms_audio_enable_head(&dev, 1, &dev.heads[1], &commit);
    assert(dev.heads[1].hw_audio_active);
    assert(dev.heads[1].hw_audio_cleanup_mask == 0U && dev.heads[1].hw_audio_cleanup_dpy_id == 0U);

    /* 8. Failed pm_runtime_get_sync skips SET_ELD_AUDIO_CAPS, balances PM refcount,
     *    releases HDA PCI ref, and preserves pending cleanup for retry. */
    pm_get_rc = -19; /* -ENODEV */
    call_count = 0;
    pm_refcount = 0;
    hda_puts = 0;
    kms_audio_disable_head(&dev, &dev.heads[1], false);
    assert(!dev.heads[1].hw_audio_active);
    assert(pm_refcount == 0 && hda_puts == 1);
    /* ELD skipped due to failed HDA resume -> ELD cleanup bit retained; HDMI mute still ran. */
    assert(call_count == 1 && calls[0].cmd == NV0073_CMD_SPECIFIC_SET_HDMI_AUDIO_MUTESTREAM);
    assert(dev.heads[1].hw_audio_cleanup_mask == NV_KMS_AUDIO_CLEANUP_ELD);
    assert(dev.heads[1].hw_audio_cleanup_dpy_id == 0x00000100U);

    /* 9. Video handoff to another head WITHOUT eligible ELD still drains or adopts
     *    leftover display-scoped audio cleanup from the old head. */
    memset(&dev.heads[0], 0, sizeof(dev.heads[0]));
    commit.dpy_id = 0x00000100U;
    commit.connector_type = NV_RS_KMS_CONN_HDMI;
    commit.audio_eld_len = 0U;
    /* While HDA resume still fails, adoption moves the pending obligation onto head 0. */
    kms_audio_enable_head(&dev, 0, &dev.heads[0], &commit);
    assert(dev.heads[1].hw_audio_cleanup_mask == 0U && dev.heads[1].hw_audio_cleanup_dpy_id == 0U);
    assert(dev.heads[0].hw_audio_cleanup_mask == NV_KMS_AUDIO_CLEANUP_ELD);
    assert(dev.heads[0].hw_audio_cleanup_dpy_id == 0x00000100U);
    /* Once HDA resume succeeds, disabling head 0 sends final PD=0 and clears the mask. */
    pm_get_rc = 0;
    call_count = 0;
    kms_audio_disable_head(&dev, &dev.heads[0], false);
    assert(call_count == 1 && calls[0].cmd == NV0073_CMD_DFP_SET_ELD_AUDIO_CAPS &&
           rd32(calls[0].payload + 0x70) == 0U);
    assert(dev.heads[0].hw_audio_cleanup_mask == 0U && dev.heads[0].hw_audio_cleanup_dpy_id == 0U);

    return 0;
}
"""
        )

        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "test_audio_eld"
            subprocess.run(
                ["cc", "-Wall", "-Werror", "-x", "c", "-", "-o", str(exe)],
                input=harness,
                text=True,
                check=True,
            )
            subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    unittest.main()
