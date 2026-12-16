"""Offline tests for tools/hda_audio_probe.py: synthetic sysfs/procfs trees, no device access.

The codec and ELD text follows the format of Linux's /proc/asound files; the pin block is
trimmed from a GP102 HDMI/DP codec (0x10de0082) with one sink connected under a display driver.
"""
import errno
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import hda_audio_probe as hp

CODEC = """Codec: Nvidia GPU 82 HDMI/DP
Address: 0
AFG Function Id: 0x1 (unsol 0)
Vendor Id: 0x10de0082
Subsystem Id: 0x14623602
Revision Id: 0x100100
No Modem Function Group found
Node 0x04 [Pin Complex] wcaps 0x407381: 8-Channels Digital CP
  Pincap 0x09000094: OUT Detect HBR HDMI DP
  Pin Default 0x185600f0: [Jack] Digital Out at Int HDMI
    Conn = Digital, Color = Unknown
    DefAssociation = 0xf, Sequence = 0x0
  Pin-ctls: 0x00:
  Unsolicited: tag=04, enabled=1
  Devices: 4
    *Dev 00: PD = 0, ELDV = 0, IA = 0, Connections [ 0x0a* 0x0b 0x0c 0x0d ]
     Dev 01: PD = 0, ELDV = 0, IA = 0, Connections [ 0x0a* 0x0b 0x0c 0x0d ]
  Connection: 4
     0x0a* 0x0b 0x0c 0x0d
Node 0x05 [Pin Complex] wcaps 0x407381: 8-Channels Digital CP
  Pincap 0x09000094: OUT Detect HBR HDMI DP
  Pin Default 0x185600f0: [Jack] Digital Out at Int HDMI
    Conn = Digital, Color = Unknown
    DefAssociation = 0xf, Sequence = 0x0
  Pin-ctls: 0x40: OUT
  Unsolicited: tag=05, enabled=1
  Devices: 4
    *Dev 00: PD = 1, ELDV = 1, IA = 0, Connections [ 0x0a* 0x0b 0x0c 0x0d ]
     Dev 01: PD = 0, ELDV = 0, IA = 0, Connections [ 0x0a* 0x0b 0x0c 0x0d ]
  Connection: 4
     0x0a* 0x0b 0x0c 0x0d
Node 0x08 [Pin Complex] wcaps 0x407381: 8-Channels Digital CP
  Pincap 0x09000094: OUT Detect HBR HDMI DP
  Pin Default 0x585600f0: [N/A] Digital Out at Int HDMI
  Pin-ctls: 0x00:
  Unsolicited: tag=00, enabled=0
Node 0x0a [Audio Output] wcaps 0x62b1: 8-Channels Digital Stripe
  Converter: stream=0, channel=0
"""

ELD_VALID = "monitor_present\t\t1\neld_valid\t\t1\nmonitor_name\t\tTest Sink\nconnection_type\t\tHDMI\n" \
    "eld_version\t\t[0x2] CEA-861D or below\nsad_count\t\t9\n"
ELD_EMPTY = "monitor_present\t\t0\neld_valid\t\t0\n"


def map_card(sysr, card, bdf):
    """Point /sys/class/sound/cardN/device at PCI function `bdf`, as ALSA does for the card's parent."""
    entry = Path(sysr, "class/sound", f"card{card}")
    entry.mkdir(parents=True, exist_ok=True)
    (entry / "device").unlink(missing_ok=True)
    (entry / "device").symlink_to(Path(sysr, "bus/pci/devices", bdf))


def tree(root, driver="snd_hda_intel", card=1, with_fn1=True):
    sysr, procr = Path(root, "sys"), Path(root, "proc")
    if with_fn1:
        dev = sysr / "bus/pci/devices/0000:01:00.1"
        (dev / "sound" / f"card{card}").mkdir(parents=True)
        (dev / "vendor").write_text("0x10de\n")
        (dev / "device").write_text("0x10ef\n")
        drvdir = sysr / "bus/pci/drivers" / driver
        drvdir.mkdir(parents=True)
        os.symlink(drvdir, dev / "driver")
        asound = procr / "asound" / f"card{card}"
        asound.mkdir(parents=True)
        (asound / "codec#0").write_text(CODEC)
        (asound / "eld#0.0").write_text(ELD_EMPTY)
        (asound / "eld#0.4").write_text(ELD_VALID)
        for d in (3, 7):
            (asound / f"pcm{d}p").mkdir()
        (asound / "pcm2c").mkdir()
        map_card(sysr, card, "0000:01:00.1")
    else:
        (sysr / "bus/pci/devices").mkdir(parents=True)
    return str(sysr), str(procr)


class ParseTests(unittest.TestCase):
    def test_codec_identity_and_pins(self):
        c = hp.parse_codec(CODEC)
        self.assertEqual(c["name"], "Nvidia GPU 82 HDMI/DP")
        self.assertEqual(c["vendor_id"], 0x10de0082)
        self.assertEqual(c["subsystem_id"], 0x14623602)
        self.assertEqual([p["nid"] for p in c["pins"]], [0x04, 0x05, 0x08])
        live = c["pins"][1]
        self.assertEqual(live["connectivity"], "Jack")
        self.assertEqual(live["pin_ctls"], 0x40)
        self.assertTrue(live["unsol_enabled"])
        self.assertEqual(live["devices"][0], {"dev": 0, "pd": 1, "eldv": 1, "ia": 0})
        self.assertEqual(c["pins"][2]["connectivity"], "N/A")
        self.assertEqual(c["pins"][2]["devices"], [])

    def test_audio_output_node_is_not_a_pin(self):
        c = hp.parse_codec(CODEC)
        self.assertNotIn(0x0a, [p["nid"] for p in c["pins"]])

    def test_eld(self):
        self.assertEqual(hp.parse_eld(ELD_VALID), {"monitor_present": 1, "eld_valid": 1, "monitor_name": "Test Sink",
                                                   "connection_type": "HDMI", "sad_count": 9})
        e = hp.parse_eld(ELD_EMPTY)
        self.assertEqual((e["monitor_present"], e["eld_valid"], e["sad_count"]), (0, 0, None))

    def test_numeric_looking_monitor_name_stays_text(self):
        e = hp.parse_eld("monitor_present\t\t1\neld_valid\t\t1\nmonitor_name\t\t007\nsad_count\t\t2\n")
        self.assertEqual((e["monitor_name"], e["sad_count"]), ("007", 2))

    def test_bad_bdf(self):
        with self.assertRaises(ValueError):
            hp.audio_bdf("01:00.0")
        self.assertEqual(hp.audio_bdf("0000:01:00.0"), "0000:01:00.1")

    def test_uppercase_bdf_matches_sysfs_name(self):
        self.assertEqual(hp.audio_bdf("0000:0A:00.0"), "0000:0a:00.1")


class ProbeTests(unittest.TestCase):
    def test_probe_and_summary(self):
        with tempfile.TemporaryDirectory() as d:
            s, p = tree(d)
            r = hp.probe("0000:01:00.0", s, p)
        self.assertTrue(r["present"])
        self.assertEqual((r["driver"], r["card"], r["pcm"]), ("snd_hda_intel", 1, [3, 7]))
        self.assertEqual(r["elds"]["0.4"]["eld_valid"], 1)
        self.assertEqual(hp.summary(r), "0000:01:00.1 driver=snd_hda_intel card=1 codec=0x10de0082 pins=3 "
                                        "presence=1 eld_valid=1/2 pcm=[3 7]")

    def test_pcm_test_uses_runner_per_playback_device(self):
        calls = []

        def runner(cmd, **kw):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 1 if cmd[3] == "hw:1,7" else 0, "", "busy")

        with tempfile.TemporaryDirectory() as d:
            s, p = tree(d)
            r = hp.probe("0000:01:00.0", s, p, pcm_test=True, runner=runner)
        self.assertEqual([c[3] for c in calls], ["hw:1,3", "hw:1,7"])
        self.assertEqual(r["pcm_test"]["7"], {"rc": 1, "stderr": "busy"})
        self.assertTrue(hp.summary(r).endswith("pcm=[3:rc0 7:rc1]"))

    def test_pcm_test_not_verified_when_card_index_moves_to_another_device(self):
        calls = []

        with tempfile.TemporaryDirectory() as d:
            s, p = tree(d)
            Path(s, "bus/pci/devices/0000:02:00.1").mkdir()  # the other card's function

            def runner(cmd, **kw):
                # The function goes away during the first attempt and card 1 now belongs to another device.
                calls.append(cmd)
                map_card(s, 1, "0000:02:00.1")
                return subprocess.CompletedProcess(cmd, 0, "", "")

            r = hp.probe("0000:01:00.0", s, p, pcm_test=True, runner=runner)
            self.assertEqual(hp.card_function(s, 1), "0000:02:00.1")
        self.assertEqual([c[3] for c in calls], ["hw:1,3"])  # no attempt on the reassigned index
        for dev in ("3", "7"):
            self.assertEqual(r["pcm_test"][dev], {"rc": None, "stderr": "card index 1 no longer maps to 0000:01:00.1"})
        self.assertTrue(hp.summary(r).endswith("pcm=[3:rcNone 7:rcNone]"))

    def test_pcm_test_skips_card_index_that_has_gone(self):
        calls = []
        with tempfile.TemporaryDirectory() as d:
            s, p = tree(d)
            Path(s, "class/sound/card1/device").unlink()
            r = hp.probe("0000:01:00.0", s, p, pcm_test=True, runner=lambda cmd, **kw: calls.append(cmd))
        self.assertEqual(calls, [])
        # Gone before the /proc reads were checked: the whole card is unattributed, no PCM is tested.
        self.assertEqual((r["error"], r["pcm"], r["pcm_test"]), ("card index 1 no longer maps to 0000:01:00.1", [], {}))

    def test_procfs_fields_dropped_when_card_index_moves_during_reads(self):
        calls = []
        with tempfile.TemporaryDirectory() as d:
            s, p = tree(d)
            Path(s, "bus/pci/devices/0000:02:00.1").mkdir()
            parse_eld = hp.parse_eld

            def moving_parse_eld(text):
                map_card(s, 1, "0000:02:00.1")  # card 1 is handed to another device mid-read
                return parse_eld(text)

            with mock.patch.object(hp, "parse_eld", moving_parse_eld):
                r = hp.probe("0000:01:00.0", s, p, pcm_test=True, runner=lambda cmd, **kw: calls.append(cmd))
        self.assertEqual(calls, [])
        self.assertEqual((r["card"], r["codecs"], r["elds"], r["pcm"], r["pcm_test"]), (1, [], {}, [], {}))
        self.assertEqual(r["error"], "card index 1 no longer maps to 0000:01:00.1")
        self.assertEqual(hp.summary(r), "0000:01:00.1 driver=snd_hda_intel card=1: "
                                        "card index 1 no longer maps to 0000:01:00.1")

    def test_procfs_fields_dropped_when_discovered_file_disappears(self):
        read_text = Path.read_text
        for name in ("codec#0", "eld#0.4"):
            for read_errno in (errno.ENOENT, errno.ENODEV, errno.ESTALE, errno.EACCES):
                with self.subTest(name=name, read_errno=read_errno), tempfile.TemporaryDirectory() as d:
                    s, p = tree(d)
                    vanished = Path(p, "asound/card1", name)
                    runner = mock.Mock()

                    def read_after_removal(path, *args, **kwargs):
                        if path == vanished:
                            path.unlink()  # already discovered by glob, but gone when opened
                            if read_errno != errno.ENOENT:
                                raise OSError(read_errno, os.strerror(read_errno), str(path))
                        return read_text(path, *args, **kwargs)

                    with mock.patch.object(Path, "read_text", read_after_removal):
                        r = hp.probe("0000:01:00.0", s, p, pcm_test=True, runner=runner)
                    self.assertFalse(vanished.exists())
                    self.assertEqual(hp.card_function(s, 1), "0000:01:00.1")
                    self.assertTrue(r["present"])
                    self.assertEqual((r["card"], r["codecs"], r["elds"], r["pcm"], r["pcm_test"]),
                                     (1, [], {}, [], {}))
                    self.assertIn(name, r["error"])
                    runner.assert_not_called()

    def test_presence_from_eld_without_device_lines(self):
        # codecs without dp_mst print no "Dev NN: PD = ..." lines; the ELD is then the presence source
        legacy = "\n".join(ln for ln in CODEC.splitlines() if "Dev 0" not in ln and "Devices:" not in ln) + "\n"
        with tempfile.TemporaryDirectory() as d:
            s, p = tree(d)
            Path(p, "asound/card1/codec#0").write_text(legacy)
            r = hp.probe("0000:01:00.0", s, p)
        self.assertIn("presence=1(eld) eld_valid=1/2", hp.summary(r))

    def test_unbound_function_has_no_card(self):
        with tempfile.TemporaryDirectory() as d:
            s, p = tree(d)
            os.unlink(Path(s, "bus/pci/devices/0000:01:00.1/driver"))
            os.rmdir(Path(s, "bus/pci/devices/0000:01:00.1/sound/card1"))
            r = hp.probe("0000:01:00.0", s, p)
        self.assertEqual((r["driver"], r["card"], r["codecs"]), (None, None, []))

    def test_missing_function_exits_2(self):
        with tempfile.TemporaryDirectory() as d:
            s, p = tree(d, with_fn1=False)
            self.assertEqual(hp.main(["--bdf", "0000:01:00.0", "--summary", "--sys-root", s, "--proc-root", p]), 2)


if __name__ == "__main__":
    unittest.main()
