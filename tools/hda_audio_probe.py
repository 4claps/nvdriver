#!/usr/bin/env python3
"""Report the state of a GPU's HDMI/DP audio function (PCI function 1, snd_hda_intel).

The audio controller is driven by Linux's snd_hda_intel, not by nvidia_rs. What a
display driver adds is the sink side: presence detect and the ELD (EDID-Like Data)
that snd_hda_codec_hdmi reads from the codec. This tool records both, read-only:

  python3 tools/hda_audio_probe.py --bdf 0000:01:00.0            # JSON to stdout
  python3 tools/hda_audio_probe.py --bdf 0000:01:00.0 --pcm-test # + 1 s of silence per PCM

--pcm-test plays silence (aplay, S16_LE, 2 ch, 48 kHz) on every playback device of
the card, which opens the HDMI stream; it writes nothing else. It needs root or the
audio group (otherwise aplay reports "Cannot get card index"). Before and after each
aplay the card index must still belong to the audio function (/sys/class/sound/cardN/device);
otherwise that device's result is rc null with the reason, not aplay's. The same check runs
after the /proc/asound reads. A read error or a mapping mismatch drops codecs, ELDs and
PCMs and sets "error". Exit status: 0 when the audio function exists, 2 when the GPU has
no function 1.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

PIN_RE = re.compile(r"^Node (0x[0-9a-fA-F]+) \[Pin Complex\]")
DEFAULT_RE = re.compile(r"^\s*Pin Default (0x[0-9a-fA-F]+): \[([^\]]+)\]\s*(.*)$")
DEV_RE = re.compile(r"^\s*\*?Dev (\d+): PD = (\d+), ELDV = (\d+), IA = (\d+)")
UNSOL_RE = re.compile(r"^\s*Unsolicited: tag=([0-9a-fA-F]+), enabled=(\d)")
PINCTL_RE = re.compile(r"^\s*Pin-ctls: (0x[0-9a-fA-F]+)")


def parse_codec(text):
    """Parse one /proc/asound/cardN/codec#M file into codec identity and HDMI/DP pins."""
    codec = {"name": None, "vendor_id": None, "subsystem_id": None, "pins": []}
    pin = None
    for line in text.splitlines():
        if line.startswith("Codec: "):
            codec["name"] = line[len("Codec: "):].strip()
        elif line.startswith("Vendor Id: "):
            codec["vendor_id"] = int(line.split()[2], 16)
        elif line.startswith("Subsystem Id: "):
            codec["subsystem_id"] = int(line.split()[2], 16)
        m = PIN_RE.match(line)
        if m:
            pin = {"nid": int(m.group(1), 16), "connectivity": None, "location": None,
                   "pin_ctls": None, "unsol_enabled": None, "devices": []}
            codec["pins"].append(pin)
            continue
        if line.startswith("Node "):
            pin = None
            continue
        if pin is None:
            continue
        m = DEFAULT_RE.match(line)
        if m:
            pin["default_cfg"] = int(m.group(1), 16)
            pin["connectivity"] = m.group(2)
            pin["location"] = m.group(3).strip()
            continue
        m = PINCTL_RE.match(line)
        if m:
            pin["pin_ctls"] = int(m.group(1), 16)
            continue
        m = UNSOL_RE.match(line)
        if m:
            pin["unsol_enabled"] = m.group(2) == "1"
            continue
        m = DEV_RE.match(line)
        if m:
            pin["devices"].append({"dev": int(m.group(1)), "pd": int(m.group(2)),
                                   "eldv": int(m.group(3)), "ia": int(m.group(4))})
    return codec


ELD_INT_KEYS = {"monitor_present", "eld_valid", "sad_count"}


def parse_eld(text):
    """Parse one /proc/asound/cardN/eld#M.D file (tab-separated key/value lines)."""
    out = {}
    for line in text.splitlines():
        parts = line.split(None, 1)
        if not parts:
            continue
        key, val = parts[0], (parts[1].strip() if len(parts) > 1 else "")
        # only the numeric fields become ints; monitor_name stays text ("007" keeps its zeros)
        out[key] = int(val) if key in ELD_INT_KEYS and re.fullmatch(r"-?\d+", val) else val
    return {"monitor_present": out.get("monitor_present"), "eld_valid": out.get("eld_valid"),
            "monitor_name": out.get("monitor_name"), "connection_type": out.get("connection_type"),
            "sad_count": out.get("sad_count")}


def audio_bdf(gpu_bdf):
    if not re.fullmatch(r"[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]", gpu_bdf):
        raise ValueError(f"bad PCI address: {gpu_bdf!r}")
    return gpu_bdf[:-1].lower() + "1"  # sysfs names use lowercase hex


def card_function(sys_root, card):
    """PCI function that ALSA card index `card` belongs to now, or None when there is no such card."""
    link = Path(sys_root, "class/sound", f"card{card}", "device")
    return os.path.basename(os.path.realpath(link)) if link.exists() else None


def probe(gpu_bdf, sys_root="/sys", proc_root="/proc", pcm_test=False, runner=subprocess.run):
    fn1 = audio_bdf(gpu_bdf)
    dev = Path(sys_root, "bus/pci/devices", fn1)
    result = {"gpu_bdf": gpu_bdf, "audio_bdf": fn1, "present": dev.exists(), "driver": None,
              "card": None, "codecs": [], "elds": {}, "pcm": [], "pcm_test": {}, "error": None}
    if not result["present"]:
        return result
    for name in ("vendor", "device"):
        f = dev / name
        result[name] = f.read_text().strip() if f.exists() else None
    drv = dev / "driver"
    result["driver"] = os.path.basename(os.readlink(drv)) if drv.is_symlink() else None
    cards = sorted((dev / "sound").glob("card*")) if (dev / "sound").is_dir() else []
    if not cards:
        return result
    card = int(cards[0].name[len("card"):])
    result["card"] = card
    asound = Path(proc_root, "asound", f"card{card}")
    proc_error = None
    try:
        for f in sorted(asound.glob("codec#*")):
            c = parse_codec(f.read_text(errors="replace"))
            c["file"] = f.name
            result["codecs"].append(c)
        for f in sorted(asound.glob("eld#*")):
            result["elds"][f.name[len("eld#"):]] = parse_eld(f.read_text(errors="replace"))
        result["pcm"] = sorted(int(p.name[3:-1]) for p in asound.glob("pcm*p") if p.name[3:-1].isdigit())
    except OSError as e:
        # A procfs entry can disappear after discovery while the sysfs mapping still resolves.
        proc_error = f"cannot read /proc/asound for card index {card}: {e}"
    # The function can be unbound or removed and its card index reused by another card: what was read under
    # the index, and an aplay result, counts only when the index still belongs to this function afterwards.
    unmapped = f"card index {card} no longer maps to {fn1}"
    if proc_error or card_function(sys_root, card) != fn1:
        result.update(codecs=[], elds={}, pcm=[], error=proc_error or unmapped)
        return result
    if pcm_test:
        moved = {"rc": None, "stderr": unmapped}
        for d in result["pcm"]:
            entry = moved
            if card_function(sys_root, card) == fn1:
                cmd = ["aplay", "-q", "-D", f"hw:{card},{d}", "-f", "S16_LE", "-c", "2", "-r", "48000",
                       "-d", "1", "/dev/zero"]
                try:
                    r = runner(cmd, capture_output=True, text=True, timeout=15)
                    entry = {"rc": r.returncode, "stderr": (r.stderr or "").strip()[:200]}
                except (OSError, subprocess.TimeoutExpired) as e:
                    entry = {"rc": None, "stderr": str(e)[:200]}
                if card_function(sys_root, card) != fn1:
                    entry = moved
            result["pcm_test"][str(d)] = dict(entry)
    return result


def summary(r):
    """One line for logs: driver, card, codec, pins, presence/ELD per device, PCM test result."""
    if not r["present"]:
        return f"{r['audio_bdf']}: no audio function"
    if r["error"]:
        return f"{r['audio_bdf']} driver={r['driver']} card={r['card']}: {r['error']}"
    codec = r["codecs"][0] if r["codecs"] else {}
    pins = sum(len(c["pins"]) for c in r["codecs"])
    devs = [d for c in r["codecs"] for p in c["pins"] for d in p["devices"]]
    if devs:  # per-device PD lines (printed only when the codec has dp_mst)
        presence = str(sum(d["pd"] for d in devs))
    elif r["elds"]:  # otherwise the ELD's monitor_present is the only presence observation
        presence = f"{sum(1 for e in r['elds'].values() if e.get('monitor_present') == 1)}(eld)"
    else:
        presence = "n/a"
    eld = sum(1 for e in r["elds"].values() if e.get("eld_valid") == 1)
    pcm = " ".join(f"{d}:rc{r['pcm_test'][str(d)]['rc']}" if str(d) in r["pcm_test"] else str(d)
                   for d in r["pcm"])
    vid = codec.get("vendor_id")
    vid_s = f"0x{vid:08x}" if vid is not None else None
    return (f"{r['audio_bdf']} driver={r['driver']} card={r['card']} codec={vid_s} pins={pins} "
            f"presence={presence} eld_valid={eld}/{len(r['elds'])} pcm=[{pcm}]")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bdf", required=True, help="GPU PCI address (function 0), e.g. 0000:01:00.0")
    p.add_argument("--pcm-test", action="store_true", help="play 1 s of silence on every playback device")
    p.add_argument("--summary", action="store_true", help="print one summary line instead of JSON")
    p.add_argument("--sys-root", default="/sys", help=argparse.SUPPRESS)
    p.add_argument("--proc-root", default="/proc", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    try:
        r = probe(a.bdf, a.sys_root, a.proc_root, a.pcm_test)
    except ValueError as e:
        p.error(str(e))
    print(summary(r) if a.summary else json.dumps(r, indent=2, sort_keys=True))
    return 0 if r["present"] else 2


if __name__ == "__main__":
    sys.exit(main())
