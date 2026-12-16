# HDMI/DP audio (PCI function 1)

In the 2026-12-14 run at master `461349c7`, the GTX 1060 3GB (GP106) audio controller worked
alongside `nvidia_rs` in a VFIO guest (Ubuntu kernel 6.8.0-155, one monitor attached). Presence
detect and ELD stayed at 0 throughout the run.

Master now records valid HDMI ELD and successful ALSA playback on an RTX 4060 (AD107) in a VFIO
guest. PR #1663 (`ed1243e4`) wires HDMI/DP audio ELD and stream mute via NV0073 RM controls.
See the [RTX 4060 field report](FIELD-REPORT-rtx-4060-ad107-desktop-video.md) from PR #1667.

## How the pieces fit

A display GPU usually exposes an HDA (High Definition Audio) controller as PCI function `.1`
(for example `10de:10f1` on GP106). Linux drives it with `snd_hda_intel` and
`snd_hda_codec_hdmi`, not with `nvidia_rs`. The audio samples travel inside the HDMI/DP link that the
display side drives, so the display driver must:

1. bring up the link (mode set and scanout on a head/SOR),
2. enable audio on that link,
3. report the sink to the codec: presence detect plus the ELD (EDID-Like Data, the sink's audio
   formats taken from its EDID). `snd_hda_codec_hdmi` reads it as `/proc/asound/cardN/eld#P.D`.

NVIDIA's public description: <https://download.nvidia.com/XFree86/gpu-hdmi-audio-document/>.
The public RM control interface names the last two steps `NV0073_CTRL_CMD_DFP_SET_ELD_AUDIO_CAPS`
(`0x731144`) and `NV0073_CTRL_CMD_DFP_SET_AUDIO_ENABLE` (`0x731150`) in `ctrl0073dfp.h`.

## GP106 driver state at `461349c7`

- `0x731144` and `0x731150` are registered in `src/nvidia/src/rmapi/control_table.rs`.
- DP/DSC parameter blocks set `bEnableAudioOverRightPanel = NV_FALSE` (`src/nvidia/src/gpu/dp_dsc.rs`).
- `OBJHDACODEC` appears only as an engine in the init/load tables (`src/nvidia/src/gpu/engine_bodies*.rs`).
- The DRM driver exposes HDMI connectors, but on GP106 they report `connected` with a 0-byte EDID and
  a mode set fails (`failed to create dumb buffer: Cannot allocate memory`), the same as #1449.

Mode setting was the blocker in this run. On Pascal (pre-GSP), #1426 carries the EVO scanout
work that step 1 depends on.

## Measurements

Collected with `tools/hda_audio_probe.py` and a phase script that rebinds `snd_hda_intel` around
`nvidia_rs` load and unload. Phases:

| Phase | State |
|---|---|
| nodrv | `nvidia_rs` unbound and unloaded, `snd_hda_intel` probed |
| core-hot | `nvidia_rs` loaded (`tools/dev_reload.sh`) while `snd_hda_intel` stays bound |
| core | `snd_hda_intel` re-probed with `nvidia_rs` loaded |
| drm | plus `nvidia_rs_modeset virtual_display=0` and `nvidia_rs_drm modeset=1 fbdev=0` |
| drm-mode | during a `modetest -s` attempt on the first connected connector |
| undrm | DRM and modeset modules removed |
| reload | full `nvidia_rs` reload with `snd_hda_intel` bound |

### GTX 1060 3GB (GP106), master `461349c7`

VFIO guest, Ubuntu kernel 6.8.0-155, one monitor attached to the card.

| Phase | fn .1 driver | Codec | Pins | ELD entries (present / valid) | PCM 3, 7, 8, 9 (1 s silence) | HDA errors | BUG/WARN |
|---|---|---|---|---|---|---|---|
| nodrv | snd_hda_intel | `0x10de0084` | 6 | 16 × 0 / 0 | all rc 0 | 0 | 0 |
| core-hot | snd_hda_intel | `0x10de0084` | 6 | 16 × 0 / 0 | all rc 0 | 0 | 0 |
| core | snd_hda_intel | `0x10de0084` | 6 | 16 × 0 / 0 | all rc 0 | 0 | 0 |
| drm | snd_hda_intel | `0x10de0084` | 6 | 16 × 0 / 0 | all rc 0 | 0 | 0 |
| drm-mode | snd_hda_intel | `0x10de0084` | 6 | 16 × 0 / 0 | all rc 0 | 0 | 0 |
| undrm | snd_hda_intel | `0x10de0084` | 6 | 16 × 0 / 0 | all rc 0 | 0 | 0 |
| reload | snd_hda_intel | `0x10de0084` | 6 | 16 × 0 / 0 | all rc 0 | 0 | 0 |

### Stock reference: GTX 1080 Ti (GP102), NVIDIA 580.196.07

Bare metal, HDMI to an audio receiver: codec `0x10de0082`, 6 pins. On the connected pin, presence = 1
and ELD valid = 1, connection type HDMI, 9 short audio descriptors. PCM devices 3, 7, 8 and 9.

### GTX 1650 (TU117)

Queued; this section will be filled in from the same phase script.

## What the GP106 measurements show

- **Function 1 does not depend on the nvidia_rs lifecycle.** Loading, unbinding, reloading and the
  DRM modules produced no HDA errors and no BUG/WARN while `snd_hda_intel` stayed bound. Keeping it
  bound during `dev_reload.sh` is safe on this card.
- **The controller side works.** Every PCM opens and plays silence (rc 0). That shows controller DMA
  and stream setup, not sound at the sink.
- **No sink information.** Presence and ELD stayed at 0 in every phase, including `nodrv` with the
  VBIOS/GOP console. The stock driver filled them in on the reference GTX 1080 Ti.
- **GP106 audio depends on mode setting.** After a successful HDMI/DP mode set, audio needs
  `SET_AUDIO_ENABLE` on the active link and `SET_ELD_AUDIO_CAPS` with the sink's EDID audio block.

## Running the probe

```sh
# snd_hda_intel must be loaded and bound to function .1
python3 tools/hda_audio_probe.py --bdf 0000:01:00.0 --summary
sudo python3 tools/hda_audio_probe.py --bdf 0000:01:00.0 --pcm-test   # JSON, plays 1 s of silence per PCM
```

`--pcm-test` needs root or membership in the `audio` group; without it `aplay` fails with
`Cannot get card index`. The probe only reads `/sys` and `/proc` and opens PCMs for playback.
