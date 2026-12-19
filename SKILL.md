---
name: audio-enhance
description: "Use when voice recordings need podcast-grade cleanup."
version: 1.0.0
author: JuruOlah
license: MIT
platforms: [windows, linux]
metadata:
  hermes:
    tags: [audio, podcast, speech-enhancement, denoise, loudness, on-prem, ffmpeg]
    related_skills: []
---

# Podcast Audio Enhance (on-prem)

## When to use

User has a dirty voice recording (phone/laptop mic, room noise, hiss, hum, uneven
level, quiet) and wants it to sound like a podcast: clean, present, loud, consistent.
Triggers: "bikin audionya kayak podcast", "bersihin noise rekaman", "enhance audio
rekaman", "naikin kualitas rekaman suara", "podcast audio cleanup", "denoise voice".

Do NOT use for music mixing, multi-speaker separation, or ASR-only preprocessing
(use DeepFilterNet for that, see `references/models.md`).

## What it does

Five stages, all local (no cloud API, no upload):

| Stage | Tool / model | License | Runs on |
|-------|--------------|---------|---------|
| 1 decode | ffmpeg -> 48 kHz mono f32 | - | CPU |
| 2 isolate (denoise) | **Inworld Voice Isolator v1** (64M, 48 kHz, 8 s windows) via `inworldvoice` Rust CLI | Apache-2.0 | Vulkan or Dx12 GPU (~8-10x RT on RTX 5070 Ti), CPU fallback |
| 3 restore (optional) | **Resemble Enhance** ONNX fp16 (denoise + BWE, 44.1 kHz) | MIT | WSL CUDA, else CPU (slow) |
| 4 master | ffmpeg DSP chain: HPF 75 Hz -> low-mid cut -> presence +4 dB @ 3.3 kHz -> air +3.5 dB @ 9 kHz -> de-esser -> 2:1 compressor -> static gain -> -1.5 dBTP limiter | - | CPU (seconds) |
| 5 verify | LUFS / TP / LRA (ebur128), SNR, LTASS presence, DNSMOS P.835 + P.808 | - | CPU |

Measured on a Windows Sound Recorder `.m4a` (17.8 s, 48 kHz stereo, laptop mic,
noise floor -38 dBFS, SNR ~22 dB):

```
                DNSMOS SIG   BAK   OVRL   P808    LUFS     TP
input                 2.01  1.40   1.39   2.79   -18.1   -3.4
after isolate         3.60  4.08   3.34   4.00   -25.6   -8.1  (mono, pre-master)
after master          3.61  3.98   3.30   4.02   -16.0   -1.5  (<- podcast deliverable)
presence 3-8k (re 1k): -14.3 dB -> -10.7 dB; wall clock 8.8 s on GPU
```

(input LUFS/TP is the stereo source measured by ebur128; the isolate/master
figures are the mono chain as reported by the tool.)

## Quick start

```bash
# Windows (bash). Venv + models must exist - see references/setup.md
PY="C:/Users/rubya/.venvs/audio-enhance/Scripts/python.exe"
SK="C:/Users/rubya/AppData/Local/JuruOlah/skills/media/audio-enhance/scripts/podcast_enhance.py"

"$PY" "$SK" "C:/path/to/recording.m4a" --format all
# -> recording_podcast.wav (48k/24-bit), .m4a (AAC 256k), .mp3 (192k), .report.json
```

On this machine the venv lives at `C:/Users/rubya/.venvs/audio-enhance` and the
skill at `C:/Users/rubya/AppData/Local/JuruOlah/skills/media/audio-enhance`.

Useful flags:

| Flag | Default | Purpose |
|------|---------|---------|
| `-o BASE` | `<input>_podcast` | output base path |
| `--format m4a\|wav\|mp3\|all` | `m4a` | extra deliverables (wav always written) |
| `--target-i` / `--tp` | `-16` / `-1.5` | loudness + true-peak ceiling (podcast standard) |
| `--preset flat` | `podcast` | skip the EQ shaping (HPF + de-ess + comp only) |
| `--presence` / `--air` | `4.0` / `3.5` | dB at 3.3 kHz / shelf at 9 kHz |
| `--deess` | `0.12` | 0..1; **0.35+ eats ~5 dB of presence - keep it low** |
| `--exciter` | `0.8` | ffmpeg `aexciter` amount for "air" harmonics (0 disables) |
| `--no-comp` | off | skip compressor |
| `--room-tone` | `-72` | pink-noise floor dBFS that hides hard gating; `-99` disables |
| `--isolate gpu\|cpu\|off` | `auto` | force isolation backend |
| `--restore auto\|always\|never` | `auto` | Resemble Enhance only when audio is dull (presence < -20 dB re 1 kHz) |
| `--stems DIR` | temp | keep intermediate wavs (01_decoded, 02_isolated, 03_restored) |
| `--report PATH` | `<output>.report.json` | full JSON diagnostics before/after |

## Reading the report

- **Goal**: `out_lufs` in -16.0 ± 0.2, `out_tp` <= -1.5, `out_lra` < 6.
- **SNR / noise floor**: after isolation the measured "noise floor" becomes
  meaningless (the model writes digital silence in pauses, -97 dBFS here). That is
  why the master adds a -72 dBFS pink "room tone" - without it pauses sound chopped.
- **DNSMOS** (optional, `speechmos` package): SIG = speech quality, BAK = background
  cleanliness, OVRL = overall. Clean podcast targets: SIG > 3.5, BAK > 4.0, OVRL > 3.2.
  It is insensitive to EQ/loudness; use it to compare *models*, not mastering tweaks.
- `digital_silence_frac` after isolate ~0.08 is expected; after master it drops (room tone).

## Decision rules

- Audio is dull/telephony (presence 3-8 kHz < -20 dB re 1 kHz, or HF dead above 4 kHz):
  `--restore always`. Expect 0.07x realtime on CPU (17 s clip = 4 min). On this
  machine WSL CUDA is available for GPU restore - see `references/setup.md`.
- Recording has music / TV / other voices: Inworld keeps the louder voice and drops
  quieter competing voices; do not promise speaker separation (use a separator model).
- Heavy reverb: neither stage is a dedicated dereverberator. Resemble Enhance's
  enhancer helps a little; set expectations.
- Clipped recording: not repairable here; run a declipper first (see `references/models.md`).
- Hum (50/60 Hz): check `hum_prominence_db` in the report; if > 6 dB add
  `equalizer=f=100:t=q:w=10:g=-12` style notch for 100/120 Hz in `master_graph`, or
  `anlmdn`/`afftdn` before isolation. This recording had no hum.
- Very long files (podcast 1 h): isolation on GPU ~6 min at 10x RT; keep `--restore never`
  unless the source is band-limited, and avoid `--stems` to save disk.

## Pitfalls (learned the hard way)

1. **Windows Smart App Control blocks PyTorch CUDA DLLs** (`WinError 4551 ... shm.dll` /
   `torch.dll`). Do not try to fix torch cu128 on Windows; use inworldvoice (Vulkan) +
   ONNX Runtime. Torch 2.5.1+cpu is trusted by SAC and is enough for the STFT/mel glue
   in the restore stage.
2. `onnxruntime-directml` loads the denoiser but **crashes on the decoder ConvTranspose**
   (`The parameter is incorrect`). DirectML is not a usable backend for Resemble Enhance
   ONNX on this box - use WSL CUDA or CPU.
3. `inworldvoice --gpu` can throw `Validation Error / Parent device is lost` (wgpu Vulkan
   device-lost) right after another GPU process crashed. The pipeline retries the same
   GPU with `WGPU_BACKEND=dx12` (works: 8.4x RT vs 10.2x on Vulkan) and only then falls
   back to CPU. Both GPU backends use the same NVIDIA adapter.
4. ffmpeg `deesser` at `i>=0.3` removes 5 dB of presence from this kind of voice - it
   sounds dull. 0.10-0.15 is the sweet spot.
5. `loudnorm` silently falls back to dynamic mode when the needed gain would exceed the
   TP ceiling (audible pumping). The pipeline avoids it: fixed chain -> measured static
   `volume` -> `alimiter` with inter-sample margin (-0.6 dB below target TP), iterated
   until LUFS and TP both land.
6. Inworld output keeps the input level (often quietly normalised); never measure
   "before vs after" loudness without the master stage.
7. Input is down-mixed to mono (the model is mono). Stereo files with real stereo content
   lose width - acceptable for podcast voice.

## Files

| File | Purpose |
|------|---------|
| `scripts/podcast_enhance.py` | orchestrator: decode -> isolate -> restore -> master -> verify |
| `scripts/resemble_onnx.py` | Resemble Enhance ONNX runner (provider cuda/dml/cpu, lambd/nfe/seed) |
| `scripts/hf_parallel_download.py` | resumable 16-connection HF downloader for the model graphs when single-stream stalls |
| `references/models.md` | research: every candidate model, benchmarks, why these two |
| `references/chain.md` | mastering chain math, filter choices, targets |
| `references/setup.md` | venv, models, WSL CUDA, env vars, re-install |
| `references/troubleshooting.md` | error -> fix table |
