# Model research (December 2026) - on-prem speech enhancers

Question: which open-weight model turns a noisy laptop-mic recording into a
podcast-grade voice, running entirely on this machine (RTX 5070 Ti Laptop, 12 GB,
Windows + WSL2, no cloud API)?

## Shortlist and verdict

| Model | Params | SR | What it does | License | Runs here? | Verdict |
|---|---|---|---|---|---|---|
| **Inworld Voice Isolator v1** (offline) | 64M | 48 kHz | denoise / isolate foreground voice, keeps breaths & laughter | Apache-2.0 | yes - `inworldvoice` Rust CLI, Vulkan GPU ~10x RT | **chosen, stage 2** |
| Inworld Voice Isolator v1 realtime | 58M | 48 kHz | causal streaming, 20 ms look-ahead | Apache-2.0 | yes | only for live audio, not needed here |
| **Resemble Enhance** (ONNX fp16 by moonbox) | ~100M+ | 44.1 kHz | denoise + generative enhancer (BWE / detail) | MIT | yes - ONNX Runtime (WSL CUDA or CPU) | **chosen, stage 3 (optional)** |
| ClearerVoice **MossFormer2_SE_48K** | ~16M | 48 kHz | denoise + dereverb (PyTorch) | Apache-2.0 | needs torch CUDA - blocked on Win (SAC), works in WSL | strong alternative to stage 2, not needed |
| **DeepFilterNet3** | ~2M | 48 kHz | realtime denoise, partial dereverb | MIT | yes (Rust / ONNX), CPU realtime | fast fallback, noticeably weaker (see VIBE) |
| RNNoise (`ffmpeg arnndn`) | 90k | 48 kHz | zero-install denoise | BSD-3 | ffmpeg built-in + `.rnnn` | too weak for podcast |
| **MossFormer2_SR_48K** | - | 48 kHz | speech super-resolution (BWE) | Apache-2.0 | ONNX 444 MB, fixed 8 s window, 43 s/window on CPU | only for telephony-band audio; Resemble covers it |
| **AP-BWE** (ONNX) | - | 8/12k -> 48k | bandwidth extension | MIT | ONNX 119 MB, fixed 21 s window | fallback for 8k/12k telephone sources |
| **Sidon v0.1** (ONNX) | 246M | 48 kHz | restoration: denoise + dereverb + BWE, voice-clone oriented | MIT | needs w2v-BERT 2.0 front-end | interesting, heavier, identity-focused |
| **LavaSR** (ONNX) | - | 48 kHz | denoise + BWE, Vocos-based | MIT | ONNX + numpy/scipy, PyTorch-free runtime | viable lightweight option |
| NVIDIA Maxine / Broadcast | - | - | denoise, dereverb, BWE | proprietary | needs RTX + SDK | not open, rejected |
| Adobe Podcast Enhance | - | - | cloud | proprietary | cloud only | rejected (on-prem requirement) |
| AudioSR | - | 48 kHz | diffusion super-res, any audio | MIT | needs torch GPU, slow | overkill for speech |

## Benchmark evidence

Inworld's VIBE denoising board (private multilingual benchmark, higher is better,
published in the launch blog - Inworld scored every model itself):

```
Inworld Voice Isolator (offline)   0.768
Inworld Voice Isolator (realtime)  0.718
ClearerVoice MossFormer2_SE_48K    0.695
resemble-enhance (denoise)         0.646
FastEnhancer-L 48k (streaming)     0.589
DeepFilterNet3 (streaming)         0.510
```

Take it as vendor-run, but it matches the qualitative community consensus
(DeepFilterNet is the CPU/realtime king, MossFormer2 and Resemble are the
quality options, Inworld is the new SOTA on isolation and keeps non-speech
vocal events).

## Our measurement on `Recording (6).m4a`

DNSMOS P.835 (SIG = speech quality, BAK = background, OVRL = overall) + P.808,
computed with the `speechmos` ONNX models at 16 kHz:

| Version | SIG | BAK | OVRL | P808 |
|---|---|---|---|---|
| source (`Recording (6).m4a`) | 2.01 | 1.40 | 1.39 | 2.79 |
| + Inworld isolate | 3.60 | 4.08 | 3.34 | 4.00 |
| + Inworld + ffmpeg DSP only | 3.65 | 4.09 | 3.39 | 3.98 |
| + Inworld + Resemble Enhance (lambd 0.5) | 3.55 | 4.08 | 3.30 | 4.12 |
| + Inworld + master (deliverable) | 3.61 | 3.98 | 3.30 | 4.02 |

Reading:
- 90 % of the gain comes from isolation (OVRL 1.39 -> 3.34, BAK 1.40 -> 4.08).
- Resemble Enhance on an *already isolated* voice trades a little SIG for P808
  and lifts 5-8 kHz by 2-3 dB. On this mic (presence 3-8 kHz only -13 dB re 1 kHz,
  full band up to 16 kHz) the trade is not worth 4 min CPU per 18 s, so the
  pipeline runs it only when the audio is dull/band-limited (`--restore always`
  to force, `--restore never` to skip).
- Plain EQ/compression barely moves DNSMOS (it is not a mastering metric) - that
  is expected; use it to compare models, and LUFS/TP/spectral tilt for mastering.
- Restore cost (17.8 s clip, nfe 32): Windows CPU 254 s, WSL CPU 55-85 s, WSL CUDA
  46-53 s. CUDA barely helps this graph set, so WSL is chosen for the faster CPU
  runtime more than for the GPU.

## Why not the others

- **MossFormer2_SE_48K** is a fine denoiser with dereverb, but on Windows its
  PyTorch CUDA wheels are blocked by Smart App Control on this machine (see
  `troubleshooting.md`), and Inworld already scores higher. In WSL it is a drop-in
  alternative (pip `clearvoice`).
- **Resemble Enhance** has a generative enhancer: it can hallucinate breaths or
  over-brighten clean-ish input; keep lambd <= 0.5 and never run it twice.
- **DeepFilterNet3** smears consonants and has no bandwidth extension; great for
  ASR preprocessing or realtime, not for a podcast master.
- **Sidon / LavaSR / AudioSR** are restoration-first and either need extra
  front-ends (w2v-BERT) or GPU diffusion; not worth the dependency weight when
  the input is full-band speech.

## Sources

- Inworld Voice Isolator: blog https://inworld.ai/blog/introducing-voice-isolator ,
  repo https://github.com/inworld-ai/voice-isolator , model card
  https://huggingface.co/inworld/voice-isolator
- `inworldvoice` standalone Rust CLI (Vulkan/CPU, no PyTorch):
  https://pypi.org/project/inworldvoice/ (wraps the offline 64M checkpoint)
- Resemble Enhance ONNX build: https://huggingface.co/moonbox-dev/resemble-enhance-ONNX ,
  original https://github.com/resemble-ai/resemble-enhance
- ClearerVoice-Studio: https://github.com/modelscope/ClearerVoice-Studio
- DeepFilterNet: https://github.com/Rikorose/DeepFilterNet
- Podcast chain reference: https://github.com/Touseef1949/podcast-enhancer
  (FFmpeg -> 48k mono -> DeepFilterNet3 -> gate -> presence EQ -> comp -> -16 LUFS -> -1 dBTP)
- Speechmos DNSMOS (P.835 / P.808): https://pypi.org/project/speechmos/
