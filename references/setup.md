# Setup (what is installed where on this machine)

## Paths

| Thing | Path |
|---|---|
| Skill | `C:/Users/rubya/AppData/Local/JuruOlah/skills/media/audio-enhance/` |
| Windows venv (python + inworldvoice + torch-cpu + onnxruntime) | `C:/Users/rubya/.venvs/audio-enhance/` |
| Venv python | `C:/Users/rubya/.venvs/audio-enhance/Scripts/python.exe` |
| inworldvoice binary | `C:/Users/rubya/.venvs/audio-enhance/Scripts/inworldvoice.exe` |
| Inworld weights (auto-downloaded, 256 MB) | `C:/Users/rubya/AppData/Local/inworldvoice/voice-isolator-v1-denoiser.safetensors` |
| Resemble Enhance ONNX fp16 (693 MB) | `C:/Users/rubya/AppData/Local/JuruOlah/models/audio-enhance/resemble-enhance-onnx/fp16/` |
| ffmpeg / ffprobe | on PATH (winget Gyan.FFmpeg full build 9.1) |
| WSL2 Ubuntu venv (GPU restore, optional) | `~/.venvs/audio-enhance/` inside WSL |
| WSL model mirror (optional) | `~/models/audio-enhance/resemble-enhance-onnx/fp16/` |

Env overrides the script honours: `FFMPEG`, `FFPROBE`, `INWORLDVOICE`,
`RESEMBLE_ONNX_DIR`, `RESEMBLE_ONNX_DIR_WSL`.

## Windows venv - fresh install

Do NOT use `uv venv` on this box: the uv venv launcher `python.exe` is blocked by
Windows Smart App Control (WinError 4551). Use the stdlib `python -m venv` with
Python 3.12 (uv-managed interpreter at
`C:/Users/rubya/AppData/Roaming/uv/python/cpython-3.12.14-windows-x86_64-none/python.exe`).

```bash
PY312="C:/Users/rubya/AppData/Roaming/uv/python/cpython-3.12.14-windows-x86_64-none/python.exe"
"$PY312" -m venv "C:/Users/rubya/.venvs/audio-enhance"
VPY="C:/Users/rubya/.venvs/audio-enhance/Scripts/python.exe"
"$VPY" -m pip install --upgrade pip

# torch CPU 2.5.1 - the newest version SAC still trusts on this machine
uv pip install --python "$VPY" --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 torchaudio==2.5.1

# rest of the stack (plain onnxruntime, NOT onnxruntime-directml)
uv pip install --python "$VPY" onnxruntime soundfile scipy numpy pedalboard librosa speechmos huggingface_hub inworldvoice
```

Verify:

```bash
"$VPY" -c "import torch, onnxruntime, soundfile, scipy, speechmos; print(torch.__version__, onnxruntime.__version__)"
"C:/Users/rubya/.venvs/audio-enhance/Scripts/inworldvoice.exe" --help | head -3
```

## Models

Inworld: downloaded automatically on first `inworldvoice` run (~256 MB, sha-checked
by the tool, from `huggingface.co/inworld/voice-isolator`).

Resemble Enhance ONNX fp16 - four graphs + config + pipeline:

```
fp16/denoiser.onnx   21.5 MB  sha256 a4f497e3b15d...
fp16/encoder.onnx   101.8 MB  sha256 5e425e50c11f...
fp16/cfm.onnx       138.2 MB  sha256 3f6583040d20...
fp16/decoder.onnx   448.9 MB  sha256 ad65ec440d6e...
fp16/config.json
fp16/pipeline.py     (reference; this skill ships its own resemble_onnx.py)
```

Download from `https://huggingface.co/moonbox-dev/resemble-enhance-ONNX/resolve/main/fp16/<file>`.
On this network HF single-stream is slow/flaky (~60 KB/s, stalls); use a parallel
range downloader (`scripts` history: 16 connections -> ~1.5 MB/s, decoder in 5 min).
Verify with `sha256sum` against the prefixes above before use.

## WSL2 GPU restore (optional)

`inworldvoice --gpu` works on Windows via Vulkan (~10x RT). Resemble Enhance on Windows
is CPU-only (~0.07x RT) because torch CUDA is blocked; WSL2 gets the GPU through CUDA.

```bash
wsl -e bash -lc '
uv venv $HOME/.venvs/audio-enhance --python python3.12
uv pip install --python $HOME/.venvs/audio-enhance/bin/python --index-url https://download.pytorch.org/whl/cpu torch torchaudio
uv pip install --python $HOME/.venvs/audio-enhance/bin/python onnxruntime-gpu \
    nvidia-cudnn-cu12 nvidia-cublas-cu12 nvidia-cufft-cu12 nvidia-cuda-runtime-cu12 \
    numpy scipy soundfile
mkdir -p $HOME/models/audio-enhance/resemble-enhance-onnx
cp -r /mnt/c/Users/rubya/AppData/Local/JuruOlah/models/audio-enhance/resemble-enhance-onnx/fp16 \
      $HOME/models/audio-enhance/resemble-enhance-onnx/
$HOME/.venvs/audio-enhance/bin/python -c "import torch, torchaudio, onnxruntime; print(torch.__version__, onnxruntime.get_available_providers())"
'
```

Then `--restore-provider auto` (default) detects the WSL venv via `have_wsl()` and runs
`resemble_onnx.py --provider cuda` inside WSL; any failure falls back to CPU.

Note: WSL2 has no Vulkan GPU for the Rust CLI (`/dev/dxg` works for CUDA only), so keep
isolation on the Windows side.

## Re-running the sample

```bash
VPY="C:/Users/rubya/.venvs/audio-enhance/Scripts/python.exe"
"$VPY" "C:/Users/rubya/AppData/Local/JuruOlah/skills/media/audio-enhance/scripts/podcast_enhance.py" \
  "C:/Users/rubya/Documents/Sound Recordings/Recording (6).m4a" --format all
```

Outputs land next to the input: `Recording (6)_podcast.wav/.m4a/.mp3` + `.report.json`
(9 s wall clock on GPU for 17.8 s of audio).
