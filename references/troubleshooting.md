# Troubleshooting - error -> cause -> fix

| Error | Cause | Fix |
|---|---|---|
| `OSError: [WinError 4551] An Application Control policy has blocked this file ... torch\lib\shm.dll` (or `torch.dll`) | Windows Smart App Control blocks unsigned DLLs. torch cu128 (2.7+) and uv-venv launchers trip it on this machine. | Do not use torch cu128 on Windows. Keep `torch==2.5.1+cpu` (trusted) for STFT/mel glue in `resemble_onnx.py`; run the heavy models through ONNX Runtime / the Rust CLI. Never `pip install -r` something that upgrades torch. |
| `Permission denied` running `.../.venvs/audio-enhance/Scripts/python.exe` right after `uv venv` | Same SAC block on the uv venv launcher stub. | Recreate the venv with stdlib `python -m venv` (see `setup.md`). Existing `uv`-created venvs on this machine were replaced. |
| `onnxruntime ... RUNTIME_EXCEPTION ... ConvTranspose ... The parameter is incorrect` | `onnxruntime-directml` cannot run the decoder graph of Resemble Enhance ONNX on this GPU. | Uninstall `onnxruntime-directml`, install plain `onnxruntime` (CPU) or run in WSL with `onnxruntime-gpu` (CUDA). The pipeline never requests DML. |
| `inworldvoice --gpu` panics `Validation Error ... Parent device is lost` | wgpu/Vulkan device lost, typically right after another GPU process crashed (e.g. the DML crash) or a driver reset. It is transient. | `stage_isolate` retries with `WGPU_BACKEND=dx12` (works, ~8.4x RT) and then `--cpu`. If both GPU backends fail: check `nvidia-smi`, close other GPU apps, or reboot. |
| `inworldvoice` exit 101 with a wgpu panic | Same as above; the CLI returns non-zero and writes no output file. | Handled: pipeline logs the failed attempt and moves to `--gpu` with `WGPU_BACKEND=dx12`, then `--cpu` (~0.4x realtime). |
| `inworldvoice` download stalls at 0 bytes | HF single-stream throttling. | The weights are already cached at `C:/Users/rubya/AppData/Local/inworldvoice/voice-isolator-v1-denoiser.safetensors`. Do not delete. For other HF files use `scripts/hf_parallel_download.py` (resumable, 16 range connections) and verify `sha256sum` after. |
| Restore takes ~4 min for 17 s audio | CPU restore is 0.07x realtime (Resemble Enhance fp16 at 32 NFE steps). | Expected. Use `--restore never` when `presence_3_8k_db_re_1k >= -20` (the `auto` default), or WSL CUDA (`--restore-provider wsl`), or lower `--restore-nfe 16`. |
| `restore via WSL/CUDA failed ... No module named onnxruntime` | WSL venv not finished / not installed. | Run the WSL block in `setup.md`; `have_wsl()` only returns true when `import onnxruntime, torch` succeeds. |
| Output sounds dull / muffled | `--deess` too high (0.35 removes ~5 dB of presence), or presence/air too low. | `--deess 0.12`, `--presence 4 --air 3.5`, maybe `--exciter 1.2`. See `chain.md` tuning table. |
| Pauses sound chopped / abrupt | Model gates pauses to digital silence. | Keep `--room-tone -72` (default) or `--room-tone -66`. |
| Pumping / breathing after master | `loudnorm` dynamic mode, or compression on already-flat speech. | Script does not use loudnorm dynamics; if it still pumps use `--no-comp`. |
| True peak above target | A 48 kHz sample limiter overshoots TP by >1.5 dB on HF-rich speech. | Handled: limiter runs at 4x oversampling; `--tp -1.5` is honored (verify in report `out_tp`). |
| LUFS off by 0.1-0.2 | Iteration tolerance. | Fine (±0.2 LU). Check `out_lufs` in report; rerun with `--target-i` adjusted by the error if you need exact. |
| Stereo file comes out mono | Pipeline down-mixes to mono (model input is mono, podcast voice is mono). | Expected. Keep the original file if stereo width matters. |
| `speechmos` DNSMOS missing (`dnsmos` key has `error`) | `speechmos`/`onnxruntime` not installed. | `uv pip install speechmos` into the venv, or pass `--no-dnsmos`. |
| Report shows `noise_floor_dbfs` ~-97 after isolate | Digital silence from the gate, not a measurement of residual noise. | Expected, see `chain.md`. |
| Rebuilding the venv: `mv` of the old venv dir fails `Device or resource busy`, or recursive delete is refused by the agent's terminal guard | The persistent shell session (or a background job) still has its cwd inside that venv; the guard refuses `rm -rf` on virtualenv paths. | `cd` out of the venv first (check `pwd`), then move the old venv aside with `mv <venv> <scratch>/old_venv` instead of deleting; recreate fresh and reinstall `inworldvoice` (`--reinstall --no-deps`) because its launcher embeds the old absolute path. |
| `wsl -l -v` / `wsl --status` output has NUL bytes between characters | WSL prints UTF-16 to non-console pipes. | Prefix the command with `WSL_UTF8=1`. |

## Quick health checks

```bash
VPY="C:/Users/rubya/.venvs/audio-enhance/Scripts/python.exe"
"$VPY" -c "import torch, onnxruntime, soundfile, scipy, speechmos; print('venv ok')"
"C:/Users/rubya/.venvs/audio-enhance/Scripts/inworldvoice.exe" --help | head -2
ls "C:/Users/rubya/AppData/Local/JuruOlah/models/audio-enhance/resemble-enhance-onnx/fp16"
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
```
