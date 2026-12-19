#!/usr/bin/env python3
"""podcast_enhance.py - turn a dirty voice recording into podcast-grade audio, fully on-prem.

Pipeline
  1. decode      ffmpeg -> 48 kHz mono float32
  2. isolate     Inworld Voice Isolator v1 (offline, 64M, Apache-2.0) via the
                 standalone `inworldvoice` binary (Vulkan GPU, CPU fallback)
  3. restore     optional: Resemble Enhance (ONNX, MIT) - bandwidth/detail repair,
                 only when the audio is dull/band-limited (or --restore always)
  4. master      HPF -> low-mid cut -> presence/air EQ -> de-esser -> compressor
                 -> static loudness gain -> -1.5 dBTP limiter (two-pass EBU R128)
  5. verify      LUFS/true-peak/SNR/DNSMOS before vs after, written as JSON report

Run with the audio-enhance venv python (see references/setup.md).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SR = 48000
HERE = Path(__file__).resolve().parent

# ----------------------------------------------------------------------------- tools


def which(name: str, env: str | None = None) -> str | None:
    if env and os.environ.get(env):
        p = Path(os.environ[env])
        if p.exists():
            return str(p)
    sp = shutil.which(name)
    if sp:
        return sp
    cands = [
        Path(sys.executable).parent / f"{name}.exe",
        Path(sys.executable).parent / name,
        Path.home() / ".venvs" / "audio-enhance" / "Scripts" / f"{name}.exe",
        Path.home() / ".venvs" / "audio-enhance" / "bin" / name,
        Path.home() / ".local" / "bin" / name,
    ]
    for c in cands:
        if c.exists():
            return str(c)
    return None


def model_dirs() -> list[Path]:
    cands = []
    if os.environ.get("RESEMBLE_ONNX_DIR"):
        cands.append(Path(os.environ["RESEMBLE_ONNX_DIR"]))
    local = os.environ.get("LOCALAPPDATA")
    if local:
        cands.append(Path(local) / "JuruOlah" / "models" / "audio-enhance" / "resemble-enhance-onnx" / "fp16")
    cands += [
        Path.home() / "models" / "audio-enhance" / "resemble-enhance-onnx" / "fp16",
        Path.home() / ".cache" / "audio-enhance" / "resemble-enhance-onnx" / "fp16",
    ]
    return [c for c in cands if (c / "decoder.onnx").exists()]


def run(cmd, **kw):
    p = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {' '.join(map(str, cmd))}\n{p.stderr[-3000:]}")
    return p


def win_to_wsl(path: str) -> str:
    s = str(Path(path).resolve()).replace("\\", "/")
    m = re.match(r"^([A-Za-z]):/(.*)$", s)
    return f"/mnt/{m.group(1).lower()}/{m.group(2)}" if m else s


def have_wsl() -> bool:
    if os.name != "nt" or not shutil.which("wsl"):
        return False
    try:
        p = subprocess.run(["wsl", "-e", "bash", "-lc",
                            "$HOME/.venvs/audio-enhance/bin/python -c 'import onnxruntime,torch'"],
                           capture_output=True, text=True, timeout=120)
        return p.returncode == 0
    except Exception:
        return False


# ----------------------------------------------------------------------------- metrics


def db(v):
    import numpy as np
    return 20 * np.log10(max(float(v), 1e-12))


def load(path, sr=SR):
    import numpy as np
    import soundfile as sf
    from scipy import signal
    x, fs = sf.read(path, always_2d=True, dtype="float32")
    if fs != sr:
        g = np.gcd(int(fs), int(sr))
        x = signal.resample_poly(x, sr // g, fs // g, axis=0).astype(np.float32)
    return x, sr


def frame_energy(mono, sr=SR, win=0.02, hop=0.01):
    import numpy as np
    fl, hp = int(win * sr), int(hop * sr)
    n = 1 + (len(mono) - fl) // hp
    idx = np.arange(fl)[None, :] + hp * np.arange(n)[:, None]
    fr = mono[idx]
    e = 10 * np.log10((fr ** 2).mean(axis=1) + 1e-12)
    return fr, e


def ltass(path):
    """1/3-octave long-term speech spectrum (dB re 1 kHz) over speech frames."""
    import numpy as np
    from scipy import signal
    x, sr = load(path)
    mono = x.mean(1)
    fr, e = frame_energy(mono)
    keep = fr[e >= np.percentile(e, 60)]
    _, P = signal.welch(keep.ravel(), sr, nperseg=8192, noverlap=6144)
    f = np.fft.rfftfreq(8192, 1 / sr)
    centers = [63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600,
               2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000, 20000]
    out = {}
    for c in centers:
        m = (f >= c / 2 ** (1 / 6)) & (f < c * 2 ** (1 / 6))
        if m.any():
            out[str(c)] = round(float(10 * np.log10(P[m].mean() + 1e-20)), 2)
    ref = out["1000"]
    return {k: round(v - ref, 1) for k, v in out.items()}


def diagnose(path):
    """Cheap diagnostics used to pick stages and for the report."""
    import numpy as np
    from scipy import signal
    x, sr = load(path)
    mono = x.mean(1)
    fr, e = frame_energy(mono)
    noise = float(e[e <= np.percentile(e, 10)].mean())
    speech = float(e[e >= np.percentile(e, 70)].mean())
    corr = None
    if x.shape[1] == 2:
        l, r = x[:, 0], x[:, 1]
        corr = round(float((l * r).sum() / (np.sqrt((l ** 2).sum() * (r ** 2).sum()) + 1e-12)), 3)
    f, P = signal.welch(mono, sr, nperseg=1 << 16)
    hum = {}
    for h in (50, 60, 100, 120, 150, 180):
        m = (f > h - 3) & (f < h + 3)
        b = (f > h - 25) & (f < h + 25) & ~((f > h - 4) & (f < h + 4))
        hum[str(h)] = round(float(10 * np.log10(P[m].max() + 1e-20) - 10 * np.log10(P[b].mean() + 1e-20)), 1)
    t = ltass(path)
    presence = round(float(np.mean([t[k] for k in ("3150", "4000", "5000", "6300", "8000")])), 1)
    return {
        "duration_s": round(len(mono) / sr, 2),
        "channels": x.shape[1], "sr": sr, "stereo_corr": corr,
        "peak_dbfs": round(db(np.abs(mono).max()), 2),
        "rms_dbfs": round(db(np.sqrt((mono ** 2).mean())), 2),
        "noise_floor_dbfs": round(noise, 1), "speech_rms_dbfs": round(speech, 1),
        "snr_est_db": round(speech - noise, 1),
        "speech_fraction": round(float((e > np.percentile(e, 10) + 10).mean()), 3),
        "clipped_samples": int((np.abs(x) > 0.999).sum()),
        "digital_silence_frac": round(float((e < -80).mean()), 3),
        "hum_prominence_db": hum,
        "presence_3_8k_db_re_1k": presence,
        "ltass_db_re_1k": t,
    }


def dnsmos_scores(path):
    """Non-intrusive DNSMOS P.835 (SIG/BAK/OVRL) + P.808. Optional dependency."""
    try:
        from speechmos import dnsmos
        r = dnsmos.run(str(path), 16000, model_type="dnsmos_p835", verbose=False)
        return {"sig": round(float(r["sig_mos"]), 2), "bak": round(float(r["bak_mos"]), 2),
                "ovrl": round(float(r["ovrl_mos"]), 2), "p808": round(float(r["p808_mos"]), 2)}
    except Exception as e:  # speechmos / onnxruntime missing
        return {"error": str(e)[:120]}


# ----------------------------------------------------------------------------- stages


def stage_decode(src, dst):
    run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
         "-vn", "-ac", "1", "-ar", str(SR), "-c:a", "pcm_f32le", str(dst)])


def stage_isolate(src_wav, dst_wav, device="auto", log=print):
    exe = which("inworldvoice", "INWORLDVOICE")
    if not exe:
        raise RuntimeError("inworldvoice binary not found - see references/setup.md")
    # GPU order: Vulkan first, then Dx12 (set via WGPU_BACKEND; the wgpu Vulkan
    # backend occasionally reports "Parent device is lost" while Dx12 still works),
    # then CPU. `device` pins one backend explicitly.
    if device == "auto":
        attempts = [(["--gpu"], None), (["--gpu"], "dx12"), (["--cpu"], None)]
    elif device == "gpu":
        attempts = [(["--gpu"], None), (["--gpu"], "dx12")]
    else:
        attempts = [(["--cpu"], None)]
    last = None
    for flags, backend in attempts:
        t0 = time.time()
        env = dict(os.environ)
        if backend:
            env["WGPU_BACKEND"] = backend
        p = subprocess.run([exe, *flags, "-o", str(dst_wav), str(src_wav)],
                           capture_output=True, text=True, env=env)
        if p.returncode == 0 and Path(dst_wav).exists():
            speed = next((l.strip() for l in p.stdout.splitlines() if "real time" in l), "")
            label = flags[0].strip("-") + (f"/{backend}" if backend else "")
            log(f"  isolate [{label}] {time.time() - t0:.1f}s  {speed}")
            return label
        last = p.stderr[-500:] + p.stdout[-500:]
        nxt = attempts[attempts.index((flags, backend)) + 1] if attempts.index((flags, backend)) + 1 < len(attempts) else None
        if nxt:
            log(f"  isolate {flags[0]}{('/' + backend) if backend else ''} failed, retrying with "
                f"{nxt[0][0]}{('/' + nxt[1]) if nxt[1] else ''}")
        else:
            log(f"  isolate failed: {last.strip()[:300]}")
    raise RuntimeError(f"inworldvoice failed: {last}")


def stage_restore(src_wav, dst_wav, provider="auto", lambd=0.5, nfe=32, seed=0, model_dir=None, log=print):
    """Resemble Enhance ONNX. provider: auto (WSL CUDA if available, else CPU), wsl, cpu."""
    mdir = model_dir or (model_dirs()[0] if model_dirs() else None)
    script = HERE / "resemble_onnx.py"
    t0 = time.time()
    if provider == "auto":
        provider = "wsl" if have_wsl() else "cpu"
    if provider == "wsl":
        wdir = os.environ.get("RESEMBLE_ONNX_DIR_WSL", "$HOME/models/audio-enhance/resemble-enhance-onnx/fp16")
        cmd = ["wsl", "-e", "bash", "-lc",
               f'~/.venvs/audio-enhance/bin/python "{win_to_wsl(str(script))}" "{win_to_wsl(str(src_wav))}" '
               f'"{win_to_wsl(str(dst_wav))}" --dir {wdir} --provider cuda --lambd {lambd} --nfe {nfe} --seed {seed}']
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode == 0 and Path(dst_wav).exists():
            log(f"  restore [wsl/cuda] {time.time() - t0:.1f}s")
            return "wsl/cuda"
        log(f"  restore via WSL/CUDA failed ({(p.stderr or p.stdout)[-200:].strip()}), falling back to CPU")
        provider = "cpu"
    if not mdir:
        raise RuntimeError("Resemble Enhance ONNX model folder not found - see references/setup.md")
    cmd = [sys.executable, str(script), str(src_wav), str(dst_wav), "--dir", str(mdir),
           "--provider", "cpu", "--lambd", str(lambd), "--nfe", str(nfe), "--seed", str(seed)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError("resemble restore failed:\n" + p.stderr[-800:])
    log(f"  restore [cpu] {time.time() - t0:.1f}s (CPU restore is slow, ~0.07x realtime)")
    return "cpu"


def measure_loudness(path, af=None):
    ff = which("ffmpeg") or "ffmpeg"
    af_arg = ((af + ",") if af else "") + "ebur128=peak=true:framelog=quiet"
    p = subprocess.run([ff, "-hide_banner", "-nostats", "-i", str(path), "-af", af_arg, "-f", "null", "-"],
                       capture_output=True, text=True)
    s = p.stderr[p.stderr.rfind("Summary:"):]
    g = lambda pat: float(re.search(pat, s).group(1))
    return {"I": g(r"I:\s+(-?[\d.]+) LUFS"), "LRA": g(r"LRA:\s+(-?[\d.]+) LU"),
            "TP": g(r"Peak:\s+(-?[\d.]+) dBFS")}


def master_graph(preset="podcast", hpf=75, lowmid=-1.5, presence=4.0, air=3.5, deess=0.12,
                 comp=True, comp_threshold=-18.0, comp_ratio=2.0, comp_attack=10,
                 comp_release=200, exciter=0.8):
    chain = [f"highpass=f={hpf}"]
    if preset != "flat":
        chain += [
            f"equalizer=f=320:t=q:w=1.1:g={lowmid}",
            "equalizer=f=2500:t=q:w=1.4:g=1.0",
            f"equalizer=f=3300:t=q:w=1.0:g={presence}",
            f"highshelf=f=9000:t=q:w=0.7:g={air}",
        ]
        if exciter > 0:
            chain.append(f"aexciter=amount={exciter}:freq=7500:drive=6:blend=0:ceil=18000")
    chain.append(f"deesser=i={deess}:m=0.5:f=0.5:s=o")
    if comp:
        chain.append(f"acompressor=threshold={comp_threshold}dB:ratio={comp_ratio}:attack={comp_attack}"
                     f":release={comp_release}:knee=4:detection=rms:mix=1")
    return ",".join(chain)


def _encode(src, dst, af=None, codec="pcm_f32le", bitrate=None, sr=None, ch=None):
    ff = which("ffmpeg") or "ffmpeg"
    cmd = [ff, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src)]
    if af:
        cmd += ["-af", af]
    if sr:
        cmd += ["-ar", str(sr)]
    if ch:
        cmd += ["-ac", str(ch)]
    cmd += ["-c:a", codec]
    if bitrate:
        cmd += ["-b:a", bitrate]
    cmd += [str(dst)]
    run(cmd)


def _render_master(src_wav, tmp, chain, gain, limit, tone_on, tone_db, dur, sr):
    """One render of the mastered signal into a float32 wav.

    The limiter runs at 4x oversampling and the signal is brought back to `sr`
    afterwards: a 48 kHz sample-peak limiter overshoots true peak by >1.5 dB on
    HF-rich speech, which would either breach the -1.5 dBTP target or force the
    ceiling (and loudness) down needlessly.
    """
    ff = which("ffmpeg") or "ffmpeg"
    af = f"{chain},volume={gain:.2f}dB"
    if tone_on:
        af += ",amix=inputs=2:duration=first:dropout_transition=0:normalize=0"
    af += (f",aresample={sr * 4},alimiter=limit={limit:.5f}:attack=1:release=50:level=false,"
           f"aresample={sr}")
    if tone_on:
        cmd = [ff, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src_wav),
               "-f", "lavfi", "-t", f"{dur:.3f}", "-i",
               f"anoisesrc=c=pink:r={sr}:a={10 ** (tone_db / 20) * 1.4:.7f}:seed=7",
               "-filter_complex", f"[0:a]{af}[a]", "-map", "[a]",
               "-c:a", "pcm_f32le", str(tmp)]
    else:
        cmd = [ff, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src_wav),
               "-af", af, "-c:a", "pcm_f32le", str(tmp)]
    run(cmd)


def stage_master(src_wav, dst_wav, target_i=-16.0, tp=-1.5, room_tone=-72.0, sr=SR,
                 codec="pcm_s24le", bitrate=None, **fx):
    """Fixed chain -> static gain -> limiter, solved to hit target loudness & TP."""
    chain = master_graph(**fx)
    m1 = measure_loudness(src_wav, chain)
    gain = target_i - m1["I"]
    limit = 10 ** ((tp - 0.05) / 20)         # oversampled limiter ceiling ~= true peak
    tone_on = room_tone is not None and room_tone <= -45
    pr = subprocess.run([which("ffprobe") or "ffprobe", "-v", "error", "-show_entries",
                         "format=duration", "-of", "default=nw=1:nk=1", str(src_wav)],
                        capture_output=True, text=True)
    dur = float(pr.stdout.strip())
    tmp = Path(str(dst_wav) + ".tmp.wav")
    m2 = None
    for _ in range(5):
        _render_master(src_wav, tmp, chain, gain, limit, tone_on, room_tone, dur, sr)
        m2 = measure_loudness(tmp)
        if m2["TP"] > tp:                     # lower the ceiling, then re-solve loudness
            limit *= 10 ** (-(m2["TP"] - tp + 0.03) / 20)
        err = target_i - m2["I"]
        if abs(err) <= 0.1 and m2["TP"] <= tp:
            break
        gain += err * 0.95
    _encode(tmp, dst_wav, None, codec, bitrate, sr, 1)
    try:
        tmp.unlink()
    except OSError:
        pass
    return {"gain_db": round(gain, 2), "limit_dbfs": round(db(limit), 2),
            "room_tone_dbfs": room_tone if tone_on else None,
            "pre_lufs": m1["I"], "pre_lra": m1["LRA"],
            "out_lufs": m2["I"], "out_lra": m2["LRA"], "out_tp": m2["TP"]}


# ----------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("-o", "--output", default=None, help="output base path (default: <input>_podcast)")
    ap.add_argument("--format", default="m4a", choices=["m4a", "wav", "mp3", "all"],
                    help="extra deliverable format(s); a 48k/24-bit wav is always kept")
    ap.add_argument("--preset", default="podcast", choices=["podcast", "flat"])
    ap.add_argument("--target-i", type=float, default=-16.0, help="integrated LUFS target (podcast -16)")
    ap.add_argument("--tp", type=float, default=-1.5, help="true-peak ceiling dBTP")
    ap.add_argument("--presence", type=float, default=4.0, help="dB boost at 3.3 kHz")
    ap.add_argument("--air", type=float, default=3.5, help="dB high shelf at 9 kHz")
    ap.add_argument("--deess", type=float, default=0.12, help="0..1 de-esser intensity (0.35+ eats 5 dB of presence)")
    ap.add_argument("--exciter", type=float, default=0.8, help="0..3 ffmpeg aexciter amount (adds sparkle)")
    ap.add_argument("--no-comp", action="store_true", help="skip the compressor")
    ap.add_argument("--room-tone", type=float, default=-72.0,
                    help="pink-noise floor dBFS that hides hard gating (<= -45 keeps it; -99 disables)")
    ap.add_argument("--isolate", default="auto", choices=["auto", "gpu", "cpu", "off"])
    ap.add_argument("--restore", default="auto", choices=["auto", "always", "never"])
    ap.add_argument("--restore-provider", default="auto", choices=["auto", "wsl", "cpu"])
    ap.add_argument("--restore-lambd", type=float, default=0.5)
    ap.add_argument("--restore-nfe", type=int, default=32)
    ap.add_argument("--stems", default=None, help="directory to keep intermediate wav stems")
    ap.add_argument("--report", default=None, help="JSON report path (default <output>.report.json)")
    ap.add_argument("--no-dnsmos", action="store_true")
    a = ap.parse_args()

    t_start = time.time()
    src = Path(a.input).resolve()
    if not src.exists():
        sys.exit(f"input not found: {src}")
    out_base = Path(a.output).resolve() if a.output else src.with_name(src.stem + "_podcast")
    out_base.parent.mkdir(parents=True, exist_ok=True)
    work = Path(a.stems).resolve() if a.stems else Path(tempfile.mkdtemp(prefix="podcast_enhance_"))
    work.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] decode  {src.name}")
    dec = work / "01_decoded.wav"
    stage_decode(src, dec)
    diag_in = diagnose(dec)

    print("[2/5] isolate (Inworld Voice Isolator v1, on-prem)")
    iso = work / "02_isolated.wav"
    if a.isolate == "off":
        shutil.copyfile(dec, iso)
        iso_mode = "off"
    else:
        iso_mode = stage_isolate(dec, iso, a.isolate)

    print("[3/5] restore (Resemble Enhance ONNX)")
    restored = work / "03_restored.wav"
    diag_iso = diagnose(iso)
    want_restore = a.restore == "always" or (a.restore == "auto" and diag_iso["presence_3_8k_db_re_1k"] < -20.0)
    if want_restore:
        restore_mode = stage_restore(iso, restored, a.restore_provider, a.restore_lambd, a.restore_nfe)
    else:
        restore_mode = "skipped (audio not band-limited)"
        print(f"  {restore_mode}: presence 3-8k = {diag_iso['presence_3_8k_db_re_1k']} dB re 1 kHz")
    master_in = restored if restored.exists() else iso

    print("[4/5] master (EQ -> de-ess -> comp -> loudness -> limiter)")
    wav_out = out_base.with_suffix(".wav")
    m = stage_master(master_in, wav_out, target_i=a.target_i, tp=a.tp, room_tone=a.room_tone,
                     preset=a.preset, presence=a.presence, air=a.air, deess=a.deess,
                     exciter=a.exciter, comp=not a.no_comp)

    finals = [wav_out]
    if a.format in ("m4a", "all"):
        m4a = out_base.with_suffix(".m4a")
        _encode(wav_out, m4a, None, "aac", "256k", SR, 1)
        finals.append(m4a)
    if a.format in ("mp3", "all"):
        mp3 = out_base.with_suffix(".mp3")
        _encode(wav_out, mp3, None, "libmp3lame", "192k", SR, 1)
        finals.append(mp3)

    print("[5/5] verify")
    diag_out = diagnose(wav_out)
    report = {
        "input": str(src), "outputs": [str(p) for p in finals],
        "stages": {"isolate": iso_mode, "restore": restore_mode, "master": m},
        "settings": {"preset": a.preset, "target_i": a.target_i, "tp": a.tp, "presence": a.presence,
                     "air": a.air, "deess": a.deess, "exciter": a.exciter,
                     "room_tone": a.room_tone, "comp": not a.no_comp},
        "before": diag_in, "after_isolate": diag_iso, "after": diag_out,
        "elapsed_s": round(time.time() - t_start, 1),
    }
    if not a.no_dnsmos:
        report["dnsmos"] = {"input": dnsmos_scores(dec), "after_isolate": dnsmos_scores(iso),
                            "after": dnsmos_scores(wav_out)}
    rep = Path(a.report) if a.report else out_base.with_suffix(".report.json")
    rep.write_text(json.dumps(report, indent=1), encoding="utf-8")

    def row(name, d):
        print(f"  {name:<10} peak {d['peak_dbfs']:>6.1f}  rms {d['rms_dbfs']:>6.1f}  "
              f"noise_floor {d['noise_floor_dbfs']:>6.1f}  snr_est {d['snr_est_db']:>5.1f}  "
              f"presence(3-8k) {d['presence_3_8k_db_re_1k']:>5.1f}  digital-silence {d['digital_silence_frac']:.2f}")
    print("\n  audio diagnostics")
    row("input", diag_in)
    row("isolated", diag_iso)
    row("mastered", diag_out)
    if "dnsmos" in report:
        for k, v in report["dnsmos"].items():
            if "error" not in v:
                print(f"  DNSMOS {k:<13} SIG {v['sig']:.2f}  BAK {v['bak']:.2f}  OVRL {v['ovrl']:.2f}  P808 {v['p808']:.2f}")
    print(f"  loudness: {m['out_lufs']} LUFS  TP {m['out_tp']} dBFS  LRA {m['out_lra']} LU  (gain {m['gain_db']} dB)")
    print("\n  outputs:")
    for p in finals:
        print(f"   - {p}  ({p.stat().st_size / 1e6:.2f} MB)")
    print(f"  report: {rep}")
    print(f"  elapsed: {report['elapsed_s']}s")
    if not a.stems:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
