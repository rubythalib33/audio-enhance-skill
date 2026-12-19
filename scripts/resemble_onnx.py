"""Resemble Enhance (denoise + bandwidth-extending enhancer) via ONNX Runtime.

A provider-agnostic rewrite of the fp16 pipeline shipped with
moonbox-dev/resemble-enhance-ONNX (MIT). Same math, same defaults
(nfe=32, solver=midpoint, lambd=0.5, tau=0.5), but:
  - the execution provider is selectable: cuda | dml | cpu
  - lambd / nfe / tau / seed are exposed (lower lambd = stay closer to the input)
  - no reliance on torch's CUDA build (torch CPU is enough for STFT/mel/resample)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio.functional as AF
from torchaudio.transforms import MelSpectrogram

SR, HOP = 44100, 420
_mel = None


def mel_features(x: torch.Tensor) -> torch.Tensor:
    global _mel
    if _mel is None:
        _mel = MelSpectrogram(SR, n_fft=2048, win_length=2048, hop_length=HOP, f_min=0, f_max=SR // 2,
                              n_mels=128, power=1, normalized=False, pad_mode="constant",
                              norm="slaney", mel_scale="slaney")
    x = F.pad(x, [1, 0], value=0)
    x = x[..., 1:] - 0.97 * x[..., :-1]
    m = _mel(x).clamp_min(1e-4).log10() * 20
    min_db = 20 * np.log10(1e-4)
    return ((m - min_db) / (-min_db + 15))[..., :-1]


def _time_grid(n_steps: int, divisor: int = 4) -> np.ndarray:
    import scipy.optimize
    h = lambda t, a: (a ** t - 1) / (a - 1)
    a = float(np.asarray(scipy.optimize.fsolve(lambda a: h(1 / divisor, a) - 0.5, x0=0)).ravel()[0])
    return h(np.linspace(0, 1, n_steps + 1), a)


PROVIDERS = {
    "cpu": ["CPUExecutionProvider"],
    "dml": ["DmlExecutionProvider", "CPUExecutionProvider"],
    "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
}


class OrtParts:
    def __init__(self, folder, provider="cpu", threads=4, verbose=False):
        import onnxruntime as ort
        folder = Path(folder)
        self.cfg = json.loads((folder / "config.json").read_text())
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.log_severity_level = 3 if not verbose else 1
        prov = PROVIDERS[provider]
        if provider == "cuda" and hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass
        self.s = {}
        for p in sorted(folder.glob("*.onnx")):
            self.s[p.stem] = ort.InferenceSession(str(p), so, providers=prov)
        active = self.s["denoiser"].get_providers()
        if prov[0] not in active:
            print(f"warning: asked for {prov[0]}, got {active}", flush=True)
        self.provider = active[0]

    def __call__(self, part, **xs):
        return self.s[part].run(None, {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in xs.items()})


def _norm(x):
    return x / (x.abs().max(dim=-1, keepdim=True).values + 1e-7)


def denoise_wave(parts, x, lam=1.0):
    x = _norm(x)
    cfg = dict(n_fft=4 * HOP, hop_length=HOP, win_length=4 * HOP)
    win = torch.hann_window(4 * HOP)
    s = torch.stft(x.float(), **cfg, window=win, return_complex=True)[..., :-1]
    mag, phi = s.abs(), s.angle()
    T = mag.shape[-1]
    pad = (16 - T % 16) % 16
    ins = [F.pad(v, (0, pad)).numpy() for v in (mag, phi.cos(), phi.sin())]
    m, c, sn = (torch.from_numpy(o[..., :T]) for o in parts("denoiser", mag=ins[0], cos=ins[1], sin=ins[2]))
    spec = F.pad(torch.complex(m * c, m * sn), (0, 1), "replicate")
    o = torch.istft(spec, **cfg, window=win, return_complex=False)
    o = torch.where(o.isnan(), torch.zeros_like(o), o)
    return F.pad(o, (0, x.shape[-1] - o.shape[-1]))


def enhance_wave(parts, cfg, x, rng, lambd=0.5, tau=0.5, nfe=32):
    norm = lambda m: (m - cfg["normalizer_mean"]) / cfg["normalizer_std"]
    x = _norm(x)
    mel_orig = norm(mel_features(x))
    mel_den = norm(mel_features(denoise_wave(parts, x)))
    cond = (lambd * mel_den + (1 - lambd) * mel_orig).numpy()
    psi = cfg["z_scale"] * parts("encoder", mel=mel_orig.numpy())[0]
    psi = tau * rng.standard_normal(psi.shape, dtype=np.float32) + (1 - tau) * psi
    ts = _time_grid(nfe // 2)
    for i in range(len(ts) - 1):
        t, dt = ts[i], ts[i + 1] - ts[i]
        v = parts("cfm", psi=psi, cond=cond, t=np.array([t], np.float32))[0]
        psi_mid = (psi + dt * v / 2).astype(np.float32)
        psi = (psi + dt * parts("cfm", psi=psi_mid, cond=cond, t=np.array([t + dt / 2], np.float32))[0]).astype(np.float32)
    z = psi / cfg["z_scale"]
    noise = rng.standard_normal((1, 128, z.shape[-1] + 10), dtype=np.float32)
    return torch.from_numpy(parts("decoder", latent=z, noise=noise)[0])


def run(parts, wav: np.ndarray, sr: int, mode="enhance", seed=0, lambd=0.5, tau=0.5, nfe=32, log=print):
    cfg = parts.cfg
    t0 = time.time()
    x = AF.resample(torch.from_numpy(np.asarray(wav, np.float32)), sr, SR, lowpass_filter_width=64,
                    rolloff=0.9475937167399596, resampling_method="sinc_interp_kaiser",
                    beta=14.769656459379492)
    log(f"  resampled {sr}->{SR} in {time.time()-t0:.1f}s")
    rng = np.random.default_rng(seed)
    chunk, hop = 30 * SR, 29 * SR
    outs = []
    for start in range(0, x.shape[-1], hop):
        c = x[start:start + chunk]
        peak = c.abs().max().clamp(min=1e-7)
        ci = F.pad(c / peak, (0, 441))[None]
        ts = time.time()
        with torch.no_grad():
            y = denoise_wave(parts, ci) if mode == "denoise" else enhance_wave(parts, cfg, ci, rng, lambd, tau, nfe)
        outs.append(y[0, : c.shape[-1]] * peak)
        log(f"  chunk {len(outs)} ({c.shape[-1]/SR:.1f}s) in {time.time()-ts:.1f}s")
        if start + chunk >= x.shape[-1]:
            break
    if len(outs) == 1:
        return outs[0].numpy(), SR
    out = torch.zeros(x.shape[-1])
    ov = chunk - hop
    for i, y in enumerate(outs):
        w = torch.ones(len(y))
        if i > 0:
            w[:ov] = torch.linspace(0, 1, ov)
        if i < len(outs) - 1 and len(y) > hop:
            w[hop:] = torch.linspace(1, 0, len(y) - hop)
        out[i * hop: i * hop + len(y)] += y * w
    return out.numpy(), SR


if __name__ == "__main__":
    import argparse
    import soundfile as sf
    ap = argparse.ArgumentParser()
    ap.add_argument("input"); ap.add_argument("output")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--provider", default="cpu", choices=list(PROVIDERS))
    ap.add_argument("--mode", default="enhance", choices=["enhance", "denoise"])
    ap.add_argument("--lambd", type=float, default=0.5)
    ap.add_argument("--nfe", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    w, sr = sf.read(a.input, dtype="float32", always_2d=True)
    parts = OrtParts(a.dir, a.provider)
    print("provider:", parts.provider)
    y, osr = run(parts, w.mean(1), sr, a.mode, a.seed, a.lambd, 0.5, a.nfe)
    sf.write(a.output, y, osr)
    print("wrote", a.output, osr)
