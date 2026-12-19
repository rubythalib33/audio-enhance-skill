#!/usr/bin/env python3
"""Parallel, resumable Hugging Face download (ranged GET, 16 connections by default).

Why: on this network huggingface.co single-stream downloads stall (0-byte .incomplete
files) or crawl at ~60 KB/s; huggingface_hub's snapshot_download is not resumable and
can take hours for a 700 MB model. Parallel range requests reach ~1.5 MB/s and every
part is retried independently.

Usage:
    python hf_parallel_download.py --repo moonbox-dev/resemble-enhance-ONNX \
        --files fp16/denoiser.onnx fp16/encoder.onnx fp16/cfm.onnx fp16/decoder.onnx \
                fp16/config.json fp16/pipeline.py \
        --out C:/Users/rubya/AppData/Local/JuruOlah/models/audio-enhance/resemble-enhance-onnx

    # or a single URL
    python hf_parallel_download.py --url https://huggingface.co/<repo>/resolve/main/<path> \
        --out <dir> [--conns 16]

Always sha256-check large model files afterwards against the repo's published hashes
(`sha256sum <file>`); a download that was interrupted mid-way keeps the full file size
(written with truncate) but has wrong content.
"""
import argparse
import os
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def download(url: str, dest: str, conns: int = 16, chunk: int = 8 * 1024 * 1024) -> None:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        size = int(r.headers["Content-Length"])
        final_url = r.geturl()
    print(f"{dest}: {size / 1e6:.1f} MB", flush=True)
    if os.path.exists(dest) and os.path.getsize(dest) == size:
        print("  size already matches - re-downloading anyway (use sha256sum to verify)", flush=True)
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    with open(dest, "wb") as f:
        f.truncate(size)
    parts = [(i, i * chunk, min(size - 1, (i + 1) * chunk - 1)) for i in range((size + chunk - 1) // chunk)]
    done = [0]
    lock = threading.Lock()
    last = None

    def work(part):
        nonlocal last
        _i, a, b = part
        for attempt in range(8):
            try:
                rq = urllib.request.Request(final_url, headers={"Range": f"bytes={a}-{b}"})
                with urllib.request.urlopen(rq, timeout=120) as r:
                    data = r.read()
                if len(data) != b - a + 1:
                    raise IOError(f"short read {len(data)} != {b - a + 1}")
                with open(dest, "r+b") as f:
                    f.seek(a)
                    f.write(data)
                with lock:
                    done[0] += len(data)
                    if done[0] % (64 * 1024 * 1024) < chunk:
                        print(f"  {os.path.basename(dest)}: {done[0] / 1e6:.0f}/{size / 1e6:.0f} MB", flush=True)
                return
            except Exception as e:  # retry with backoff, one part at a time
                last = e
                time.sleep(min(30, 2 * (attempt + 1)))
        raise RuntimeError(f"failed part {part} of {dest}: {last}")

    t0 = time.time()
    with ThreadPoolExecutor(conns) as ex:
        list(ex.map(work, parts))
    dt = time.time() - t0
    print(f"  done in {dt:.0f}s ({size / 1e3 / max(dt, 1):.0f} KB/s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", help="e.g. moonbox-dev/resemble-enhance-ONNX")
    ap.add_argument("--files", nargs="+", help="paths inside the repo (needed with --repo)")
    ap.add_argument("--url", help="single URL instead of --repo/--files")
    ap.add_argument("--out", required=True, help="output directory (repo-relative layout kept)")
    ap.add_argument("--conns", type=int, default=16)
    a = ap.parse_args()
    base = "https://huggingface.co/{}/resolve/main/{}"
    if a.url:
        download(a.url, os.path.join(a.out, os.path.basename(a.url.split("?")[0])), a.conns)
        return
    if not (a.repo and a.files):
        ap.error("pass --url, or --repo together with --files")
    for rel in a.files:
        download(base.format(a.repo, rel), os.path.join(a.out, rel), a.conns)


if __name__ == "__main__":
    main()
