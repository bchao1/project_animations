"""Decode the M8_Video Self-Forcing latents to lossless PNG frames (2026-12-09, a co-author's editor comment on master-07).

The Self-Forcing 720p mp4s were written by torchvision write_video with default x264 settings (about 1 Mbit/s), so M8
showed compressed video. This script decodes the saved final latents again with the Wan2.1 VAE (bf16, as in
run_sf_speed.write_mp4) and writes every frame as PNG. No sampling is rerun.

Input:  s3://ext-research/bchao/sf_chunk_benchmark/p200_720/<shard>/p<idx>_{full,chunk0.01}.pt (shard from
        wavelet-diffusion experiments/sf_chunk_benchmark/fig6_picks_720.csv)
Output: $WD_BULK/sf_chunk_benchmark/fig6_picks_720/png/p<idx>_{full,chunk0.01}/001.png .. 081.png (1248x720 RGB)
Usage (job, 1 B200):  bash decode_sf_m8.sh
"""
import csv
import os
import sys

import boto3
import numpy as np
import torch
from PIL import Image

PICKS = [39, 3, 6, 1, 58, 89]
ARMS = ["full", "chunk0.01"]
CSV = "/home/bchao/wavelet-diffusion/experiments/sf_chunk_benchmark/fig6_picks_720.csv"
OUT = os.path.join(os.environ.get("WD_BULK", "/home/bchao/bulk/wd"), "sf_chunk_benchmark", "fig6_picks_720", "png")
TMP = "/tmp/decode_sf_m8"
SF_ROOT = os.environ["SF_ROOT"]
sys.path.insert(0, SF_ROOT)
os.chdir(SF_ROOT)                      # the wrapper loads wan_models/... by relative path
from utils.wan_wrapper import WanVAEWrapper  # noqa: E402

shard = {int(r["prompt_idx"]): r["shard"] for r in csv.DictReader(open(CSV))}
s3 = boto3.client("s3", endpoint_url=os.environ["AWS_ENDPOINT_URL"])
os.makedirs(TMP, exist_ok=True)
dev = "cuda"
vae = WanVAEWrapper().to(dev, dtype=torch.bfloat16)

for p in PICKS:
    for arm in ARMS:
        stem = f"p{p:04d}_{arm}"
        od = os.path.join(OUT, stem)
        if os.path.isdir(od) and len(os.listdir(od)) == 81:
            print("skip", stem, flush=True)
            continue
        loc = os.path.join(TMP, stem + ".pt")
        s3.download_file("ext-research", f"bchao/sf_chunk_benchmark/p200_720/{shard[p]}/{stem}.pt", loc)
        lat = torch.load(loc)
        with torch.no_grad():
            v = (vae.decode_to_pixel(lat.to(dev, torch.bfloat16), use_cache=False) * 0.5 + 0.5).clamp(0, 1)
        fr = (v[0].permute(0, 2, 3, 1) * 255).to(torch.uint8).cpu().numpy()     # same rounding as write_mp4
        os.makedirs(od + ".part", exist_ok=True)
        for i, f in enumerate(fr):
            Image.fromarray(np.ascontiguousarray(f)).save(os.path.join(od + ".part", f"{i + 1:03d}.png"), compress_level=1)
        os.replace(od + ".part", od)
        print(stem, tuple(lat.shape), fr.shape, flush=True)
print("DONE", flush=True)
