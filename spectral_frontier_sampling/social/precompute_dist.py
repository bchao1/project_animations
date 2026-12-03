"""Data for the power-distribution and schedule clips (2026-11-19): 1000 random prompts of the paper's main 2K benchmark
(4KLSDB, 20,000 prompts, run cont_mode_eval/final, ours = cont_mode release, delta 0.01).

Per prompt: band power (the paper's ranking: mean ln P over rings 32..128 of the VAE-encoded image, from the run's
iqa_chunks power.npz), ours' schedule (K, sizes) and total_s, and a 192 px thumbnail. The images and power.npz are on S3
(s3://ext-research/bchao/cont_mode_eval/final/4klsdb/2k/ and the bulk-offload copy); the full PNGs go to /tmp only.
Band power and schedules are also kept for ALL 20,000 prompts (no images), for the histogram and the schedule cloud.

    /home/bchao/miniforge3/envs/imp_tome/bin/python precompute_dist.py
Writes data/dist/meta.json (1000 shown), data/dist/all.npz (all prompts), data/dist/thumb/<idx>.jpg.
"""
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
import numpy as np
from PIL import Image

RUN = Path("/home/bchao/bulk/wd/cont_mode_eval/runs/final/4klsdb/2k")
OUT = Path(__file__).resolve().parent / "data" / "dist"
TMP = Path("/tmp/sfs_dist")
B = "ext-research"
S3_IMG = "bchao/cont_mode_eval/final/4klsdb/2k/cont_mode/"
S3_POW = "bchao/home/bulk/wd/cont_mode_eval/runs/final/4klsdb/2k/iqa_chunks/"
N_SHOW, PX, SEED = 1000, 192, 0
s3 = boto3.client("s3", endpoint_url=os.environ["AWS_ENDPOINT_URL"])
(OUT / "thumb").mkdir(parents=True, exist_ok=True)
TMP.mkdir(parents=True, exist_ok=True)

# band power of every prompt (arm cont_mode), from the 20 chunk files
P = {}
for ch in sorted(p.name for p in (RUN / "iqa_chunks").iterdir() if p.name.startswith("rows_")):
    f = TMP / f"{ch}_power.npz"
    if not f.exists():
        s3.download_file(B, f"{S3_POW}{ch}/power.npz", str(f))
    z = np.load(f)
    a = list(z["arms"]).index("cont_mode")
    lnP = np.log(np.maximum(z["P"][a], 1e-30))
    for k, i in enumerate(z["idx"]):
        P[int(i)] = float(lnP[k, 32:129].mean())
print("band power for", len(P), "prompts")

idx, band, tot, first, sched = [], [], [], [], []
for i in sorted(P):
    j = RUN / "cont_mode" / f"{i}.json"
    if not j.exists():
        continue
    d = json.loads(j.read_text())
    s = np.full(50, 64)
    for k, n in zip(d["K"], d["sizes"]):
        s[k:] = n
    idx.append(i), band.append(P[i]), tot.append(d["total_s"]), first.append(d["K"][0] if d["K"] else 50), sched.append(s)
idx, band, tot = np.array(idx), np.array(band), np.array(tot)
np.savez(OUT / "all.npz", idx=idx, band=band, total_s=tot, first_grow=np.array(first), sides=np.stack(sched))
print("schedules for", len(idx))

rng = np.random.default_rng(SEED)
show = np.sort(rng.choice(idx, N_SHOW, replace=False))


def thumb(i):
    o = OUT / "thumb" / f"{i}.jpg"
    if o.exists():
        return
    b = s3.get_object(Bucket=B, Key=f"{S3_IMG}{i}.png")["Body"].read()
    Image.open(io.BytesIO(b)).convert("RGB").resize((PX, PX), Image.LANCZOS).save(o, quality=90)


with ThreadPoolExecutor(16) as ex:
    for n, _ in enumerate(ex.map(thumb, show)):
        if n % 100 == 0:
            print("thumbs", n, flush=True)
pos = {int(i): k for k, i in enumerate(idx)}
meta = {int(i): {"band": float(band[pos[int(i)]]), "total_s": float(tot[pos[int(i)]])} for i in show}
json.dump(meta, open(OUT / "meta.json", "w"))
print("done", len(meta))
