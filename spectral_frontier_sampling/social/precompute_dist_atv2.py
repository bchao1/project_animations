"""Data for E4_Power and E10_Schedules, v4 (2026-11-19): the paper's Table 1 run (Aesthetic-Train-V2 at 2048², stage 2,
run cont_mode_eval/runs/s2f2k, ours = cont_mode_f6, full res on the same prompts and seeds). The random set (1000
prompts) is Table 1's "All prompts"; its full-res / ours mean time ratio is 4.73x, and the 1000-prompt power tails give
5.45x (bottom 5 %) and 3.94x (top 5 %), as in the paper.

Per prompt of the random set: band power (the paper's ranking: mean ln P over rings 32..128 of our image, from the run's
iqa_chunks power.npz), our schedule (K, sizes), total_s of ours and of full res, and a 192 px thumbnail of ours. Also
the speedups of the two tail sets.

    /home/bchao/miniforge3/envs/imp_tome/bin/python precompute_dist_atv2.py      (needs boto3)
Writes data/dist_atv2/{meta.json, all.npz, thumb/<idx>.jpg}.
"""
import glob
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
RUN = "/home/bchao/bulk/wd/cont_mode_eval/runs/s2f2k"
R2 = f"{RUN}/random/2k"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "dist_atv2")
OURS = "cont_mode_f6"
os.makedirs(f"{OUT}/thumb", exist_ok=True)

band, png = {}, {}
for ch in sorted(glob.glob(f"{R2}/iqa_chunks/rows_*")):
    z = np.load(f"{ch}/power.npz")
    a = list(z["arms"]).index(OURS)
    lnP = np.log(np.maximum(z["P"][a], 1e-30))
    for k, i in enumerate(z["idx"]):
        band[int(i)] = float(lnP[k, 32:129].mean())
        png[int(i)] = f"{ch}/{OURS}/{int(i)}.png"
idx = np.array(sorted(band))
t_o, t_f, sides, first = [], [], [], []
for i in idx:
    d = json.load(open(f"{R2}/{OURS}/{i}.json"))
    s = np.full(50, 64)
    for k, n in zip(d["K"], d["sizes"]):
        s[k:] = n
    t_o.append(d["total_s"]), t_f.append(json.load(open(f"{R2}/fullres/{i}.json"))["total_s"]), sides.append(s)
t_o, t_f = np.array(t_o), np.array(t_f)


def ratio(st):
    o = [json.load(open(f))["total_s"] for f in glob.glob(f"{RUN}/{st}/2k/{OURS}/*.json")]
    f = [json.load(open(f))["total_s"] for f in glob.glob(f"{RUN}/{st}/2k/fullres/*.json")]
    return float(np.mean(f) / np.mean(o))


tails = {"all": float(t_f.mean() / t_o.mean()), "low": ratio("low_power_2k"), "high": ratio("high_power_2k")}
print({k: round(v, 2) for k, v in tails.items()})
np.savez(f"{OUT}/all.npz", idx=idx, band=np.array([band[i] for i in idx]), total_ours=t_o, total_full=t_f, sides=np.stack(sides))


def thumb(i):
    """ours' image: the run's PNGs were offloaded to S3 (the iqa_chunks links point at them), so read them there."""
    import io
    import boto3
    o = f"{OUT}/thumb/{i}.jpg"
    if os.path.exists(o):
        return
    s3 = boto3.client("s3", endpoint_url=os.environ["AWS_ENDPOINT_URL"])
    b = s3.get_object(Bucket="ext-research", Key=f"bchao/cont_mode_eval/s2f2k/random/2k/{OURS}/{int(i)}.png")["Body"].read()
    Image.open(io.BytesIO(b)).convert("RGB").resize((192, 192), Image.LANCZOS).save(o, quality=90)


with ThreadPoolExecutor(16) as ex:
    list(ex.map(thumb, idx))
json.dump({"tails": tails, "n": int(len(idx))}, open(f"{OUT}/meta.json", "w"))
print("done", len(idx))


# E10 v5 (2026-11-19): the images play in a fixed shuffled order (seed 3); the first ones stay on screen longest, so keep
# them at 512 px too (data/dist_atv2/hi/<idx>.jpg).
ORDER_SEED, N_HI = 3, 16


def hi(i):
    import io
    import boto3
    o = f"{OUT}/hi/{i}.jpg"
    if os.path.exists(o):
        return
    s3 = boto3.client("s3", endpoint_url=os.environ["AWS_ENDPOINT_URL"])
    b = s3.get_object(Bucket="ext-research", Key=f"bchao/cont_mode_eval/s2f2k/random/2k/{OURS}/{int(i)}.png")["Body"].read()
    Image.open(io.BytesIO(b)).convert("RGB").resize((512, 512), Image.LANCZOS).save(o, quality=92)


os.makedirs(f"{OUT}/hi", exist_ok=True)
order = np.random.default_rng(ORDER_SEED).permutation(idx)
with ThreadPoolExecutor(8) as ex:
    list(ex.map(hi, order[:N_HI]))
json.dump({"tails": tails, "n": int(len(idx)), "order": [int(i) for i in order]}, open(f"{OUT}/meta.json", "w"))
print("hi done")
