"""Cache for E11_Resolution (2026-11-19): the same cinematic_v2 prompts at 1K, 2K and 4K, full res vs ours
(cont_mode_floor), FLUX.2 [klein] base 9B, release runner.

Timed runs (total_s, warm-up on, no previews):
  1K  ~/bulk/wd/figure_prompts/cinematic_v2/4klsdb/1k/{fullres,cont_mode_floor}/<idx>.json   (job cinev2-1k, 2026-11-19)
  2K  ~/bulk/wd/figure_prompts/cinematic_v2/4klsdb/2k/...                                      (2026-11-10)
  4K  ~/bulk/wd/klein_4k_cont/cinematic_v2/aesthetic_train_v2/4k/...                          (2026-11-11, prior B)
Preview runs (x_t every step, the schedule must match the timed run):
  1K  ~/bulk/wd/figure_prompts_previews/cinematic_v2/4klsdb/1k/previews/cont_mode_floor/<idx>/
  2K  ~/bulk/wd/supp_website_src/s6_cinev2/4klsdb/2k/previews/cont_mode_floor/<idx>/
  4K  ~/bulk/wd/supp_website_src/s7_cinev2/aesthetic_train_v2/4k/previews/cont_mode_floor/<idx>/

    /home/bchao/miniforge3/envs/anim/bin/python precompute_res.py
Writes data/res/<res>_<idx>/xt_NN.jpg + final.jpg (512 px) for the walk prompts, data/res/thumb/<idx>.jpg for the
ending grid, and data/res/meta.json (per res: schedule and times of the walk prompts, every prompt's speedup, and the
ratio of mean times over the prompts all three resolutions share).
"""
import glob
import json
import os
import re

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
WD = "/home/bchao/bulk/wd"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "res")
TIMED = {"1k": f"{WD}/figure_prompts/cinematic_v2/4klsdb/1k", "2k": f"{WD}/figure_prompts/cinematic_v2/4klsdb/2k",
         "4k": f"{WD}/klein_4k_cont/cinematic_v2/aesthetic_train_v2/4k"}
PREV = {"1k": f"{WD}/figure_prompts_previews/cinematic_v2/4klsdb/1k", "2k": f"{WD}/supp_website_src/s6_cinev2/4klsdb/2k",
        "4k": f"{WD}/supp_website_src/s7_cinev2/aesthetic_train_v2/4k"}
FULL = {"1k": 128, "2k": 256, "4k": 512}
WALK = [8, 52]                         # tomato bassist, honey drop: previews at all three resolutions
GRID = [52, 1, 48, 43, 6, 31]          # the ending: each prompt's 1K / 2K / 4K speedup
OURS = "cont_mode_floor"
os.makedirs(f"{OUT}/thumb", exist_ok=True)


def save(src, dst, px=512):
    if not os.path.exists(dst):
        Image.open(src).convert("RGB").resize((px, px), Image.LANCZOS).save(dst, quality=92)


meta = {"res": {}, "walk": WALK, "grid": GRID}
for r, d in TIMED.items():
    if not os.path.isdir(f"{d}/{OURS}"):
        print("missing", r)
        continue
    spd, tf, to = {}, {}, {}
    for f in glob.glob(f"{d}/{OURS}/*.json"):
        i = int(os.path.basename(f)[:-5])
        g = f"{d}/fullres/{i}.json"
        if os.path.exists(g):
            to[i], tf[i] = json.load(open(f))["total_s"], json.load(open(g))["total_s"]
            spd[i] = tf[i] / to[i]
    meta["res"][r] = {"full": FULL[r], "spd": spd, "t_full": tf, "t_ours": to, "walk": {}}
    for i in WALK:
        pd = f"{PREV[r]}/previews/{OURS}/{i}"
        if not os.path.isdir(pd):
            print("no previews", r, i)
            continue
        xt = {int(f[3:5]): f for f in os.listdir(pd) if f.startswith("xt_")}
        sides = [int(re.search(r"_n(\d+)\.png", xt[k]).group(1)) for k in range(50)]
        t = json.load(open(f"{d}/{OURS}/{i}.json"))
        p = json.load(open(f"{PREV[r]}/{OURS}/{i}.json"))
        assert (t["K"], t["sizes"]) == (p["K"], p["sizes"]), f"{r} {i}: the timed run took another schedule"
        od = f"{OUT}/{r}_{i}"
        os.makedirs(od, exist_ok=True)
        for k in range(50):
            save(f"{pd}/{xt[k]}", f"{od}/xt_{k:02d}.jpg")
        save(f"{PREV[r]}/{OURS}/{i}.png", f"{od}/final.jpg")
        meta["res"][r]["walk"][i] = {"sides": sides, "text_s": t["text_s"], "wall_s": t["wall_s"], "total_s": t["total_s"],
                                     "full_s": json.load(open(f"{d}/fullres/{i}.json"))["total_s"]}
    print(r, len(spd), "prompts")
for i in GRID:
    save(f"{TIMED['2k']}/{OURS}/{i}.png", f"{OUT}/thumb/{i}.jpg", 384)
common = sorted(set.intersection(*[set(v["spd"]) for v in meta["res"].values()])) if meta["res"] else []
meta["common"] = len(common)
for r, v in meta["res"].items():
    v["mean"] = float(np.mean([v["t_full"][i] for i in common]) / np.mean([v["t_ours"][i] for i in common])) if common else None
    v["spd"] = {str(k): x for k, x in v["spd"].items()}
    del v["t_full"], v["t_ours"]
    print(r, "ratio of mean times over", len(common), "shared prompts:", round(v["mean"] or 0, 2))
json.dump(meta, open(f"{OUT}/meta.json", "w"), indent=1)
