"""Cache for M1G_Gallery (2026-11-19): x_t per step and the final image of each gallery sample, at 512 px, plus the
schedule and the measured times. The 4K previews are 4096 px PNGs (about 3 GB for 6 samples), too slow to read from
/home on every render.

Samples: the cinematic samples of the paper and the supp that have per-step x_t previews:
  2K: cinematic 14 (paper Fig. 1, the climber) + cinematic_v2 8, 22, 31, 37, 52 (supp Fig. S6)
  4K: cinematic_v2 1, 6, 8, 48, 52, 43 (supp Fig. S7)
Previews: the supp website runs (wavelet-diffusion experiments/supp_website_src/run_previews.sh) and, for 14, the M1 run.
Times: total_s of the figure's own plain timed runs (as figure_scripts/supp_website_videos.py). The schedule of the timed
run is checked against the preview run.

    /home/bchao/miniforge3/envs/anim/bin/python precompute_m1g.py
Writes data/m1g/<key>/xt_NN.jpg, final.jpg and data/m1g/meta.json.
"""
import json
import os
import re

from PIL import Image

WD = "/home/bchao/bulk/wd"
SRC = f"{WD}/supp_website_src"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "m1g")
# key -> (res, preview dir of ours, final png of the preview run, timed json of ours)
S = {"c14": ("2k", f"{WD}/figure_prompts_previews_xt/cinematic/4klsdb/2k/previews/cont_mode/14",
             f"{WD}/figure_prompts/cinematic/4klsdb/2k/cont_mode/14.png", f"{WD}/figure_prompts/cinematic/4klsdb/2k/cont_mode/14.json")}
for i in (8, 22, 31, 37, 52):
    S[f"s6c-{i}"] = ("2k", f"{SRC}/s6_cinev2/4klsdb/2k/previews/cont_mode_floor/{i}", f"{SRC}/s6_cinev2/4klsdb/2k/cont_mode_floor/{i}.png",
                     f"{WD}/figure_prompts/cinematic_v2/4klsdb/2k/cont_mode_floor/{i}.json")
for i in (1, 6, 8, 48, 52, 43):
    S[f"s7c-{i}"] = ("4k", f"{SRC}/s7_cinev2/aesthetic_train_v2/4k/previews/cont_mode_floor/{i}",
                     f"{SRC}/s7_cinev2/aesthetic_train_v2/4k/cont_mode_floor/{i}.png",
                     f"{WD}/klein_4k_cont/cinematic_v2/aesthetic_train_v2/4k/cont_mode_floor/{i}.json")
PX = 512


def save(src, dst):
    if not os.path.exists(dst):
        Image.open(src).convert("RGB").resize((PX, PX), Image.LANCZOS).save(dst, quality=92)


meta = {}
for key, (res, prev, fin, tj) in S.items():
    d = os.path.join(OUT, key)
    os.makedirs(d, exist_ok=True)
    xt = {int(f[3:5]): f for f in os.listdir(prev) if f.startswith("xt_")}
    sides = [int(re.search(r"_n(\d+)\.png", xt[i]).group(1)) for i in range(50)]
    t = json.load(open(tj))
    pj = os.path.join(os.path.dirname(fin), os.path.basename(fin)[:-4] + ".json")
    if os.path.exists(pj) and "sizes" in t:
        p = json.load(open(pj))
        assert (t["K"], t["sizes"]) == (p["K"], p["sizes"]), f"{key}: timed run took another schedule"
    for i in range(50):
        save(os.path.join(prev, xt[i]), os.path.join(d, f"xt_{i:02d}.jpg"))
    save(fin, os.path.join(d, "final.jpg"))
    meta[key] = {"res": res, "sides": sides, "text_s": t["text_s"], "wall_s": t["wall_s"], "total_s": t["total_s"]}
    print(key, res, sides[0], "->", sides[-1], f"{t['total_s']:.1f} s")
json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), indent=1)
