"""Cache for E11_Resolution v7 (2026-12-06): the per-step x0-hat (clean estimate) of the tomato bassist (cinematic_v2
prompt 8) at 1K, 2K and 4K, for both arms (full res and ours, cont_mode_floor), from the same preview runs that
precompute_res.py reads for the x_t frames:
  1K  <WD>/figure_prompts_previews/cinematic_v2/4klsdb/1k/previews/{fullres,cont_mode_floor}/8/x0_NN_n<side>.png
  2K  <WD>/supp_website_src/s6_cinev2/4klsdb/2k/previews/...
  4K  <WD>/supp_website_src/s7_cinev2/aesthetic_train_v2/4k/previews/...
The latent side in each file name must equal the timed run's schedule in data/res/meta.json (asserted).

    /home/bchao/miniforge3/envs/anim/bin/python precompute_res_x0.py
Writes data/res_x0/<res>_<arm>/x0_NN.jpg and final.jpg (v8: the final image, <prev>/../<arm>/8.png; 1024 px, q92) and data/res_x0/meta_x0.json: the side per step per res and
arm, and the full-res timed run's text_s / wall_s / total_s (same timed runs as precompute_res.py; total_s equals
meta.json's full_s, asserted).
"""
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from sfs_paths import WD   # noqa: E402

Image.MAX_IMAGE_PIXELS = None
OUT = os.path.join(HERE, "data", "res_x0")
PREV = {"1k": f"{WD}/figure_prompts_previews/cinematic_v2/4klsdb/1k/previews",
        "2k": f"{WD}/supp_website_src/s6_cinev2/4klsdb/2k/previews",
        "4k": f"{WD}/supp_website_src/s7_cinev2/aesthetic_train_v2/4k/previews"}
ARMS = {"full": "fullres", "ours": "cont_mode_floor"}
IDX, PX = 8, 1024
TIMED = {"1k": f"{WD}/figure_prompts/cinematic_v2/4klsdb/1k", "2k": f"{WD}/figure_prompts/cinematic_v2/4klsdb/2k",
         "4k": f"{WD}/klein_4k_cont/cinematic_v2/aesthetic_train_v2/4k"}


def one(job):
    src, dst = job
    if not os.path.exists(dst):
        Image.open(src).convert("RGB").resize((PX, PX), Image.LANCZOS).save(dst + ".tmp.jpg", quality=92)
        os.replace(dst + ".tmp.jpg", dst)
    return dst


if __name__ == "__main__":
    meta = json.load(open(os.path.join(HERE, "data", "res", "meta.json")))
    sides, jobs = {}, []
    for r, d in PREV.items():
        for a, sub in ARMS.items():
            src = f"{d}/{sub}/{IDX}"
            fs = {}
            for f in os.listdir(src):
                m = re.match(r"x0_(\d+)_n(\d+)\.png$", f)
                if m:
                    fs[int(m.group(1))] = (f, int(m.group(2)))
            s = [fs[k][1] for k in range(50)]
            if a == "ours":
                assert s == meta["res"][r]["walk"][str(IDX)]["sides"], r
            else:
                assert set(s) == {meta["res"][r]["full"]}, r
            sides[f"{r}_{a}"] = s
            os.makedirs(f"{OUT}/{r}_{a}", exist_ok=True)
            jobs += [(f"{src}/{fs[k][0]}", f"{OUT}/{r}_{a}/x0_{k:02d}.jpg") for k in range(50)]
        for a, sub in ARMS.items():                    # v8: each arm's final image (the preview run's <idx>.png)
            jobs.append((f"{os.path.dirname(d)}/{sub}/{IDX}.png", f"{OUT}/{r}_{a}/final.jpg"))
    with ProcessPoolExecutor(16) as ex:
        list(ex.map(one, jobs))
    full_t = {}
    for r, d in TIMED.items():
        j = json.load(open(f"{d}/fullres/{IDX}.json"))
        assert abs(j["total_s"] - meta["res"][r]["walk"][str(IDX)]["full_s"]) < 1e-6, r
        full_t[r] = {k: j[k] for k in ("text_s", "wall_s", "total_s")}
    json.dump({"sides": sides, "full_t": full_t}, open(f"{OUT}/meta_x0.json", "w"))
    print(len(jobs), "frames")
