"""Cache for E11_Resolution v9 (2026-12-06): the per-step decoded noisy latent x_t (preview frames) of the tomato
bassist (cinematic_v2 prompt 8) at 1K, 2K and 4K for both arms (full res and ours, cont_mode_floor). Same preview runs
as precompute_res.py / precompute_res_x0.py:
  1K  <WD>/figure_prompts_previews/cinematic_v2/4klsdb/1k/previews/{fullres,cont_mode_floor}/8/xt_NN_n<side>.png
  2K  <WD>/supp_website_src/s6_cinev2/4klsdb/2k/previews/...
  4K  <WD>/supp_website_src/s7_cinev2/aesthetic_train_v2/4k/previews/...
The side in each file name must equal the timed run's schedule in data/res/meta.json (asserted; full res = res full).

    /home/bchao/miniforge3/envs/anim/bin/python precompute_res_xt.py
Writes data/res_xt/<res>_<arm>/xt_NN.jpg (1024 px, q92). The final images stay in data/res_x0/<res>_<arm>/final.jpg.
"""
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from precompute_res_x0 import PREV, ARMS, IDX, one   # noqa: E402

OUT = os.path.join(HERE, "data", "res_xt")

if __name__ == "__main__":
    meta = json.load(open(os.path.join(HERE, "data", "res", "meta.json")))
    jobs = []
    for r, d in PREV.items():
        for a, sub in ARMS.items():
            src = f"{d}/{sub}/{IDX}"
            fs = {}
            for f in os.listdir(src):
                m = re.match(r"xt_(\d+)_n(\d+)\.png$", f)
                if m:
                    fs[int(m.group(1))] = (f, int(m.group(2)))
            s = [fs[k][1] for k in range(50)]
            want = meta["res"][r]["walk"][str(IDX)]["sides"] if a == "ours" else [meta["res"][r]["full"]] * 50
            assert s == want, (r, a)
            os.makedirs(f"{OUT}/{r}_{a}", exist_ok=True)
            jobs += [(f"{src}/{fs[k][0]}", f"{OUT}/{r}_{a}/xt_{k:02d}.jpg") for k in range(50)]
    with ProcessPoolExecutor(16) as ex:
        list(ex.map(one, jobs))
    print(len(jobs), "frames")
