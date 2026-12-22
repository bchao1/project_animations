"""Copy the inputs of the defense token clips into data/ (images are not in git).

Sources (all already used in the other project clips and the talk deck):
  corgi.png          SPEED running example       ../spectral_progressive_diffusion/data/corgi_clean.png
  girl_corgi.jpg     LoT painted demo result     ~/slides/assets/lot/agent/corgi_result.jpg
  corgi_layout.json  its real 64 x 64 LoT layout (1,546 tokens), from ~/slides/data/corgi.js
  house_{75,150,300}.png  the SPEED motivation house at three sizes, ~/slides/assets/spd/motiv/
  budget/<item>.json + <item>_B<budget>.jpg  two LoT budget-sweep scenes of the deck's budget slider
                     (~/slides/data/budget.js, images ~/slides/assets/lot/budget/): mask layouts, nested across budgets

Run once: python prep_assets.py
"""
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SLIDES = os.environ.get("SLIDES", os.path.expanduser("~/slides"))
D = os.path.join(HERE, "data")
BUDGET_ITEMS = ("13712077_car", "5ipoNYbDnpE_building")


def main():
    os.makedirs(D, exist_ok=True)
    shutil.copy(os.path.join(ROOT, "spectral_progressive_diffusion/data/corgi_clean.png"), os.path.join(D, "corgi.png"))
    shutil.copy(os.path.join(SLIDES, "assets/lot/agent/corgi_result.jpg"), os.path.join(D, "girl_corgi.jpg"))
    for s in (75, 150, 300):
        shutil.copy(os.path.join(SLIDES, f"assets/spd/motiv/house_{s}.png"), os.path.join(D, f"house_{s}.png"))
    s = open(os.path.join(SLIDES, "data/corgi.js")).read()
    d = json.loads(s[s.index("{"):s.rindex("}") + 1])
    json.dump({"n": d["n"], "layout": d["layout"]}, open(os.path.join(D, "corgi_layout.json"), "w"))
    s = open(os.path.join(SLIDES, "data/budget.js")).read()
    items = json.loads(s[s.index("["):s.rindex("]") + 1])
    os.makedirs(os.path.join(D, "budget"), exist_ok=True)
    for it in items:
        if it["source"] == "mask" and it["item"] in BUDGET_ITEMS:
            for b in it["budgets"]:
                shutil.copy(os.path.join(SLIDES, b["image"]), os.path.join(D, "budget", f'{it["item"]}_B{b["B"]}.jpg'))
            json.dump(it, open(os.path.join(D, "budget", f'{it["item"]}.json'), "w"))
    print("wrote", sorted(os.listdir(D)))


if __name__ == "__main__":
    main()
