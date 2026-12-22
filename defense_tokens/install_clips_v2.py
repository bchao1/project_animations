"""Copy the v2 renders into the talk deck: ~/slides/assets/clips/defense_tokens/ (faststart), and write cues.json.

v2 (2026-12-22): same deck filenames and cues as install_clips.py (v1), but it reads the v2 renders:
  slide clips  media/<Scene>/videos/animation_defense_tokens_v2/1080p60/sections/<Scene>_00NN_<name>.mp4
  strip clips  media/R_<Mode>_v2/videos/roadmap_strip_v2/*/R_<Mode>.mp4
Run after the renders: python install_clips_v2.py   (needs ffmpeg; env anim)
"""
import glob
import json
import os
import re

from install_clips import CUES, OUT, PREFIX, faststart

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    os.makedirs(OUT, exist_ok=True)
    n = 0
    for scene, pre in PREFIX.items():
        for f in sorted(glob.glob(os.path.join(HERE, f"media/{scene}/videos/animation_defense_tokens_v2/1080p60/sections/{scene}_*.mp4"))):
            m = re.match(rf"{scene}_00(\d\d)_(.+)\.mp4", os.path.basename(f))
            faststart(f, os.path.join(OUT, f"{pre}_{m.group(1)}_{m.group(2)}.mp4"))
            n += 1
    for f in sorted(glob.glob(os.path.join(HERE, "media/R_*_v2/videos/roadmap_strip_v2/*/R_*.mp4"))):
        name = os.path.basename(f)[2:-4]
        snake = re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()
        faststart(f, os.path.join(OUT, f"roadmap_{snake}.mp4"))
        n += 1
    present = {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(OUT, "*.mp4"))}
    json.dump({k: v for k, v in CUES.items() if k in present}, open(os.path.join(OUT, "cues.json"), "w"), indent=1, ensure_ascii=False)
    print("installed", n, "v2 clips; cues.json:", len(present), "clips")


if __name__ == "__main__":
    main()
