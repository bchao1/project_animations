"""Copy the rendered clips into the talk deck: ~/slides/assets/clips/defense_tokens/ (faststart), and write cues.json.

Run after the renders: python install_clips.py   (needs ffmpeg; env anim)
Section mp4 S01_SpdMotiv_0001_cascaded -> spd_motiv_01_cascaded.mp4. Strip R_MergeToFreq -> roadmap_merge_to_freq.mp4.
"""
import glob
import json
import os
import re
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.environ.get("SLIDES", os.path.expanduser("~/slides")), "assets/clips/defense_tokens")
PREFIX = {"S01_SpdMotiv": "spd_motiv", "S02_SpdWhen": "spd_when", "S03_LotPipe": "lot_pipe", "S04_Cost": "cost",
          "S05_LotBudget": "lot_budget"}
CUES = {
    "spd_motiv_00_full_res": "full-resolution flow matching: 50 steps, all on the full grid",
    "spd_motiv_01_cascaded": "cascaded and pyramid models: small model, then a big one (new models)",
    "spd_motiv_02_progressive": "what we want: 1/4 -> 1/2 -> full grid inside one pretrained model",
    "spd_when_00_step1": "step 1: pure noise, 1/4 grid",
    "spd_when_01_quarter": "steps 1-10 on the 1/4 grid; grow at t = 0.93",
    "spd_when_02_half": "steps 11-18 on the 1/2 grid; grow at t = 0.85",
    "spd_when_03_full": "steps 19-50 at full resolution",
    "lot_pipe_00_xt": "full-res noisy latent x_t (4,096 tokens)",
    "lot_pipe_01_mask": "layout mask appears (from the control signal)",
    "lot_pipe_02_project": "mask projects x_t into 1,546 LoT tokens (merge)",
    "lot_pipe_03_dit": "DiT on the short sequence",
    "lot_pipe_04_heads": "per-size heads give full-resolution flow",
    "lot_pipe_05_loop": "loop: update full-res x_t, next step",
    "cost_00_tokens_256": "16 x 16 grid, 256 tokens, cost bar 25%",
    "cost_01_tokens_1024": "grid splits to 32 x 32, cost bar to 100%",
    "lot_budget_00_car_full": "car at 4,096 tokens (full)",
    "lot_budget_01_car_sweep": "budget 4,096 -> 1,024: tokens merge, image follows",
    "lot_budget_02_building_full": "second scene: domed building at 4,096",
    "lot_budget_03_building_sweep": "budget 4,096 -> 1,024",
    "fov_vision_00_gaze": "acuity curve, then the farmer photo with a red gaze dot",
    "fov_vision_01_blur": "periphery blurs; gaze moves to the hat brim, sharp region follows",
    "spd_noise_01_add_noise": "add noise to t = 0.97: flat noise drowns most frequencies; SNR formula",
    "spd_noise_02_sweep": "sampler sweep t = 1 -> 0: frontier moves out; citation",
}
for m in ("uniform", "steps", "cheap", "merge", "freq", "sfs", "fov", "lot", "all"):
    CUES[f"roadmap_{m}"] = f"roadmap strip: uniform -> {m}"
CUES["roadmap_merge_to_freq"] = "roadmap strip: merge -> freq (SPEED)"
CUES["roadmap_freq_to_fov"] = "roadmap strip: freq -> fov (Foveated)"


def faststart(src, dst):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-map", "0", "-c", "copy", "-movflags", "+faststart", dst], check=True)
    print(os.path.basename(dst))


def main():
    os.makedirs(OUT, exist_ok=True)
    for scene, pre in PREFIX.items():
        for f in sorted(glob.glob(os.path.join(HERE, f"media/{scene}/videos/animation_defense_tokens_v1/1080p60/sections/{scene}_*.mp4"))):
            m = re.match(rf"{scene}_00(\d\d)_(.+)\.mp4", os.path.basename(f))
            faststart(f, os.path.join(OUT, f"{pre}_{m.group(1)}_{m.group(2)}.mp4"))
    for f in sorted(glob.glob(os.path.join(HERE, "media/R_*/videos/roadmap_strip_v1/*/R_*.mp4"))):
        name = os.path.basename(f)[2:-4]
        snake = re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()
        faststart(f, os.path.join(OUT, f"roadmap_{snake}.mp4"))
    present = {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(OUT, "*.mp4"))}
    json.dump({k: v for k, v in CUES.items() if k in present}, open(os.path.join(OUT, "cues.json"), "w"), indent=1, ensure_ascii=False)
    print("cues.json:", len(present), "clips")


if __name__ == "__main__":
    main()
