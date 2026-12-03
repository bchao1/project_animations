# Spectral Tracing animations

This folder holds the manim scripts for the videos of the paper Spectral Tracing (CVPR 2027 submission). The folder name and the scene names use the old working name SFS (Spectral Frontier Sampling).

You can rebuild the final videos on any machine. You need the environment from the [top-level README](../README.md). You also need a data bundle of about 1.3 GB. The bundle holds the run outputs that the scripts read, for example images, noisy frames per step and timing files. You do not need a GPU or the research code.

## Rebuild the videos

1. Set up the `anim` environment and the fonts. The steps are in the [top-level README](../README.md).

2. Ask the authors for a download link to `spectral_tracing_render_data.zip`.

3. Go to the root of the repository and unpack the bundle there:

   ```bash
   cd project_animations
   curl -L -o spectral_tracing_render_data.zip "<link>"
   python3 -m zipfile -e spectral_tracing_render_data.zip .
   ```

   The bundle adds three folders to `spectral_frontier_sampling/`: `data/`, `social/data/` and `external/`. Git ignores all three.

4. Render a clip. Run manim from the folder of its script:

   ```bash
   conda activate anim
   cd spectral_frontier_sampling/social
   manim -qh --media_dir media x_clips_v6.py M1_Race
   ```

   The video goes to `social/media/videos/x_clips_v6/1080p60/M1_Race.mp4`. Use `-ql` for a fast 480p15 test.

To render all clips of one script in parallel, use `social/render_clips.sh`. Before you use it, delete its `export PATH=...` line and activate `anim`.

## Which script makes which video

| Video | Script | Scenes |
|---|---|---|
| X thread clips | `social/x_clips_v6.py` | `M1_Race`, `M1G_Gallery`, `M2_Spectrogram`, `M3_Waste`, `M4_Trace`, `M5_Results`, `M7_Stacks`, `M8_Video` |
| Explainer clips | `social/x_explainers_v6.py` | `E1_Surface`, `E1_Slices`, `E2_Sweep`, `E4_Power`, `E7_Heuristic`, `E9_Text4K`, `E10_Schedules`, `E11_Resolution` |
| Explainer clips | `social/x_explainers_e1_v2.py` | `E1_Views` |
| Explainer clips | `social/x_explainers_e12.py` | `E12_Test` |
| Explainer clips | `social/x_explainers_e13.py` | `E13_ComputeAxis` |
| Teaser and slide clips | `animation_sfs_v15.py` | `ST01_Frontier`, `ST02_Waste`, `ST03_PerSample`, `ST04_Tracing`, `ST07_Loop`, `ST08_Results` |

The finished clips are in `social/clips/` on the machine of the authors. `social/clips/README.txt` describes each clip. `social/clips_storyboard.md` and `storyboard.md` give the plan and the source of every number on screen.

## How the scripts find the data

The scripts read `data/` and `social/data/` next to them. They read the other run outputs through `sfs_paths.py`:

- If the environment variable `SFS_EXTERNAL` names a folder, the scripts read from that folder.
- If `SFS_EXTERNAL` is not set and the folder `external/` exists, the scripts read from `external/`.
- If neither exists, the scripts read the original folders on the machine of the authors.

`external/MANIFEST.txt` lists every file in the bundle.

## Limits

- The bundle holds only the files that the scripts in the table open. Older versions (`animation_sfs_v1.py` to `v14`, `x_clips_v1.py` to `v5`, `x_explainers_v1.py` to `v5`, `x_explainers_e1.py`) can need files that are not in the bundle.
- The prep scripts (`scratch/capture_v3.py`, `scratch/prep_v3.py`, `social/precompute_*.py`) make the bundle data from the research code and the benchmark runs. They do not run without that code.
