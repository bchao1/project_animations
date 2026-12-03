# project_animations

This repository holds the manim scripts for the paper videos of Brian Chao and collaborators. The videos are in the 3Blue1Brown style: teasers, explainer clips, slide clips and X (Twitter) clips. Each top-level folder is one paper.

Rendered videos, images, PDFs and most data files are not in git (see `.gitignore`). You get the code, the storyboards and the small data files. The large inputs come from the research code of each paper.

## What you need

- Linux or macOS, with a conda install (Miniforge, Miniconda or Anaconda).
- About 2 GB of disk for the environment.
- No GPU and no LaTeX. The house style writes all text with Pango (manim `Text` and `MarkupText`), not with LaTeX.

## Set up the environment

1. Clone the repository:

   ```bash
   git clone https://github.com/bchao1/project_animations.git
   cd project_animations
   ```

2. Create the conda environment `anim` from the file in `setup/`:

   ```bash
   conda env create -f setup/environment.yml
   conda activate anim
   ```

   The file pins manim 0.19.1 and Pillow 11.1. Do not upgrade Pillow. Pillow 13 breaks `ImageMobject` in manim 0.19.1 with the error `Invalid mode for data type`.

3. Install the fonts. The scripts use CMU Serif for text, Latin Modern Math for math symbols and DejaVu Sans for arrows.

   ```bash
   bash setup/install_fonts.sh
   ```

   The script downloads the fonts into `~/.local/share/fonts` (Linux) or `~/Library/Fonts` (macOS). If a font is missing, Pango uses a different font and does not show an error. The video then looks wrong.

4. Make sure that the fonts and manim work:

   ```bash
   fc-list | grep -E "CMU Serif|Latin Modern Math"
   python -c "import manim, PIL; print(manim.__version__, PIL.__version__)"   # 0.19.1 11.1.0
   ```

Some scripts need packages that are not in the environment file. If a script imports `torch` or `moderngl`, install that package with `pip install` in the `anim` environment.

## Render a video

Each paper folder contains versioned scripts (`animation_<name>_vN.py`, never overwritten) and a `storyboard.md`. The storyboard names the current version at its top.

To render one scene, run manim from the paper folder:

```bash
conda activate anim
cd spectral_frontier_sampling
manim -ql --media_dir media animation_sfs_v15.py ST01_Frontier   # 480p15 test
manim -qh --media_dir media animation_sfs_v15.py ST01_Frontier   # 1080p60 final
```

The video goes to `media/videos/<script>/<quality>/<Scene>.mp4`.

Most folders also contain a `render.sh` that renders all scenes in parallel and joins them into one video. Usage: `./render.sh [l|h|s] [script] [Scene ...]`, where `l` is 480p15, `h` is 1080p60 and `s` is 1080p60 with one file per section (for slides).

- `spectral_frontier_sampling/render.sh` works anywhere. It uses the active Python, or the conda environment in `MANIM_CONDA_ENV`.
- The other `render.sh` files activate an old environment (`~/miniconda3`, env `imp_tome`, a `libffi` preload). Before you use one, delete those lines and activate `anim` yourself.

## Which videos you can rebuild from this repository

Before a script can run, its input data must be on your disk. Most scripts read a `data/` folder next to them, and some read run outputs at absolute paths of the original machine.

| Folder | Status on a new machine |
|---|---|
| Scripts with no data reads (pure diagrams, text and plots) | Render after the setup above. |
| Scripts that read `data/` | The small JSON files are in git. The images and arrays (`.png`, `.jpg`, `.npz`, `.npy`) are not. The prep scripts in `scratch/` or `social/precompute_*.py` make them from the research code of the paper. |
| `spectral_frontier_sampling` (Spectral Tracing) | Does not render from a clone. See the next section. |

### Spectral Tracing (`spectral_frontier_sampling`)

The code and the environment are portable. The data is not. A clone is missing three groups of inputs:

1. `data/` (about 400 MB). The GPU script `scratch/capture_v3.py` reruns the sampler of the paper, and `scratch/prep_v3.py` writes `data/sfs_v3.npz` and `data/img/`. Both need the private research repository and the model weights.
2. `social/data/` (about 270 MB). The `social/precompute_*.py` scripts make it from the stored benchmark runs.
3. Absolute paths to run outputs on the original machine, in the scripts themselves: `/home/bchao/bulk/wd/...` (final images, noisy frames per step, timing files) and one file in the research repository (`flops_per_step.json`). Search for `/home/` in `animation_sfs_v15.py` and `social/x_clips_v6.py` to find them.

To rebuild these videos elsewhere, you must copy these inputs and change the paths at the top of the two scripts. The finished 1080p60 clips are in `social/clips/` on the original machine. The file `social/clips/README.txt` lists each clip. To get the clips, ask the authors for a download link.

## Folder layout

| Path | Contents |
|---|---|
| `<paper>/animation_*_vN.py` | One script per version. Each class whose name starts with `S` (or `M`, `E` for social clips) is one scene. |
| `<paper>/storyboard.md` | The plan of the video and the source of every number on screen. |
| `<paper>/CLAUDE.md` | Notes for Claude Code: data sources, render steps and style rules for that paper. |
| `<paper>/scratch/` | Prep scripts, tests and old render scripts. |
| `<paper>/social/` | Short clips for X posts. |
| `<paper>/media/` | manim output. Not in git. |
| `setup/` | `environment.yml` and `install_fonts.sh`. |

## Common problems

| Symptom | Cause and fix |
|---|---|
| `Invalid mode for data type` from `ImageMobject` | Pillow is too new. Run `conda install -n anim -c conda-forge pillow=11.1`. |
| The text is in a sans-serif font | CMU Serif is not installed. Run `bash setup/install_fonts.sh`, then `fc-cache -f`. |
| `FileNotFoundError` for a path under `/home/...` or `data/` | The script needs data that is not in git. See the section on which videos you can rebuild. |
| Parallel renders fail on a network disk | The newer scripts set a separate text folder per process. Render the failed scenes again one by one. |
