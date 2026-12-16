# Project Animations

Start with [README.md](README.md) for Manim setup, fonts, and render commands. Find the paper folder and the storyboard for the exact video or clip. Read any nested `CLAUDE.md` along the path to the target folder. If the folder has a `STYLE.md` or README, read it too.

On Rhoda, read `~/.claude/CLAUDE.md` for host rules. For animation changes on this host, open `~/.claude/skills/manim/SKILL.md` and `~/.claude/skills/project-animations/SKILL.md`. The animation skill links to the house style, clip rules, and render helpers. Use existing helpers in the paper folder. For documentation, follow the Simple English skill named in the host rules.

## Find the code

| Task | Start with |
|---|---|
| Main video, short cut, or slide sections | The target `storyboard.md`. It names the script, scenes, and output. Use the local `render.sh` for that cut. |
| New summary teaser (short multi-paper clip, for example `world_models/`) | [Summary teaser master prompt](summary_teasers/MASTER_PROMPT.md). Fill in its brief. It makes a new top-level folder. |
| Assets and source numbers | The paper's `CLAUDE.md` and storyboard. Look for prep scripts in `scratch/` or `social/precompute_*.py`. |
| Spectral Tracing teaser or deck clips | [Spectral Tracing storyboard](spectral_frontier_sampling/storyboard.md) for the script and [render README](spectral_frontier_sampling/README.md) for the data bundle |
| Spectral Tracing render inputs | [sfs_paths.py](spectral_frontier_sampling/sfs_paths.py) resolves the bundled data and original research paths. |
| Spectral Tracing X clips | [Launch clips](spectral_frontier_sampling/social/clips_storyboard.md), [concept clips](spectral_frontier_sampling/social/concepts_storyboard.md), or [packaged clips](spectral_frontier_sampling/social/clips/README.txt), depending on the requested clip |
| Spectral Tracing thread and editor | [Editor README](spectral_frontier_sampling/social/editor/README.md) for model roles, the local workflow, and the hosted editor |

The Spectral Tracing research code and paper live in the sibling `../wavelet-diffusion/` checkout on this workspace. Read its `AGENTS.md` before changing the sampler, experiment outputs, or the paper.

## Edit, render, and hand off

Use the version named for the requested deliverable. A newer script can be for a different cut. For a new revision, keep the prior script and name the new version in the storyboard. When a render is needed, pass the script and scene explicitly. Use the environment for that folder and render a short preview first. Keep render outputs in the folder's `media/` directory.

When you add a paper, clip series, or code index, link it from the closest README or storyboard. Include the source script, data, render command, and output path for each new clip series. Record any open render or review step in the storyboard so the next session can resume.
