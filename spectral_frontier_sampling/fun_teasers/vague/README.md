# Spectral Tracing vague teasers

Read [BRIEF.md](BRIEF.md) for the look and sound. Each clip has a `storyboard.md`, a `timeline.py`, and a Blender `scene.py`. The animation has no on-screen text.

| Clip | Storyboard | Run |
|---|---|---|
| Darkroom | [Prints develop and dry](darkroom/storyboard.md) | Kyoto torii, 12 |
| Doorframe | [Pencil marks and drawings climb the frame](doorframe/storyboard.md) | Climber, 14 |
| Glassblowing | [A hot gather becomes a vase](glassblowing/storyboard.md) | Astronaut, 35 |
| Goldfish | [A fish outgrows its bowls](goldfish/storyboard.md) | Koi pond, 58 |
| Hermit crab | [A crab changes shells](hermit_crab/storyboard.md) | Beach umbrella, 99 |
| Nautilus | [A shell adds chambers](nautilus/storyboard.md) | Jellyfish, 54 |
| Pearl | [An oyster opens on a pearl cutaway](pearl/storyboard.md) | Koi pond, 58 |
| Planet | [Dust grows into a planet](planet/storyboard.md) | Astronaut, 35 |
| Snowflake | [A crystal grows branches and frost](snowflake/storyboard.md) | Mountain lake, 50 |
| Sunflower | [Seed rings fill a flower head](sunflower/storyboard.md) | Climber, 14 |

## Render and encode on Rhoda

If the clip needs textures, run the command in its `CLAUDE.md`. From this folder, set `clip` to the folder name. Preview four frames on CPU.

```bash
clip=snowflake
BTHREADS=12 LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib \
  /home/bchao/bulk/envs/bpy45/bin/python "$clip/scene.py" \
  --mode preview --device CPU --times 0,8,15.5,18.25 \
  --out "$clip/scratch/continuation_preview" --res 640x360 --samples 12
```

Check available GPUs as described in `BRIEF.md`. Submit the final render from this folder. If dedicated GPUs are in use, set `PREEMPT=1` on the submit command.

```bash
bash /home/bchao/wavelet-diffusion/configs/rhoda/submit.sh \
  "vq-${clip//_/-}" 2 bash "$PWD/render_job.sh" "$clip"
```

The render job saves complete frames in `media/frames_v1/` and skips them on a retry. After it finishes, run `bash encode.sh "$clip"`. The master is `<clip>/media/final/ST_<clip>_v1_1080p60.mp4`. Review `<clip>/scratch/final_sheet.jpg` and the end of the clip before posting.

## December 7 render jobs

Each clip now has its own two-GPU job. Snowflake and Pearl use the four dedicated GPUs. The other jobs use preemptible capacity. Snowflake, Planet, and Hermit Crab resume from the frames their earlier batches wrote.

| Clip | Job |
|---|---|
| Darkroom | `vq-darkroom` |
| Doorframe | `vq-doorframe` |
| Glassblowing | `vq-glassblowing` |
| Goldfish | `vq-goldfish` |
| Hermit crab | `vq-hermit-crab-resume` |
| Nautilus | `vq-nautilus` |
| Pearl | `vq-pearl-ded` |
| Planet | `vq-planet-resume` |
| Snowflake | `vq-snowflake-ded` |
| Sunflower | `vq-sunflower-ded` (moved to dedicated GPUs, 04:20 UTC) |

The master renders and the motion checks are separate. The CPU motion check for each clip is `<clip>/media/ST_<clip>_motion_check.mp4`. For goldfish and pearl, use the `_motion_review.mp4` files with the revised cameras. The ten-clip reel is `media/vague_teasers_motion_review.mp4`. The overview sheet is `media/vague_teaser_contact.jpg`. The render workers write progress to `<clip>/media/frames_v1/gpu_*.log`.

`finish_batch.py` waits for complete frame sequences, encodes the masters, and checks the video and audio format. Its log for these batches is `media/batch_finish.log`. If a batch stops early, use the same `render_job.sh` with the affected clips under a new job name.
