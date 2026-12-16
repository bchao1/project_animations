# X thread M clips: storyboard

**Current version: v6**, `x_clips_v6.py` (2026-11-19). M2 is unchanged since v3. M7 is unchanged since v4. M5 is unchanged since v5. The finals are in `clips/M*.mp4` (1080p60, faststart).
The post text is in `x_posts.md` (built from `posts.py`). The quote threads A, B and C are on hold.

Render: `./render_clips.sh l x_clips_v6.py [Scene ...]` (480p15 check) or `h` (1080p60, copied to `clips/`).
Contact sheets: `python qa_sheets.py media/videos/x_clips_v6/480p15 qa_v6 1`.
Env: conda env `anim`. The script imports the helpers, data and colors from `../animation_sfs_v15.py`.

## Style

- Black background, CMU Serif, no captions, no headers, no provenance text. Only layout labels, counts and earned numbers.
- Spectrograms use the paper colors: log10 SNR, RdBu_r centered at delta. Blue is noise, red is signal, white is the
  frontier. Wasted compute is black hatching.
- Ours is amber `#FFCA28`. Speedups are purple `#E040FB`. Counts are amber and name the total ("1,024 of 16,384 tokens").
- One running example: the climber (cinematic prompt 14, paper Fig. 1).

## Clips

| Post | Scene | Length | What it shows | Numbers and their source |
|---|---|---|---|---|
| M1 | `M1_Race` | 13 s | Full res (left) and ours (right) from noise to image on one wall clock. It starts from noise (no poster frame of the final images). Ours is drawn to scale, so its latent grows in the space of the full-size image (no dashed frame). Progress bars with steps under each panel. The clock plays at 2.5× real time until ours is done, then at 15×. | 13.2 s vs 70.5 s, 5.3× (`figure_prompts/cinematic/4klsdb/2k/{fullres,cont_mode}/14.json`, total_s). Per-step times are not logged: each step's time follows the paper's FLOP model, scaled to the measured denoising time. |
| M2 | `M2_Spectrogram` | 21 s | A noisy image x_t (step 38) turns into its 2D spectrum (SNR per frequency). A ring sweeps out and fills one column of the spectrogram. Then x_t plays from noise to the clean image while the spectrogram fills column by column. The frontier is drawn. Two more images (smooth astronaut, detailed koi pond) show their own spectrum and frontier. | none |
| M1G | `M1G_Gallery` | 20 s | Second race clip, for another post. Ours only, no full res. Six 2K images (3×2), then six 4K images, each from noise on one wall clock. Each latent is drawn to scale (full grid = cell size) and grows on its own schedule. Under each cell: its latent side and a bar that ends at its own measured time. A large "2K" / "4K" label. The clock plays slowly until every latent is full size (5 s of video), then fast to the last finish (2 s). Dip to black between the sets. | Samples: the cinematic samples of the paper and the supp with per-step x_t previews: 2K = cinematic 14 (paper Fig. 1) + cinematic_v2 8, 22, 31, 37, 52 (supp Fig. S6); 4K = cinematic_v2 1, 6, 8, 48, 52, 43 (supp Fig. S7). Previews from the supp website runs (`~/bulk/wd/supp_website_src/`). Times: total_s of each figure's own timed run (13.0 to 16.7 s at 2K, 85.5 to 122.4 s at 4K), per-step split by the FLOP model fit (as `figure_scripts/supp_website_videos.py`). Cache: `precompute_m1g.py` -> `data/m1g/`. |
| M1GA | `M1G_AdaptiveGrid` | 19 s | Brian's 1/7 (2026-12-06), replaces M1G_Gallery there. Poster: 2×4 mosaic (2K row, 4K row). Then four 2K images in a 1×4 row as token grids on one shared step clock (progress bar + "step N / 50"), each re-tiling evenly at its own growth steps, with "N of 16,384 tokens" and a mini staircase. Finals, per-image speedups, "2K: 4.73× average". Same for four 4K images (65,536 tokens), "4K: 6.75× average". Ends on the mosaic. Order: mean grid size over 50 steps, smallest left. | Script `x_clips_m1g_adaptive_v1.py`, cache `data/m1ga/` (gitignored). Speedups: full-res total_s / ours total_s per prompt (sources in the script docstring). 4.73×: `data/dist_atv2/meta.json` tails.all. 6.75×: `data/res/meta.json` res.4k.mean. |
| M3 | `M3_Waste` | 15 s | A latent of side n holds frequencies up to n/2, so the spectrogram's height is a token count. The rows re-space so that height is compute per step. Then full res only (no baselines, no ours): its latent is 256² at every step, and the compute above the frontier fills in left to right in the paper's style (see-through grey under black hatching), with "wasted compute" written in the area. | Full res: 83% of its compute is spent on noise. Computed on the compute axis from the paper's FLOP model. Grey #8a8a8a at alpha 0.55, as `fig1_teaser_v8.py` and `fig2_pipeline_v12.py`. |
| M4 | `M4_Trace` | 19 s | Every step: the noisy image x_t at its latent size (v6; v5 showed the clean estimate), then "keep or grow?", then the traced latent size on the spectrogram. The middle plot shows the climber's power law (log power against log frequency). A white dot appears when a ring rises above the noise floor and fits in the current latent, so rings come out of the noise one by one from step 5. The line is solid over the shown rings and dashed past them. The floor drops each step. An amber dot marks where it meets the line: this is the spectral frontier, the black line on the right panel. The right panel uses the compute-scaled frequency axis (v6), as M3 and paper Fig. 1. | Same data as the spectrogram (`data/sfs_v3.npz`): Dots: the final latent spectrum P_14. Line: a least-squares fit over all rings. Floor: log10(delta sigma² / (1 - sigma)²), delta = 0.01. Keep or grow = the real schedule (`ours_14`). Known mismatch: the first grow (64² to 74², step 20) happens while the frontier is still far inside the 64² latent. The rule grew early because its early estimate was high. The right panel shows the same gap. |
| M5 | `M5_Results` | 18 s | Paper Fig. 4, all 4 rows as a 3×2 grid each: full res, TeaCache, Bottleneck, RALU, SPEED, ours. First the 2K rows (astronaut, woman with a snow leopard), then the 4K rows (rocket in a cornfield, tin robot). A large label names the resolution. Red notes: RALU "two leopards" (2K). At 4K, red circles: TeaCache "two helmets" and "broken robot", SPEED "stray shadow", Bottleneck "red smear" (each checked on a 4096² crop). | Badges: each cell's speedup over full res for that image (total_s from the json next to each png). The 4K runs are in `~/bulk/wd/klein_4k_cont/cinematic_v2/aesthetic_train_v2/4k/`. Ours: 5.5× and 3.9× at 2K, 7.8× and 6.7× at 4K. |
| M6 | none | - | 4 still images (no clip): text crops #15 and #3, 6-arm grids #26 and #10. | see `x_posts.md` |
| M7 | `M7_Stacks` | 12 s | Paper Fig. 7 methods: 4-step distilled FLUX.2 [klein], TeaCache, SpargeAttn. Each method alone (top) and with ours (bottom), two images each. White corner number: speedup over 50-step full resolution. Purple number by the arrow: speedup over the method alone. The purple numbers then change to the paper means. | Per image from total_s (same runs as `fig_compose_teacache.py`). Picks: distilled #9096 and #74035, TeaCache #86285 and #13582, SpargeAttn #11224 and #46496. All are Brian's picker picks. #74035 and #13582 are "other" picks from the Fig. 7 Combine Picks page. End: 2.5×, 2.8×, 4.0×, the paper means (Sec. 4.6). |
| M8 | `M8_Video` | 18.6 s | Titles name each model and its kind: "Wan2.2-TI2V-5B, bidirectional", then "Self-Forcing, autoregressive, distilled from Wan2.1-T2V-1.3B". Wan2.2: one large pair (full res left, ours right). Self-Forcing: six clips, three pairs at a time, full res on top and ours below, with corner badges. Each "ours" video shows its own speedup (v7); the paper mean is a grey line under the videos. The sets change through a dip to black (v6). Current script: `x_clips_m8_v7.py`. | Per clip (v7): Wan2.2 #64 1.50× (111.4 / 74.2 s, `$WD_BULK/wan22_5b_benchmark/moviegen/720/runs.jsonl`, mean 1.46× over 198 prompts). Self-Forcing #39 1.47×, #3 1.42×, #6 1.48×, #1 1.39×, #58 1.44×, #89 1.42× (`$WD_BULK/sf_chunk_benchmark/speed2_p200/720/s*/results.jsonl`, job pods, mean 1.42× over 200). Do not use the speedups in `fig6_picks_720.csv` (1.21-1.25×): that launcher run shared CPU. Means: paper Table 3. Self-Forcing clips: #39 (paper Fig. 6), then Brian's 720p picks #3, #6, #1, #58, #89 (`experiments/sf_chunk_benchmark/fig6_picks_720.csv`). #43 (cat) was dropped: in ours the cat runs into the camera and ends out of focus. |

## Data

- `data/m4_states.json`: from `precompute_m4.py` (research env, see its docstring).
- `data/video/<arm>/NNN.jpg`: frames of the Fig. 6 mp4s, 960 px wide. `data/video/sf/p<idx>_{full,ours}/`: the 6 Self-Forcing
  clips of M8, 640 px wide. The 22 other 720p pick mp4s were restored from S3 to `~/bulk/wd/sf_chunk_benchmark/fig6_picks_720/`. The mp4s were restored from S3 to
  `~/bulk/wd/sf_chunk_benchmark/fig6_picks_720/` and `~/bulk/wd/wan22_5b_benchmark/moviegen/720/`.
- The prompt-14 x_t frames (both arms) were restored from S3 to `~/bulk/wd/figure_prompts_previews{,_xt}/.../14/`.

## Versions

- v1: M1 and M2 only. M1 played at 7× throughout, so ours grew in under 1 s of video.
- v2: all clips. M1 clock 2.5× then 15×. M2 labels fixed.
- v3: M2 frontier label inside the panel, "final image" label. M4 verdict under the plot, edge label at the bottom.
  M8 spacing.
- v4 (Brian's feedback on v3): M4 fixed power law, dots added, the floor drops. M5 shows the 4K rows with failures
  circled. M7 two images per method and both speedups. M8 model names and six Self-Forcing clips.
- v5 (Brian's feedback on v4): M4 uses the true spectrum and the delta floor, so rings come out one by one (v4: no
  rings until step 17). M5 shows the 2K and the 4K rows. M8 names both models with their kind and centres each section.
- v6 (Brian's feedback on v5, 2026-11-19): M1 starts from noise, no dashed frame. New M1G gallery race (ours only).
  M3 shows only full res, with the paper's grey hatch. M4 shows the noisy x_t and a compute-scaled right panel.
  M8 bug fixed: the Wan2.2 title, labels, speedup and videos stayed behind the Self-Forcing clips from 5 to 6 s on
  (they were added one by one but only their parent group was removed).
- M8 v7 (`x_clips_m8_v7.py`, 2026-12-09, a co-author's editor comment on master-07): the Self-Forcing mp4s were written at about
  1 Mbit/s (torchvision `write_video` defaults) and v6 read JPEG q75 copies, so the clip showed compressed video. v7 reads
  lossless PNG frames: Self-Forcing decoded again from the saved latents (`../scratch/decode_sf_m8.py`, 1-GPU job
  `m8-sfdec`, output `$WD_BULK/sf_chunk_benchmark/fig6_picks_720/png/`), Wan2.2 from its 33 Mbit/s mp4s
  (`$WD_BULK/wan22_5b_benchmark/moviegen/720/png_m8/`). Manim partials use crf 12. Each "ours" label shows its clip's
  speedup. Outputs: `clips/M8_Video_master.mp4` (44 MB, 19 Mbit/s, for X) and `clips/page/M8_Video.mp4` (2-pass
  6.1 Mbit/s, 13.7 MB, the editor page copy).

## Explainer clips (E series, 2026-11-19)

Scripts `x_explainers_v1.py` to `x_explainers_v4.py` (current: v4 for E4, E7, E9, E10 and E2; v2 and v3 changed only E2; both import the helpers of `x_clips_v6.py`). Brian picked ideas 1, 4, 7, 9 and 10 of the 10 ideas.
Render: `./render_clips.sh l|h x_explainers_v1.py E1_Surface ...`. Sheets: `python qa_sheets.py media/videos/x_explainers_v1/480p15 qa_e1 1`.

| Clip | Length | What it shows | Numbers and their source |
|---|---|---|---|
| `E2_Sweep` (v3, `x_explainers_v3.py`) | 21 s | x_t at step 38, then its 2D spectrum. A radius turns once (360°) and takes in the spectrum as it goes: the swept part leaves the disc, so a shrinking fan is left, and the radius line holds the running average of each ring it has swept. After the turn the line is the ring-mean profile; it turns upright and moves into column 38 of the spectrogram. Then (v3) the spectrum and the line leave, the noisy image and the spectrogram grow to fill the frame (each keeps its aspect ratio), and x_t runs from noise to the image in 6 s while the spectrogram fills column by column. Ends on the clean image and the spectral frontier. v2 kept the spectrum and a turn per step in this part (12 s). v1 (an unrolled angle-by-frequency rectangle) was dropped on Brian's feedback. | Climber, same data as M2 (`P2D` 2D power map rescaled per ring to the latent P; the full-turn line uses LS). |
| `E1_Surface` | 17 s | log SNR of the climber as a 3D surface over step and frequency (compute-scaled rows), in the paper colours. The plane SNR = δ fades in; its cut through the surface is the spectral frontier; our latent's staircase walks along the cut. The surface then sinks onto the plane while the camera turns to top-down: the paper's spectrogram. | `data/sfs_v3.npz` (LS, FRONT, `ours_14`). 3D shading is off so the colours stay the paper's. |
| `E4_Power` | 20 s | 1000 thumbnails fly from random places into a histogram of band power (smooth left, detailed right, average dashed). The camera zooms into the smoothest 5% and the most detailed 5% (boxed), then two images come out big: a bee-eater (smooth) and a harbour town (detailed). | 1000 random prompts (seed 0) of the main 2K benchmark (`cont_mode_eval/runs/final/4klsdb/2k`, 20,000 prompts). Band power = the paper's ranking (mean ln P, rings 32..128, from the run's power.npz). Tail notes: ours' mean total_s over the shown tail (10.3 s and 17.9 s). Picks 113710 (first grows at step 35, 8.3 s) and 227303 (step 14, 18.0 s). The paper's 5.45× / 3.94× are not used: they do not follow from this run's times alone. Data: `precompute_dist.py`. |
| `E7_Heuristic` | 15 s | "fixed rules": SPEED, Bottleneck Sampling and RALU in turn on the climber's compute-scaled spectrogram, each with its grid sizes, a badge at each jump (×4 / ÷4 / ×2 tokens), the paper's grey hatch above the frontier and its share of compute spent on noise. Then "traced": ours, 18%. | 61%, 68%, 71%, 18%: compute-axis waste from the paper's FLOP model; schedules as M3 v5 (paper Fig. 2b). |
| `E9_Text4K` | 23 s | 4K text, full res (left) and ours (right), same prompt and seed. Both zoom in sync (same timing, same zoom) onto each image's own sign, then "✗ misspelled" / "✓ correct". Five prompts: Moonlite Diner, FRIDAY NIGHT FIGHTS, BASE CAMP THREE, SPIN CITY RECORDS, ARRIVING TUESDAY. | Images and OCR boxes: `~/bulk/wd/klein_4k_cont/cinematic_text_v2/aesthetic_train_v2/4k` (Cinematic Text 4K Picks page). Times under each panel: total_s (702 to 705 s full res, 94 to 137 s ours). The OCR reads are rough, so they are not shown. Data: `precompute_text4k.py`. |
| `E10_Schedules` | 17 s | Eight images from smooth to detailed, one after another, each with its traced schedule (latent side per step) in amber; each leaves a trail in its power colour. Then the schedules of all 1000 images at once (colour = band power rank), and SPEED's one fixed schedule dashed. | `data/dist/all.npz` (K and sizes of each prompt's json). |

v4 (Brian's feedback, 2026-11-19): no hard-coded counts on screen and no resolutions written out; speedups over full res
instead of seconds or first-grow steps.

- E4 and E10 now use the paper's Table 1 run (Aesthetic-Train-V2, 2K, `s2f2k`, ours = `cont_mode_f6`, full res on the same
  prompts): its random set of 1000 prompts is Table 1's "All prompts" (4.73×). Data: `precompute_dist_atv2.py` (the run's
  PNGs are on S3, `bchao/cont_mode_eval/s2f2k/`). E4 tail notes = the paper's tail sets: smoothest 5% 5.45×, most
  detailed 5% 3.94× (ratio of mean times, reproduces Table 1). E4 picks: hot-air balloon 53626 (5.7×), toy shop 47034
  (3.3×), each its own full res / ours time. No "1,000 random prompts" caption.
- E10: each image shows its own speedup over full res; the end plot fills the frame, centred, with "every image traces
  its own schedule" and the smooth-to-detailed colour bar on top. No counts, no SPEED line.
- E7: no grid sizes or token counts (y axis "compute per step"); jump badges say "2× jump", "2× drop" or "jump"; a
  legend for the grey hatch ("wasted: compute spent on noise"); ours has no noise share, its name on two lines and
  shorter lines with more right margin.
- E9: under ours, its speedup over full res (5.1× to 7.5×) instead of seconds.

v5 (`x_explainers_v5.py`, Brian's feedback, 2026-11-19):

- New `E1_Slices` (replaces the 3D `E1_Surface`, which read less clearly than the 2D spectrogram and looked see-through
  while it faded in). The spectrogram (xy, linear frequency rows) with two linked slices: right (yz) one column = the SNR
  spectrum of the x_t at that step, with the δ line; bottom (xz) one row = one frequency coming out of noise over the
  steps, with the δ line. Both crossings (white dots) sit on the spectral frontier. Left: the real x_t and its 2D
  spectrum at the chosen step. The column sweeps steps 38 → 7 → 46 → 38, then the row sweeps frequencies 40 → 6 → 120 → 40.
- `E9_Text4K`: the zoom ends on the supp figure's crops (fig_supp_4k_extrap.py, Fig. S9): each arm its own square that
  holds its own OCR text box plus 6% per side, at least 512 px, read from the native 4096 px images (`precompute_text4k.py`).
- `E10_Schedules`: the images play one after another in a fixed shuffled order (seed 3), faster and faster (n = N^(t/11 s)),
  each adding its schedule and showing its own speedup over full res; then the plot moves to the centre and fills the
  frame, with its words on top. Data: `precompute_dist_atv2.py` (order and 512 px copies of the first 16 images).

### E12_Test (2026-11-19, `x_explainers_e12.py`): the test at every step, a clearer M4

| Clip | Length | What it shows | Numbers and their source |
|---|---|---|---|
| `E12_Test` | 30 s | Part 1, side by side, the climber at step 39 (left) and step 41 (right), both on the same latent (the two steps of paper Fig. 3). Each panel: x̂0 at its latent size (to scale), and the power plot: the resolved low frequencies (white dots), the estimate through them (solid amber) and extended past them (dashed) to the latent's edge, the noise floor at the next step (blue), and the estimate at the edge. Left: below the floor (hollow dot), "keep". Right: above the floor (amber dot), "grow"; the dashed line runs on to the first ring below the floor (orange dot, "new edge"), an arrow moves the edge out, and x̂0 grows to the new latent. Part 2, after a dip to black: one continuous run of all 50 steps. x̂0 at its latent size, the same test each step (keep: hollow dot; grow: amber dot, orange new edge, arrow), "too noisy to read yet" before the rule can read anything (steps 1 to 16), "full size" for the last steps, and the traced latent size on the compute-scaled spectrogram filling in. | `data/e12_rule.json` from `precompute_e12.py`: the paper's Fig. 3 code (`figure_scripts/fig5_v10.py` make_rule and its state logic, capped at ring 128) on the paper's rule inputs (`figures/fig5_frontier/rule_inputs_14.npz`). Asserts: every estimate equals the release run's trace, every keep / grow equals the shipped decision (decision "mode": ln P̂ − sd² + ln u vs the floor ln P*(σ at the next step; δ)), and every new edge equals the first ring past the edge below the line. The line and the dots include ln u, as the shipped test does. The solid part through the dots is drawing only (a cubic in ln frequency pinned to the estimate at the last resolved ring, as paper Fig. 3). x̂0: `data/capture_v3/14` (same schedule). Known mismatch, as in M4: the first grow (step 20) comes while the true frontier is still well inside the latent; the rule's early estimate is high. The clip shows the rule as it ran. Paper Eqs. 8/9 test P̂ without u; the shipped rule (shown) uses P̂ u (the paper's TODO(u-hat)). |

v6 (2026-11-19), `x_explainers_v6.py` (= v5 + E11):

| Clip | Length | What it shows | Numbers and their source |
|---|---|---|---|
| `E11_Resolution` | 25 s | "More pixels, more gain". The same prompt (cinematic_v2 #8, tomato bassist) at 1K, then 2K, then 4K. Each time ours' x_t grows to scale from noise in the same square, while two bars (full res, ours) race on one wall clock (slow until ours is done, then fast), and the speedup appears in purple; a row under it keeps the speedups so far. At 4K: "past the size the model was trained at". Dip to black between resolutions. Ending: six other prompts, each with its 1K / 2K / 4K speedup bars, under "more pixels, more gain" and the averages. | Timed runs, both arms back to back: 1K new (job `cinev2-1k`, `rhoda_cinev2_1k.sh`), 2K and 4K stored. Walk: 1.4× / 4.7× / 6.5×. Averages over the 58 shared prompts (ratio of mean total_s): 1K 1.65×, 2K 4.77×, 4K 6.75× (findings/2026-11-19_cinev2-speedup-by-resolution.md). Frames from the preview runs (schedule checked against the timed run). Data: `precompute_res.py`. |

v6b (2026-12-05, Brian's review of the v6 finals, `x_explainers_v6.py` edited in place):

- `E7_Heuristic` (14.9 s): no frontier line, because it and ours did not line up closely. Ours (amber) is drawn first and
  stays in every panel, so each fixed rule (white) is compared with ours. Legend: fixed rule, Spectral Tracing (ours),
  wasted compute. The grey hatch and the 61% / 68% / 71% numbers are the same as before (compute above SNR = δ). Our
  caption says "grows a few tokens whenever new detail rises above the noise".
- `E10_Schedules` (16.7 s): at the end the plot moves to the centre at its own size (it no longer stretches to fill the
  frame); the title stays. The lines are saturated blue `#3D8BFF` (smooth) and red `#FF3333` (detailed), with a
  sharpened rank-to-colour map, opacity 0.7.
- `E4_Power` (19.7 s): the two big images are Brian's Fig. S5 picks from this same run: 68631 (mooncakes, smooth, power
  rank 65 of 1000, 5.1×) and 66597 (hill town under mountains, detailed, rank 953, 3.8×). No pick is in the smoothest
  5 %. Files `data/dist_atv2/{68631,66597}_720.jpg` (720 px from ours' 2K PNGs on S3). The "average" label fades out
  with the dim. After the zoom-out the static wall is drawn as one image (1000 ImageMobjects cost 10-30 s per 1080p
  frame). The 1080p final is a splice: frames 0-857 of the v6 final + a new render from animation 13
  (`manim -qh -n 13 -o E4_Power_tail`).

`E1_Views` (`x_explainers_e1.py`, 2026-11-20; supersedes E1_Surface and E1_Slices, which Brian did not want). One object,
seen along each axis: the spectrogram (top-down) rises into the 3D log-SNR surface (step × frequency × SNR), seen from
the high-frequency side so the noise valley is in front of the signal ridge. Then the camera looks along the frequency
axis: the surface becomes one curve per frequency ("one frequency over time"), one frequency picked out in amber with a
dot where it crosses δ. Then along the step axis: one curve per step, early blue to late red ("the spectrum of each x_t"),
one step picked out next to the real x_t and its 2D spectrum and swept (steps 38 → 9 → 48 → 38) with its δ crossing
(the frontier frequency). Last, top-down again: the spectrogram, with the spectral frontier and our latent's staircase.
Frequency axis: linear, so the yz view's frequency matches the radius of the 2D spectrum image (the compute axis
squeezes the low rings). No surface FadeIn (the fade made the surface see-through); 3D shading off; focal distance 80
(near orthographic). Fixed-in-frame mobjects are drawn at (point − frame_center), so the side views keep frame_center
x, y at 0. Data: `data/sfs_v3.npz` (LS, FRONT, `ours_14`), full-res x_t frames, `P2D`.

### E13_ComputeAxis (2026-11-20, `x_explainers_e13.py`, ~27 s)

Why the spectrogram's y axis can be re-spaced so that area = compute. Main idea (Brian): by Nyquist, frequency and
resolution are tied, so height = resolution² = tokens, and area = compute.

1. A latent of side n (amber square, token cells while legible) and the climber's real 2D spectrum, cut to radius n/2,
   grow together: "side n holds frequencies up to n/2".
2. Tokens vs frequency (a parabola) with the chain "frequency w → resolution: side 2w → squared → w² tokens". Header:
   "height = resolution² = tokens".
3. The climber's spectrogram re-spaces from linear frequency rows to y = (w/128)²: frequency ticks left, token ticks right.
   "each extra ring at a high frequency costs many more tokens".
4. Area under full res (grey) and under ours (amber): "full res area ÷ ours = 5.4×" next to "measured: 5.3× faster".
5. Footnote: the rows move a little more to the paper's FLOP-model axis (attention); "compute: 5.8× less". End card:
   "height = resolution² = tokens / so area = compute".

Numbers: token ratio 5.36× (50 × 128² / Σ (side/2)² over `ours_14`, image tokens only); FLOP ratio 5.80× (50 / Σ cost(side),
sfs_v3 axis_y = F(2w)/F(256), F = aT + bT², T = (n/2)² + 512); measured end to end 5.33× (70.5 / 13.2 s; denoise only
5.54×). The token area ratio is closer to the measured speedup than the FLOP ratio; the FLOP model counts transformer FLOPs
only, while the measured time also has text encoding, decode and the rule.

### E1_Views v2 (`x_explainers_e1_v2.py`, 2026-11-20, Brian's choices)

40 s. Supersedes E1_Views v1 (`x_explainers_e1.py`, kept). Climber (cinematic 14), `data/sfs_v3.npz`, linear frequency
axis (it matches the ring radius on the 2D spectrum).

1. **Built from x_t slices** ("each step adds one slice"). Left, fixed in frame: x_t and its 2D spectrum, with the step
   number. For steps 1 to 3 a ring sweeps out over the 2D spectrum while that step's ring-mean curve (log SNR against
   frequency) draws along it, standing up at its step in 3D. Then steps 4 to 50 add their curves faster and faster.
   When all 50 are in, the surface faces fill in under the curves (opaque at once, not faded) and the curves go:
   "the slices make one surface".
2. **"One frequency over time"**: the camera looks along the frequency axis; one curve per frequency (thin, SNR
   coloured). For a low, a middle and a high frequency in turn, its ring is drawn on the real 2D spectrum (ring colour
   = its SNR at that step), and a dot traces its curve as x_t denoises; an amber dot and "out of noise at step k" mark
   its δ crossing (steps 14, 34, 45). "Low frequencies come out of the noise first, high ones last: this spread is the
   spectral frontier."
3. **"The spectrum of each x_t"**: the camera looks along the step axis; one curve per step. The highlighted step's
   curve, x_t and 2D spectrum sweep from step 38 to 9 to 48 and back; an amber dot on δ and an amber ring on the
   spectrum mark the spectral frontier.
4. **"Seen from above: the spectrogram"**, with the spectral frontier and our latent size.

The 3D axes (step, frequency, SNR) stay on in every 3D view, labels facing the camera; a label is hidden only when
its axis points at the camera. Every curve keeps the paper's RdBu SNR colours (white at δ); no plain white curves.
Fix: the step label is rebuilt in place each frame and re-registered as fixed-in-frame (a label that gained a digit
drew one glyph in 3D space, "s ep 15").

### E14_Code (2026-12-05, `x_code_e14_v2.py`, 32 s): the keep-or-grow loop as code

Idea: the thread editor's add-on note "Code tip" (Gemini Neon, 2026-12-05): show the small loop that wraps any DiT
sampler, with no stage settings. Final: `clips/E14_Code.mp4` (1080p60, faststart). v1 (`x_code_e14.py`) is the first draft.

1. A plain flow-matching Euler sampler in a code card. Right: its latent at full size, "16,384 of 16,384 tokens".
2. The diff. The full-size noise line is struck out in red, the other lines move apart, and 7 amber lines are typed in
   ("+7 lines"). When `n = N // 4` appears, the latent on the right shrinks to scale ("1,024 of 16,384 tokens").
3. The `keep_or_grow` call opens into its own card. The card shows the cross-power on the frequency rings and the test
   of paper Eq. (trace): the first side m >= n whose edge ring is still under the noise floor at the next time.
   Under the card: "two FFTs per step · no extra DiT calls · no training" and "no stage sizes and no switch steps to tune".
4. The loop runs on the climber (cinematic 14). Each step shows x_t to scale and "keep" or "grow → n²". On a grow step
   the `if m > n:` block lights up. The clip ends on the final image and "5.3× faster than full resolution".

Code source: `generate_cont` (experiments/fractional_expansion/run_online.py) and `ContRule` (online_cont.py), cont_mode
settings: start side N/4 from the low band of one full-size noise draw; the test at step i uses x_t and x0hat = x_t - t v
of that step and the floor at the next time; the latent grows at the start of the next step by DCT padding with noise
and a time shift; candidate sides step by 2. Three details are left out on purpose: the 2x cap on one expansion (it does
not change this sample's schedule), the forced full-size last step, and the factor u inside `estimate` (the shipped test
is ln P_hat + ln u - sd^2 against the floor). Numbers: tokens (n/2)²; schedule `ours_14`; 5.3× = 70.5 s / 13.2 s total_s.

## E16 video tube (2026-12-07)

Brian asked for a clip of at most 15 s that shows spectral tracing on the autoregressive video results, with a
spectrum for each frame and a 3D video tube.

- Final: `clips/E16_VideoTube.mp4` (1080p60, 15.0 s, faststart).
- Scripts: `e16_tube.py` renders the 3D layer (numpy and OpenCV, true perspective, back to front, 2x supersampling) to
  JPG frames in `../data/generated/e16/<quality>/`. `x_explainers_e16.py` plays those frames in manim and draws the
  text, the plot and the numbers on top. Both use the timeline in `e16_tube.py`.
- Render: `python e16_tube.py l && ./render_clips.sh l x_explainers_e16.py E16_VideoTube` (480p15 check), or `h` for
  1080p60 (copied to `clips/`). Sheets of the checks are in `qa_e16/`.
- Data: `../scratch/capture_sf_video.py` with the job wrapper `../scratch/capture_sf_video.sh` (one B200 job, about
  10 min). It reruns the release Self-Forcing sampler (1080p, arm `chunk:0.01`, MovieGen prompt 164, seed 164) and
  records every denoising call with a forward hook. It changes nothing in `~/wavelet-diffusion`. Output:
  `../data/generated/sf_tube/p0164/` (decoded x_t frames per chunk and step, the 81 final frames, per-frame latent
  spectra, the plan). The plan equals the stored run (`~/bulk/wd/sf_chunk_benchmark/p200/1080/main/results.jsonl`).
  Submit: `MEM=160 PREEMPT=1 ~/info-video/configs/rhoda/submit.sh e16-sftube 1 bash <abs path>/capture_sf_video.sh 164`.
  It needs `~/bulk/models/wan_models/Wan2.1-T2V-1.3B` (restored from S3 on 2026-12-07, now marked `IN_USE.md`).

| Time | What it shows |
|---|---|
| 0 to 1.5 s | Poster: the finished video as a tube of its 21 latent frames along time, each with its spectrum standing above it. Then it fades out. |
| 1.5 to 11.75 s | The 7 chunks (3 latent frames each, 4 steps) are made one after another, slow for chunks 1 and 2, then about 1 s each. Each slice shows its noisy x_t at its grid size (480p, 720p or 1080p, anchored at the bottom-left corner), then the clean frame. Each spectrum is coloured by the SNR of x_t at that step in the paper colours, and it ends at the grid's Nyquist bin, so it grows when the grid grows. The spectra of the chunk before are outlined in amber. Right: "keep or grow?" shows the last chunk's spectrum, its power at the 480p and 720p edges, and the noise floor of each step. An edge above the floor turns amber, and the grid grows. Bottom right: one mini staircase per chunk (grid size per step). |
| 11.75 to 15 s | The finished tube, all 7 staircases, "1.63× faster than full resolution" and "1.82× on average over 200 videos". |

Numbers and their sources:
- Schedule: chunk 1 is fixed (480p for steps 1 and 2, then 1080p). Chunks 2 to 4 stay at 480p until step 4
  (edge power 0.117, 0.180, 0.203, below the 0.209 the rule needs at step 3). Chunks 5 to 7 grow to 720p at step 3
  and to 1080p at step 4 (0.221, 0.265, 0.256). Rule: `~/wavelet-diffusion/experiments/sf_chunk_benchmark/params/chunk_1080.json`.
- Noise floor of step k: the P that solves P(1 + P - δ) = δσ²/(1 - σ)², δ = 0.01, σ = 1, 0.9375, 0.8333, 0.625.
- 1.63×: 41.375 s / 25.356 s, full res vs ours for prompt 164 on a B200 (run p200/1080). 1.82×: the paper
  supplement (`supp/D_video.tex`, 200 MovieGen prompts at 1088 × 1872).
- The schedule is per chunk (3 latent frames, 12 video frames), read from the chunk before. The spectra are drawn
  per frame. Do not say the schedule is per frame.

Open: Brian's review of v1.

## E17 Ideogram 4.6 at 8K (2026-12-09)

`x_explainers_ideo8k_v1.py`, scene `E17_Ideogram8K`, 13.3 s, for post `brian2-07` of the 4K follow-up thread.
It uses E15_Zoom4K's layout, zoom and timing on a second model past its native size: Ideogram 4.6 dev (native up to
4096^2 pixels) at 8192^2. Full res (left) has no scene; Spectral Tracing (right) keeps one.

- Picks: 67006 (full res shows the face three times; the full-res side stays zoomed out so all three faces show),
  99285 (golden Buddha; full res is only stripes), 42984 (teapot; full res has no scene). Each speedup is end to end:
  3.1x, 3.0x and 3.0x.
- Data: the Ideogram ComfyUI bench in wavelet-diffusion `experiments/comfyui_bench` (cell 8k, arms `full` and
  `ours_ext`). The 8K schedule is extrapolated from the model's measured 4K calibration, so it is not the paper rule.
  `prepare()` copies the PNGs to `data/e17/` (git-ignored).
- Render: `./render_clips.sh h x_explainers_ideo8k_v1.py E17_Ideogram8K` writes `clips/E17_Ideogram8K.mp4` (6.5 MB).
  It is published on the editor page as version 33.
- Open: Brian picks where `brian2-07` goes (Hydrogen put it after master-08) and accepts the 1/5 to 1/6 proposal on brian2-01.
