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
| M3 | `M3_Waste` | 15 s | A latent of side n holds frequencies up to n/2, so the spectrogram's height is a token count. The rows re-space so that height is compute per step. Then full res only (no baselines, no ours): its latent is 256² at every step, and the compute above the frontier fills in left to right in the paper's style (see-through grey under black hatching), with "wasted compute" written in the area. | Full res: 83% of its compute is spent on noise. Computed on the compute axis from the paper's FLOP model. Grey #8a8a8a at alpha 0.55, as `fig1_teaser_v8.py` and `fig2_pipeline_v12.py`. |
| M4 | `M4_Trace` | 19 s | Every step: the noisy image x_t at its latent size (v6; v5 showed the clean estimate), then "keep or grow?", then the traced latent size on the spectrogram. The middle plot shows the climber's power law (log power against log frequency). A white dot appears when a ring rises above the noise floor and fits in the current latent, so rings come out of the noise one by one from step 5. The line is solid over the shown rings and dashed past them. The floor drops each step. An amber dot marks where it meets the line: this is the spectral frontier, the black line on the right panel. The right panel uses the compute-scaled frequency axis (v6), as M3 and paper Fig. 1. | Same data as the spectrogram (`data/sfs_v3.npz`): Dots: the final latent spectrum P_14. Line: a least-squares fit over all rings. Floor: log10(delta sigma² / (1 - sigma)²), delta = 0.01. Keep or grow = the real schedule (`ours_14`). Known mismatch: the first grow (64² to 74², step 20) happens while the frontier is still far inside the 64² latent. The rule grew early because its early estimate was high. The right panel shows the same gap. |
| M5 | `M5_Results` | 18 s | Paper Fig. 4, all 4 rows as a 3×2 grid each: full res, TeaCache, Bottleneck, RALU, SPEED, ours. First the 2K rows (astronaut, woman with a snow leopard), then the 4K rows (rocket in a cornfield, tin robot). A large label names the resolution. Red notes: RALU "two leopards" (2K). At 4K, red circles: TeaCache "two helmets" and "broken robot", SPEED "stray shadow", Bottleneck "red smear" (each checked on a 4096² crop). | Badges: each cell's speedup over full res for that image (total_s from the json next to each png). The 4K runs are in `~/bulk/wd/klein_4k_cont/cinematic_v2/aesthetic_train_v2/4k/`. Ours: 5.5× and 3.9× at 2K, 7.8× and 6.7× at 4K. |
| M6 | none | - | 4 still images (no clip): text crops #15 and #3, 6-arm grids #26 and #10. | see `x_posts.md` |
| M7 | `M7_Stacks` | 12 s | Paper Fig. 7 methods: 4-step distilled FLUX.2 [klein], TeaCache, SpargeAttn. Each method alone (top) and with ours (bottom), two images each. White corner number: speedup over 50-step full resolution. Purple number by the arrow: speedup over the method alone. The purple numbers then change to the paper means. | Per image from total_s (same runs as `fig_compose_teacache.py`). Picks: distilled #9096 and #74035, TeaCache #86285 and #13582, SpargeAttn #11224 and #46496. All are Brian's picker picks. #74035 and #13582 are "other" picks from the Fig. 7 Combine Picks page. End: 2.5×, 2.8×, 4.0×, the paper means (Sec. 4.6). |
| M8 | `M8_Video` | 18 s | Titles name each model and its kind: "Wan2.2-TI2V-5B, bidirectional", then "Self-Forcing, autoregressive, distilled from Wan2.1-T2V-1.3B". Wan2.2: one large pair (full res left, ours right). Self-Forcing: six clips, three pairs at a time, full res on top and ours below, with corner badges. Each section is centred vertically, with its speedup right under the videos. The sets change through a dip to black (v6). | 1.46× and 1.42×: the paper means (Table 3), labelled "on average". Self-Forcing clips: #39 (paper Fig. 6), then Brian's 720p picks #3, #6, #1, #58, #89 (`experiments/sf_chunk_benchmark/fig6_picks_720.csv`). #43 (cat) was dropped: in ours the cat runs into the camera and ends out of focus. |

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
