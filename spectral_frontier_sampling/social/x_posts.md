# Spectral Tracing: X launch set (draft 3, 2026-12-04)

Assumptions (defaults I used, each one is yours to change):

- Master account `@GordonWetzstein`. Quote threads: `@BrianCChao`, Austin (`@<austin>`), and one senior co-author (`@<author3>`).
- Author list, order and handles are placeholders. The paper is anonymous, so they are not in it.
- arXiv and project-page links are placeholders. The paper is under CVPR 2027 review.
- Every number comes from the current paper text (`sec/1_intro.tex`, `sec/4_experiments.tex`, commit 6847109), except post 6.
- Post 6 (4K) comes from research-repo findings `2026-11-11_klein-4k-cinematic-v2.md` (6.75x, 58 prompts) and `2026-11-12_cinematic-text-2k.md` (4K section: OCR exact string 29/50 ours vs 20/50 full res). The baseline failures at 4K are a visual call on 8 prompts, with no metric.
- Footage: the v13 teaser scenes (`media/videos/animation_sfs_v13/1080p60/`). Its title cards say "Spectral Frontier Sampling", so no clip uses S00 or S09 from v13.

- Draft 3 makes the launch stand alone: no post names SPEED, the hook leads with per-image detail, not DiT cost. Draft 2 text is in git history.
- Order idea: open with the two-staircase clip (C1 emblem) and move the race to post 5, so the first seconds do not look like the SPEED launch video.

Rebuild this file with `python3 build_md.py`. The post text lives in `posts.py`.

## Clips

| Post | File | Length | Source (scene, beat) | Shows | Status |
|---|---|---|---|---|---|
| M1 | `post1_race.mp4` | ~10 s | NEW: climber (cinematic 14), full res and ours side by side on one wall clock. Ours is done at 13.2 s, full res at 70.5 s. End on the final image (Fig. 1 right, animated) | Ours finishes while full res is still noise | needs new render (previews exist for ours) |
| M2 | `post2_spectrogram.mp4` | ~14 s | v14 ST01 `xt` + `ring` + `sweep` + `frontier` -> ST03 `morph` (Fig. 2a and 2c, animated) | Image -> FFT -> one ring = one point -> one column per step, then the frontier moves per image | cut from v14 (paper colors, red signal and blue noise) |
| M3 | `post3_waste.mp4` | ~11 s | v14 ST02 `nyquist` + `area` + `fullres` + `speed` + `more_stages` (Fig. 2b, animated) | Side n holds up to n/2, area = compute, full res and 2x stages hatch wasted noise | cut from v14 |
| M4 | `post4_trace.mp4` | ~12 s | Fig. 3 (keep vs grow), animated. Fallback: v13 S06 `test` -> v14 ST07 `pair_loop` | Estimate at Nyquist below the floor: keep, above: grow, then two images trace their own staircases | Fig. 3 animation needs a new render. v14 has no estimator scene |
| M5 | `post5_results.mp4` | ~12 s | Fig. 4 2K rows (astronaut, snow), wipe across the 6 columns -> Fig. 6 videos (Self-Forcing viaduct, Wan2.2 rider), full res over ours | Time-matched baselines vs ours with speed badges, then video | rendered `clips/M5_Results.mp4` has a SPEED column and a SPEED "stray shadow" note: re-render without SPEED |
| M6 | `post6_4k (4 images)` | - | Text crops #15 and #3 (Cinematic Text 4K page). 6-arm grids #26 and #10 (Klein 4K Baselines page). Or Fig. 4 4K rows | Full res misspells and gets edge bands, TeaCache doubles the helmet, RALU ripples, ours clean | images exist. Use 4 images, not a video, so readers can zoom |
| M7 | `post7_stacks.mp4` | ~9 s | Fig. 7: each method alone (top) -> + ours (bottom), one pair at a time with its speedup badge | Distilled 2.5x, TeaCache 2.8x, SpargeAttn 4.0x | new edit from Fig. 7 source images |
| B1 | `q1_1_question.mp4` | ~8 s | S05 `unknown` + `xhat_now` | True frontier hidden, then the model's clean guess at step 12 | cut from v13 |
| B2 | `q1_2_estimate.mp4` | ~10 s | S05 `rings` -> S06 `extrapolate` | Ring powers of the guess, then band out to the latent's edge | cut from v13 |
| B3 | `q1_3_small_steps.mp4` | ~8 s | S04 `ladder` + `cap` | Any grid size allowed, then a 64 -> 256 jump crossed out | cut from v13 |
| A1 | `q2_1_cost.mp4` | ~6 s | S02 `nyquist` + `area` | Grid side n holds frequencies up to n/2, then height = compute | cut from v13 |
| A2 | `q2_2_ablation.mp4` | ~8 s | NEW: 2 bars, adaptive 2-stage 2.80x vs ours 4.73x, over S04 `saved` | Timing alone vs timing + small steps | needs new render |
| A3 | `q2_3_limit.mp4` | ~6 s | Fig. 6 Self-Forcing clip (prompt 39), full res vs ours | 4-step video, 1.42x | from paper video run |
| C1 | `q3_1_emblem.mp4` | ~9 s | v14 S00 emblem (re-render, name 'Spectral Tracing') -> S03 `same_speed` | Spectrogram fills, staircase hugs the frontier, then one fixed schedule (no SPEED label) on two images | needs re-render |
| C2 | `q3_2_gallery.mp4` | ~8 s | S07 `gallery` -> S08 `spread` | Six images, each with its own staircase | cut from v13, then numbers on screen are cinematic-set, not paper |
| C3 | `q3_3_highres.mp4` | ~7 s | Wan2.2 at 4x native pixels (supp video run), full res vs ours | High-res video side by side, 1.90x | from supp video run |

## Master thread: @GordonWetzstein, weekday 8:30 am PT

### 1/8 Hook + name (298 chars), clip: post1_race.mp4, ~10 s

```text
Does a foggy lake need the same compute as a brick wall? Their fine detail emerges from noise at very different times.

Introducing Spectral Tracing: a training-free sampler that watches each image form and grows the latent only when new detail appears. No fixed stages. 4.7× faster at 2048².

1/8🧵
```

### 2/8 Reading the spectrogram (354 chars), clip: post2_spectrogram.mp4, ~14 s

```text
Every image has its own spectral frontier: the highest frequency that rises above the noise at each denoising step.

In a diffusion spectrogram, each column is one step and each row is one spatial frequency. Color marks noise versus signal. Coarse shapes turn into signal early, fine detail late, and the frontier between them shifts from image to image.
```

### 3/8 Key idea (366 chars), clip: post3_waste.mp4, ~11 s

```text
A latent of side n holds frequencies up to n/2 (the Nyquist limit). Every token above the spectral frontier computes pure noise.

Spectral Tracing keeps the latent just above each image's frontier, step by step. Smooth images stay small for most of the run, while detailed ones grow early. The number and size of stages come from sampling, not a hand-tuned schedule.
```

### 4/8 How (389 chars), clip: post4_trace.mp4, ~12 s

```text
How does Spectral Tracing find the frontier while sampling?

At each step, the model's clean estimate already resolves the low frequencies, and spectral power correlates across frequencies. We infer power at the latent's edge in closed form. When it rises above noise, the latent grows by a few tokens.

Smooth prompts run 5.45× faster (bottom 5%). Detailed ones run 3.94× faster (top 5%).
```

### 5/8 Results (354 chars), clip: post5_results.mp4, ~12 s

```text
Spectral Tracing needs no training and no extra network calls.

On FLUX.2 [klein] at 2048², it samples 4.7× faster than full resolution with comparable quality. At the same speed, it beats TeaCache, Bottleneck Sampling and RALU in image quality.

It also works on video: 1.46× faster on Wan2.2-TI2V-5B and 1.42× faster on the autoregressive Self-Forcing.
```

### 6/8 Beyond native resolution (455 chars), clip: post6_4k (4 images), -

```text
Bonus: Spectral Tracing works past a model's training resolution, where full-resolution sampling breaks.

At 4096², above FLUX.2 [klein]'s 4 MP training size, full-resolution sampling misspells signs, breaks layouts and repeats strips at the edge. Time-matched TeaCache, Bottleneck Sampling and RALU break too.

Spectral Tracing sets the layout on a small latent and reaches 4K only for the last steps. It is 6.75× faster and spells text right more often.
```

### 7/8 Stacks with others (272 chars), clip: post7_stacks.mp4, ~9 s

```text
Spectral Tracing only changes latent size, so it stacks with accelerators that cut steps, cache features or sparsify attention.

Combined, it is 2.5× faster than 4-step distilled FLUX.2 [klein] alone, 2.8× faster than TeaCache alone, and 4.0× faster than SpargeAttn alone.
```

### 8/8 Credits (170 chars), clip: none

```text
Work led by @BrianCChao and @<austin>, together with @<author3>, @<author4> and @GordonWetzstein

📄 Paper: https://arxiv.org/abs/<id>
🌐 Project page: https://<project-page>
```

## Quote thread 1: @BrianCChao, lane: Origin -> deep dive, +40 min

### [1/3] quotes master 1/8 (399 chars), clip: q1_1_question.mp4, ~8 s

```text
This project started with a simple question: why pick a diffusion model's resolution schedule before we know what the image looks like?

In Spectral Tracing, each image decides. At every step, the sampler reads the spectrum of the model's clean estimate and grows the latent when new frequencies leave the noise. No training, no extra network calls.

Full breakdown in @GordonWetzstein's post below:
```

### [2/3] (309 chars), clip: q1_2_estimate.mp4, ~10 s

```text
[2/3] How does Spectral Tracing detect a new frequency before the image is done?

At every step, the denoiser already predicts the clean image. Its low frequencies are clear, and power at nearby frequencies moves together. A few low rings of its spectrum predict the power at the latent's edge in closed form.
```

### [3/3] (284 chars), clip: q1_3_small_steps.mp4, ~8 s

```text
[3/3] Because the same closed-form estimate works at any frequency, Spectral Tracing leaves fixed 2× ladders behind. The latent grows by 2 latents per side at a time, staying just above the frontier.

Each growth is capped at 2×, so a noisy estimate cannot jump straight to full size.
```

## Quote thread 2: @<austin>, lane: Skeptic -> evidence, +15 min

### [1/3] quotes master 1/8 (260 chars), clip: q2_1_cost.mp4, ~6 s

```text
Fixed resolution schedules force every image onto the same compute budget before a single denoising step runs.

Our new work, Spectral Tracing, builds the schedule during sampling, per image: NO hand-set stages, NO tuning, NO training.

(See full thread below)
```

### [2/3] (268 chars), clip: q2_2_ablation.mp4, ~8 s

```text
[2/3] Is per-image timing enough? We gave a fixed 2-stage ladder (half, then full resolution) our per-image timing. It reaches 2.80× over full resolution. Tracing the frontier in small steps reaches 4.73×.

Both pieces matter: when to grow, and growing by just enough.
```

### [3/3] (267 chars), clip: q2_3_limit.mp4, ~6 s

```text
[3/3] The honest limit of Spectral Tracing: speedup depends on content and resolution headroom. Dense scenes grow early (3.94× on the most detailed 5% of prompts). On 4-step Self-Forcing at 720p, video models only tolerate a 1.5× latent growth per side, giving 1.42×.
```

## Quote thread 3: @<author3>, lane: Question -> vision, +1 h 45 min

### [1/3] quotes master 1/8 (273 chars), clip: q3_1_emblem.mp4, ~9 s

```text
Why pay full compute to denoise details an image does not even have?

In our new work, Spectral Tracing, we introduce a sampler that spends compute only on frequencies emerging from noise, following how diffusion builds an image from coarse to fine. (See full thread below)
```

### [2/3] (255 chars), clip: q3_2_gallery.mp4, ~8 s

```text
[2/3] The spectral frontier is a property of each image, not the model. Under identical settings, smooth scenes like fog, open sand or plain backdrops stay on a small latent for most steps (5.45× faster on the smoothest 5%), while dense scenes grow early.
```

### [3/3] (253 chars), clip: q3_3_highres.mp4, ~7 s

```text
[3/3] Where Spectral Tracing goes next: higher resolutions and longer videos, where the gap between the full grid and the frontier is widest. At 2× the native resolution of Wan2.2-TI2V-5B (4× the pixels), it is already 1.90× faster than full resolution.
```

## Reply only (do not post in a thread)

If someone asks how this differs from SPEED:

```text
SPEED times its stages from dataset statistics, the same for every image. Spectral Tracing reads each image while it samples and has no fixed stages. Comparison in Sec. 4 of the paper.
```
