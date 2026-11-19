# Spectral Tracing: X launch set (draft 2, 2026-11-13)

Assumptions (defaults I used, each one is yours to change):

- Master account `@GordonWetzstein`. Quote threads: `@BrianCChao`, Austin (`@<austin>`), and one senior co-author (`@<author3>`).
- Author list, order and handles are placeholders. The paper is anonymous, so they are not in it.
- arXiv and project-page links are placeholders. The paper is under CVPR 2027 review.
- Every number comes from the current paper text (`sec/1_intro.tex`, `sec/4_experiments.tex`, commit 6847109), except post 6.
- Post 6 (4K) comes from research-repo findings `2026-11-11_klein-4k-cinematic-v2.md` (6.75x, 58 prompts) and `2026-11-12_cinematic-text-2k.md` (4K section: OCR exact string 29/50 ours vs 20/50 full res). The baseline failures at 4K are a visual call on 8 prompts, with no metric.
- Footage: the v13 teaser scenes (`media/videos/animation_sfs_v13/1080p60/`). Its title cards say "Spectral Frontier Sampling", so no clip uses S00 or S09 from v13.

Rebuild this file with `python3 build_md.py`. The post text lives in `posts.py`.

## Clips

| Post | File | Length | Source (scene, beat) | Shows | Status |
|---|---|---|---|---|---|
| M1 | `post1_race.mp4` | ~10 s | NEW: climber (cinematic 14), full res and ours side by side on one wall clock. Ours is done at 13.2 s, full res at 70.5 s. End on the final image (Fig. 1 right, animated) | Ours finishes while full res is still noise | needs new render (previews exist for ours) |
| M2 | `post2_spectrogram.mp4` | ~14 s | v14 ST01 `xt` + `ring` + `sweep` + `frontier` -> ST03 `morph` (Fig. 2a and 2c, animated) | Image -> FFT -> one ring = one point -> one column per step, then the frontier moves per image | cut from v14 (paper colors, red signal and blue noise) |
| M3 | `post3_waste.mp4` | ~11 s | v14 ST02 `nyquist` + `area` + `fullres` + `speed` + `more_stages` (Fig. 2b, animated) | Side n holds up to n/2, area = compute, full res and 2x stages hatch wasted noise | cut from v14 |
| M4 | `post4_trace.mp4` | ~12 s | Fig. 3 (keep vs grow), animated. Fallback: v13 S06 `test` -> v14 ST07 `pair_loop` | Estimate at Nyquist below the floor: keep, above: grow, then two images trace their own staircases | Fig. 3 animation needs a new render. v14 has no estimator scene |
| M5 | `post5_results.mp4` | ~12 s | Fig. 4 2K rows (astronaut, snow), wipe across the 6 columns -> Fig. 6 videos (Self-Forcing viaduct, Wan2.2 rider), full res over ours | Time-matched baselines vs ours with speed badges, then video | new edit from figure source images + video runs |
| M6 | `post6_4k (4 images)` | - | Text crops #15 and #3 (Cinematic Text 4K page). 6-arm grids #26 and #10 (Klein 4K Baselines page). Or Fig. 4 4K rows | Full res misspells and gets edge bands, TeaCache doubles the helmet, RALU ripples, ours clean | images exist. Use 4 images, not a video, so readers can zoom |
| M7 | `post7_stacks.mp4` | ~9 s | Fig. 7: each method alone (top) -> + ours (bottom), one pair at a time with its speedup badge | Distilled 2.5x, TeaCache 2.8x, SpargeAttn 4.0x | new edit from Fig. 7 source images |
| B1 | `q1_1_question.mp4` | ~8 s | S05 `unknown` + `xhat_now` | True frontier hidden, then the model's clean guess at step 12 | cut from v13 |
| B2 | `q1_2_estimate.mp4` | ~10 s | S05 `rings` -> S06 `extrapolate` | Ring powers of the guess, then band out to the latent's edge | cut from v13 |
| B3 | `q1_3_small_steps.mp4` | ~8 s | S04 `ladder` + `cap` | Any grid size allowed, then a 64 -> 256 jump crossed out | cut from v13 |
| B4 | `q1_4_speed.mp4` | ~8 s | S06 `two_samples` | Two images cross at their own step, then SPEED's single line at step 27 | cut from v13 |
| A1 | `q2_1_cost.mp4` | ~6 s | S02 `nyquist` + `area` | Grid side n holds frequencies up to n/2, then height = compute | cut from v13 |
| A2 | `q2_2_ablation.mp4` | ~8 s | NEW: 2 bars, adaptive 2-stage 2.80x vs ours 4.73x, over S04 `saved` | Timing alone vs timing + small steps | needs new render |
| A3 | `q2_3_limit.mp4` | ~6 s | Fig. 6 Self-Forcing clip (prompt 39), full res vs ours | 4-step video, 1.42x | from paper video run |
| C1 | `q3_1_emblem.mp4` | ~9 s | v14 S00 emblem (re-render, name 'Spectral Tracing') -> S03 `same_speed` | Spectrogram fills, staircase hugs the frontier, then one SPEED schedule on two images | needs re-render |
| C2 | `q3_2_gallery.mp4` | ~8 s | S07 `gallery` -> S08 `spread` | Six images, each with its own staircase | cut from v13, then numbers on screen are cinematic-set, not paper |
| C3 | `q3_3_highres.mp4` | ~7 s | Wan2.2 at 4x native pixels (supp video run), full res vs ours | High-res video side by side, 1.90x | from supp video run |

## Master thread: @GordonWetzstein, weekday 8:30 am PT

### 1/8 Hook + name (345 chars), clip: post1_race.mp4, ~10 s

```text
Diffusion gets slow at high resolution because DiT compute grows with every token. Progressive samplers help, but they use one resolution schedule for every image. Does a foggy lake need the same schedule as a brick wall?

Introducing Spectral Tracing: a training-free sampler that grows the latent with each image's own spectral frontier.

1/8🧵
```

### 2/8 Reading the spectrogram (419 chars), clip: post2_spectrogram.mp4, ~14 s

```text
First, how to read a spectrogram of diffusion. Each column is one denoising step. Each row is one spatial frequency. The color shows whether that frequency is still mostly noise or already mostly signal.

Coarse shapes turn into signal early, fine detail late. The edge between the two is the spectral frontier: the highest frequency that has come out of the noise. It rises over the steps, and every image has its own.
```

### 3/8 Key idea (427 chars), clip: post3_waste.mp4, ~11 s

```text
Our key idea uses the Nyquist limit: a latent of side n can only hold frequencies up to n/2. So every token above the frontier is compute spent on pure noise.

Fixed schedules waste it twice. Each 2× jump adds a whole octave of frequencies that stay noise for several more steps. And one dataset-average timing grows a smooth image too early and a detailed one too late.

So we size the latent just above each image's frontier.
```

### 4/8 How (387 chars), clip: post4_trace.mp4, ~12 s

```text
But how do we find the frontier while sampling?

The clean estimate already resolves the low frequencies, and power is correlated across frequencies. So we infer the power at the latent's edge in closed form. When it rises above the noise, the latent grows by a few tokens.

Smooth images stay small longer (5.45× faster on the smoothest 5% of prompts). Detailed ones grow early (3.94×).
```

### 5/8 Results (352 chars), clip: post5_results.mp4, ~12 s

```text
Spectral Tracing needs no training and no extra network calls.

On FLUX.2 [klein] at 2048², it samples 4.7× faster than full resolution with comparable image quality. At the same speed, it beats TeaCache, Bottleneck Sampling and RALU in image quality.

On video, it is 1.46× faster on Wan2.2-TI2V-5B and 1.42× faster on the autoregressive Self-Forcing.
```

### 6/8 Beyond native resolution (444 chars), clip: post6_4k (4 images), -

```text
Spectral Tracing also holds up beyond the native resolution. At 4096², above FLUX.2 [klein]'s 4 MP training size, full-resolution sampling breaks: misspelled signs, broken layouts, repeated strips at the edge. Time-matched SPEED, TeaCache, Bottleneck Sampling and RALU break too.

Ours sets the layout on a small latent, inside the training range, and reaches 4K only for the last few steps. It is 6.75× faster and spells text right more often.
```

### 7/8 Stacks with others (282 chars), clip: post7_stacks.mp4, ~9 s

```text
Spectral Tracing only changes the latent size, so it stacks with other accelerators that cut steps, cache features or sparsify attention.

Combined, it is 2.5× faster than 4-step distilled FLUX.2 [klein] alone, 2.8× faster than TeaCache alone, and 4.0× faster than SpargeAttn alone.
```

### 8/8 Credits (170 chars), clip: none

```text
Work led by @BrianCChao and @<austin>, together with @<author3>, @<author4> and @GordonWetzstein

📄 Paper: https://arxiv.org/abs/<id>
🌐 Project page: https://<project-page>
```

## Quote thread 1: @BrianCChao, lane: Origin -> deep dive, +40 min

### [1/4] quotes master 1/8 (510 chars), clip: q1_1_question.mp4, ~8 s

```text
This project started with a question we could not shake after SPEED: why does every image get the same resolution schedule, when a misty lake and a brick facade reveal their detail at very different times?

Our new work, Spectral Tracing, lets each image decide. It reads the spectrum of the model's own clean estimate during sampling and grows the latent as soon as new frequencies leave the noise. No training, no extra network calls, no dataset fit.

See the full breakdown in @GordonWetzstein's post below:
```

### [2/4] (306 chars), clip: q1_2_estimate.mp4, ~10 s

```text
[2/4] How do we know a frequency has left the noise before the image is done?

At every step the model already predicts the clean image. Its low frequencies are clear, and power at nearby frequencies moves together. So a few low rings of its spectrum predict the power at the latent's edge, in closed form.
```

### [3/4] (250 chars), clip: q1_3_small_steps.mp4, ~8 s

```text
[3/4] The same estimate works at any frequency, so the latent is no longer stuck on a 2× ladder. It can grow by 2 latents per side at a time, just above the frontier.

One growth is capped at 2×, so one bad estimate cannot jump straight to full size.
```

### [4/4] (316 chars), clip: q1_4_speed.mp4, ~8 s

```text
[4/4] Spectral Tracing builds on our earlier SPEED (Spectral Progressive Diffusion), which grows resolution along a single denoising trajectory.

SPEED times each stage from a dataset-average spectrum. Spectral Tracing measures each sample's own spectrum, and SPEED's 2- or 3-stage schedule becomes one special case.
```

## Quote thread 2: @<austin>, lane: Skeptic -> evidence, +15 min

### [1/3] quotes master 1/8 (233 chars), clip: q2_1_cost.mp4, ~6 s

```text
Every progressive sampler we know of picks its resolution stages before the first step.

Our new work, Spectral Tracing, picks them during sampling, per image: NO hand-set stages, NO dataset fit, NO training.

(See full thread below)
```

### [2/3] (240 chars), clip: q2_2_ablation.mp4, ~8 s

```text
[2/3] Is per-sample timing enough? We gave SPEED's 2-stage ladder our per-image timing. It reaches 2.80× over full resolution. Tracing the frontier in small steps reaches 4.73×.

Both pieces matter: when to grow, and growing by just enough.
```

### [3/3] (220 chars), clip: q2_3_limit.mp4, ~6 s

```text
[3/3] The honest limit: the speedup depends on the content. Highly detailed images grow early (3.94× on the most detailed 5% of prompts), and few-step video models leave little room: 1.42× on 4-step Self-Forcing at 720p.
```

## Quote thread 3: @<author3>, lane: Question -> vision, +1 h 45 min

### [1/3] quotes master 1/8 (301 chars), clip: q3_1_emblem.mp4, ~9 s

```text
Why should a foggy beach cost as much to generate as a forest full of leaves?

In our new work, Spectral Tracing, we introduce a sampler that spends compute only on the frequencies that have come out of the noise, motivated by how diffusion builds an image from coarse to fine. (See full thread below)
```

### [2/3] (186 chars), clip: q3_2_gallery.mp4, ~8 s

```text
[2/3] The frontier is a property of each image, not of the model. On the same model and settings, smooth images stay on a small latent for most of the steps and detailed ones grow early.
```

### [3/3] (241 chars), clip: q3_3_highres.mp4, ~7 s

```text
[3/3] Where this goes next: higher resolutions and longer videos, where the gap between the full grid and the frontier is largest. At 4× the native pixel count of Wan2.2-TI2V-5B, Spectral Tracing is already 1.90× faster than full resolution.
```
