# Spectral Tracing X launch: final main posts

Snapshot of the thread editor on 2026-12-06, after Brian marked the main posts final (plain openers, no IMO). Each post names its clip in `clips/`.

arXiv link filled in on 2026-12-09: https://arxiv.org/abs/2612.12113 (last post of each thread). The posts are final.

## Main thread (Day 0) (@GordonWetzstein)

When: Key idea.

### 1/9 `master-01`

Clip: `M0_RaceWall.mp4`

```text
Diffusion models spend the same compute on a foggy lake as on a crowded street. Why pay full resolution for frequencies still buried in noise?

Introducing Spectral Tracing: a training-free sampler that estimates each image's spectral frontier online and grows the latent right along it. On FLUX.2 [klein] at 2048x2048, we sample natural images 4.7x faster than full resolution with comparable quality. 1/9🧵
```

### 2/9 `master-02`

Clip: `E2_Sweep.mp4`

```text
Our starting point is a simple observation: diffusion builds images coarse to fine, resolving low frequencies early and high frequencies late.

At each step, averaging concentric rings of the 2D spectrum forms one column of a spectrogram. The spectral frontier marks where clean signal rises above noise.
```

### 3/9 `master-03`

Clip: `M3_Waste.mp4`

```text
By the Nyquist limit, an n x n latent holds frequencies up to n/2. Every token above an image's spectral frontier, the highest clean frequency, pays for pure noise.

The result? In our spectrogram analysis, full-resolution sampling spends 83% of its compute on noise-dominated frequencies.
```

### 4/9 `master-04`

Clip: `E7_Heuristic.mp4`

```text
Fixed resolution schedules fall short in two ways. Each 2x jump adds frequencies still buried in noise, and shared stage times mistime both smooth and detailed scenes.

We grow the latent just above each image's frontier in small steps instead. The hatched area shows the extra compute fixed schedules waste.
```

### 5/9 `master-05`

Clip: `M4_Trace.mp4`

```text
To track each image's frontier online, we use a closed-form estimator. Spectral power correlates across frequencies, so we infer power at the latent's Nyquist limit directly from already-clean low frequencies.

When that power rises above noise, we grow the latent by a few tokens. This needs no training, no extra network calls, and a couple of FFTs per step.
```

### 6/9 `master-06`

Clip: `M5_Results.mp4`

```text
We evaluate Spectral Tracing on FLUX.2 [klein] at 2048x2048. It samples natural images 4.7x faster than full resolution with comparable quality, outperforming TeaCache, Bottleneck Sampling, and RALU at the same speed.

At 4096x4096, past the model's 4 MP training size, we reach 6.75x speedup while keeping images clean where full resolution breaks.
```

### 7/9 `master-07`

Clip: `M8_Video.mp4`

```text
Spectral Tracing transfers directly to video diffusion models, with no training required.

We achieve 1.46x speedup over full resolution on the bidirectional Wan2.2-TI2V-5B model and 1.42x on the autoregressive 4-step, 720p Self-Forcing model, with comparable video quality.
```

### 8/9 `master-09`

Clip: `M7_Stacks.mp4`

```text
A neat property of changing just the latent size is that Spectral Tracing stacks cleanly with accelerators that cut steps, cache features, or sparsify attention.

Combined, we run 2.5x faster than 4-step distilled FLUX.2 [klein] alone, 2.8x faster than TeaCache alone, and 4.0x faster than SpargeAttn alone.
```

### 9/9 `master-10`

Clip: none

```text
Work led by @BrianCChao and @austinthchi, together with @YarivLior, @howard_xhc, and @GordonWetzstein.

📄 Paper: https://arxiv.org/abs/2612.12113
🌐 Project page: https://bchao1.github.io/spectral-tracing/
```

## Brian Day 0: how it works (@BrianCChao)

When: Day 0, 30 to 60 min after Gordon; 1/7 quotes Gordon's 1/9.

### 1/7 `brian-01`

Clip: `M1G_AdaptiveGrid.mp4`

Quotes: `master-01`

```text
Why hand-pick resolution schedules for progressive diffusion sampling?

In Spectral Tracing, each image grows on its own schedule, as shown across these 2K and 4K scenes. On FLUX.2 [klein], it averages 4.73x faster at 2048x2048 with comparable quality and 6.75x faster at 4096x4096. (Full thread below) 1/7
```

### 2/7 `brian-02b`

Clip: `M2_Spectrogram.mp4`

```text
This spectrogram shows what a diffusion model actually builds at each step.

Coarse structures emerge early and fine details emerge late. Stacking the 2D frequency spectrum over denoising steps reveals the exact spectral frontier separating clean signal from pure noise.
```

### 3/7 `brian-03`

Clip: `E12_Test.mp4`

```text
We use a single closed-form test to size the latent.

We fit a power curve (dashed curve) to resolved low frequencies (white dots) and test the edge against the next noise floor (blue line). Below it, keep the latent. Above it, jump to the smallest size back under the floor. One rule picks when and how much to grow.
```

### 4/7 `brian-02`

Clip: `E10_WallSchedules.mp4`

```text
In our earlier NeurIPS 2026 paper, Spectral Progressive Diffusion, we used fixed 1/4, 1/2, 1 stages on a shared schedule.

Big jumps still waste compute, and smooth scenes grow late while detailed ones grow early. Per-image timing on a fixed 2-stage ladder reaches 2.80x, while tracing the frontier in small steps hits 4.73x.
```

### 5/7 `brian-04`

Clip: `E4_Power.mp4`

```text
We sorted 1000 prompts by band power from smooth to detailed, and one schedule cannot fit them all.

On 2K FLUX.2 [klein], Spectral Tracing runs 5.45x faster on the smoothest 5% of prompts and 3.94x faster on the most detailed 5%, keeping comparable image quality to full resolution.
```

### 6/7 `brian-03c`

Clip: `E14_Code.mp4`

```text
Our sampler adds 7 lines of code around a plain flow-matching DiT loop.

It keeps the same model, steps, and signature. Each step runs two FFTs on the latent and clean estimate, then keeps or grows the latent. No training. No extra DiT calls. No stage sizes or switch steps to tune. On this prompt, it runs 5.3x faster.
```

### 7/7 `brian-06`

Clip: none

```text
This is my last project in the "token-efficient diffusion" lineage of works, and will most likely be my last PhD paper. I had a great time co-leading this with @austinthchi, alongside @YarivLior, @howard_xhc, and @GordonWetzstein.

📄 Paper: https://arxiv.org/abs/2612.12113
🌐 Project page: https://bchao1.github.io/spectral-tracing/
```

## Brian follow-up: 4K (@BrianCChao)

When: Day +2 or +3; 4K extrapolation and compute; 1/5 quotes Gordon's 1/9.

### 1/5 `brian2-01`

Clip: `E15_Zoom4K.mp4`

Quotes: `master-01`

```text
When you push FLUX.2 [klein] to 4096x4096, past its 4 MP training size, full-resolution sampling warps and duplicates structures.

Spectral Tracing starts small and grows the latent along each image's spectral frontier, keeping scenes intact while running 6.75x faster on average. (Full thread below) 1/5
```

### 2/5 `brian-03b`

Clip: `E13_ComputeAxis.mp4`

```text
Token count grows with frequency squared, so high frequencies dominate diffusion compute.

Re-spacing the vertical frequency axis turns spectrogram area into compute. Going from 2K to 4K adds a large high-frequency band that sits in noise until late steps, so the waste we skip grows with resolution.
```

### 3/5 `brian-05`

Clip: `E11_Resolution.mp4`

```text
We ran the same prompt at 1K, 2K, and 4K, and the speedup climbs with target resolution.

Staying on a small latent during early denoising avoids far more noisy high-frequency tokens as images get larger. On this walk-through, Spectral Tracing climbs from 1.4x at 1K to 4.7x at 2K and 6.5x at 4K.
```

### 4/5 `master-08`

Clip: `E9_Text4K.mp4`

```text
We tested small text at 4096x4096 on FLUX.2 [klein]. At 4K, full-resolution sampling breaks both layouts and spelling.

Zooming into each sign shows the gap: Spectral Tracing keeps scenes intact and hits 45% more exact OCR string matches than full resolution.
```

### 5/5 `brian2-06`

Clip: none

```text
Read the full paper or explore more clips on the project page. See @GordonWetzstein's main thread for 2K, video, and stacking results.

📄 Paper: https://arxiv.org/abs/2612.12113
🌐 Project page: https://bchao1.github.io/spectral-tracing/
```
