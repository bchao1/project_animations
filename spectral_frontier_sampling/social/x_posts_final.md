# Spectral Tracing X launch: final main posts

Snapshot of the thread editor on 2026-12-06, after Brian marked the main posts final. Each post names its clip in `clips/`.

Still open before posting: the arXiv link (`<id>`) in the last post of each thread.

## Main thread (Day 0) (@GordonWetzstein)

When: Key idea.

### 1/9 `master-01`

Clip: `M0_RaceWall.mp4`

```text
Does a foggy lake need the same compute as a crowded street?

Introducing Spectral Tracing, a training-free sampler that estimates each image's spectral frontier online (the highest frequency that has emerged from noise) and grows the latent continuously right along it. 1/9🧵
```

### 2/9 `master-02`

Clip: `E2_Sweep.mp4`

```text
Diffusion resolves low frequencies first and high frequencies later.

At each denoising step, averaging concentric rings of the 2D frequency spectrum builds one vertical column of a spectrogram.

The spectral frontier marks the boundary between the signal and noise regions.
```

### 3/9 `master-03`

Clip: `M3_Waste.mp4`

```text
The Nyquist limit ties this frontier directly to latent size: an n x n latent holds frequencies up to n/2.

Every token above the spectral frontier is compute spent on pure noise.

In our spectrogram analysis, full-resolution sampling spends 83% of its compute on noise-dominated frequencies.
```

### 4/9 `master-04`

Clip: `E7_Heuristic.mp4`

```text
Fixed schedules fall short in two ways. Each 2x jump adds frequencies that are still noise. Fixed stages also cannot match both smooth scenes, whose details emerge late, and detailed ones, whose details emerge early.

Spectral Tracing sizes the latent just above each image's frontier in small steps. The hatched area shows the extra compute fixed schedules spend above Spectral Tracing.
```

### 5/9 `master-05`

Clip: `M4_Trace.mp4`

```text
Is finding the frontier while sampling a chicken-and-egg problem? No.

Spectral power correlates across frequencies, so a closed-form estimator infers power at the current latent's Nyquist frequency from already-clean low frequencies.

When it rises above noise, the latent grows by a few tokens. This takes no training, no extra network calls, and just a couple of FFTs per step.
```

### 6/9 `master-06`

Clip: `M5_Results.mp4`

```text
On FLUX.2 [klein] at 2048x2048, Spectral Tracing samples natural images 4.7x faster than full resolution with comparable image quality, beating TeaCache, Bottleneck Sampling, and RALU in quality at the same speed.

At 4096x4096, Spectral Tracing extrapolates past the model's 4 MP training size and reaches 6.75x speedup. It still generates clean images while full resolution and the time-matched baselines break.
```

### 7/9 `master-07`

Clip: `M8_Video.mp4`

```text
Spectral Tracing works for video diffusion models too, with no training required.

It speeds up both bidirectional models like Wan2.2-TI2V-5B (1.46x faster) and autoregressive models like 4-step, 720p Self-Forcing (1.42x faster), while keeping comparable video quality.
```

### 8/9 `master-09`

Clip: `M7_Stacks.mp4`

```text
Spectral Tracing only changes latent size, so it stacks with accelerators that cut steps, cache features, or sparsify attention.

Combined, it is 2.5x faster than 4-step distilled FLUX.2 [klein] alone, 2.8x faster than TeaCache alone, and 4.0x faster than SpargeAttn alone.
```

### 9/9 `master-10`

Clip: none

```text
Work led by @BrianCChao and @austinthchi, together with @YarivLior, @howard_xhc, and @GordonWetzstein.

📄 Paper: https://arxiv.org/abs/<id>
🌐 Project page: https://bchao1.github.io/spectral-tracing/
```

## Brian Day 0: how it works (@BrianCChao)

When: Day 0, 30 to 60 min after Gordon; 1/7 quotes Gordon's 1/9.

### 1/7 `brian-01`

Clip: `M1G_AdaptiveGrid.mp4`

Quotes: `master-01`

```text
Each image grows its latent on its own schedule.

Four 2K and four 4K images, smooth to detailed: detailed ones grow early, and smooth ones stay coarse. On FLUX.2 [klein], Spectral Tracing averages 4.73x faster at 2048x2048 (comparable image quality) and 6.75x at 4096x4096. 1/7
```

### 2/7 `brian-02b`

Clip: `M2_Spectrogram.mp4`

```text
How does each image find its schedule? Diffusion generates images from coarse to fine, resolving low frequencies first and high frequencies later.

Stacking the 2D frequency spectrum across denoising steps builds a spectrogram. Its spectral frontier separates clean signal from noise.
```

### 3/7 `brian-03`

Clip: `E12_Test.mp4`

```text
At each step, Spectral Tracing takes the resolved low frequencies of the clean estimate (white dots) and extrapolates their power curve (dashed curve).

It compares that curve at the current latent's edge against the next step's noise floor (blue line).

Below the floor, the latent keeps its size. Above it, the sampler follows the curve out to the first size whose edge sits back under the floor. One rule picks both when and how much to grow.
```

### 4/7 `brian-02`

Clip: `E10_WallSchedules.mp4`

```text
Why let each image pick its own resolution schedule? Our earlier paper, Spectral Progressive Diffusion (NeurIPS 2026), used fixed stages (1/4, 1/2, 1) on one shared schedule.

Fixed stages waste compute on big jumps and mistime scenes. Here, smooth scenes grow late and detailed scenes grow early. Per-image timing on a fixed 2-stage ladder reaches 2.80x, while tracing the frontier in small steps reaches 4.73x.
```

### 5/7 `brian-04`

Clip: `E4_Power.mp4`

```text
Sorting scenes by band power from smooth to detailed shows why one schedule cannot fit every prompt.

On 2K FLUX.2 [klein], Spectral Tracing keeps comparable image quality to full resolution and beats TeaCache, Bottleneck Sampling, and RALU at the same speed. It runs 5.45x faster on the smoothest 5% of prompts and 3.94x faster on the most detailed 5%.
```

### 6/7 `brian-03c`

Clip: `E14_Code.mp4`

```text
In code, Spectral Tracing wraps any flow-matching DiT sampler in 7 added lines.

It keeps the same model, the same steps, and the same function signature. At each step, it runs two FFTs on the latent and clean estimate, then keeps or grows the latent.

It needs no training, no extra DiT calls, and no stage sizes or switch steps to set. On this prompt, it runs 5.3x faster.
```

### 7/7 `brian-06`

Clip: none

```text
This is my last project in the "token-efficient diffusion" lineage of works, and will most likely be my last PhD paper. I had a great time co-leading this with @austinthchi, alongside @YarivLior, @howard_xhc, and @GordonWetzstein.

📄 Paper: https://arxiv.org/abs/<id>
🌐 Project page: https://bchao1.github.io/spectral-tracing/
```

## Brian follow-up: 4K (@BrianCChao)

When: Day +2 or +3; 4K extrapolation and compute; 1/5 quotes Gordon's 1/9.

### 1/5 `brian2-01`

Clip: `E15_Zoom4K.mp4`

Quotes: `master-01`

```text
At 4096x4096, past FLUX.2 [klein]'s 4 MP training size, full resolution warps or duplicates structures.

Spectral Tracing starts from a small latent and grows it along the spectral frontier (highest frequency above noise). Scenes stay intact, 6.75x faster on average. 1/5
```

### 2/5 `brian-03b`

Clip: `E13_ComputeAxis.mp4`

```text
Why do more tokens bring bigger gains? Token count grows with the square of frequency, so high-frequency bands cost far more compute than low ones.

Re-spacing the vertical frequency axis turns area on the spectrogram into compute. Extending the ceiling from 2K to 4K adds a large high-frequency band that sits above the frontier in noise for most steps, so the waste Spectral Tracing skips grows with resolution.
```

### 3/5 `brian-05`

Clip: `E11_Resolution.mp4`

```text
As image resolution rises, more tokens go toward late high frequencies, so staying small early saves even more compute.

On the prompt shown here, speedup climbs from 1.4x at 1K to 4.7x at 2K and 6.5x at 4K.
```

### 4/5 `master-08`

Clip: `E9_Text4K.mp4`

```text
Fine text in 4K images is a tough test for FLUX.2 [klein]. At 4096x4096, full-resolution sampling ruins whole layouts as well as text.

Zooming into signs shows the gap. Spectral Tracing keeps scenes intact and gets 45% more signs exactly right than full resolution.
```

### 5/5 `brian2-06`

Clip: none

```text
Read the full paper or explore more clips on the project page.

📄 Paper: https://arxiv.org/abs/<id>
🌐 Project page: https://bchao1.github.io/spectral-tracing/
```
