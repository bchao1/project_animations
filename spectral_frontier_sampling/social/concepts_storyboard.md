# Concept clips (C series): storyboard

Brian, 2026-12-06: "the key to an amazing launch is a BOOM". These are concept explainers in the vibe of the LoT clips
(`../../lot_diffusion`): one running object transformed in place, analogies people already know, toy grids built
from real images. They follow the X-clip rules of the project-animations skill (`references/clips.md`):
no captions, no headers, no provenance text, only short layout labels and counts; counts name their total from the
first frame; speedups (purple `#E040FB`) only after the moment that earns them; the first frame already looks good.

House look: same helpers and colors as `x_clips_v6.py` (import it). Black background, CMU Serif via `tx()`.
Ours / the latent edge = amber `#FFCA28`. Spectrogram colors = paper RdBu_r (blue noise, red signal, white frontier).
Signal `#58C4DD`, noise `#FC6255` where a two-color code is needed (SPEED teaser convention).
1080p60, 10 to 20 s, faststart, finals in `clips/C*_<Name>.mp4`.

Facts every clip may use (all from the paper data already on disk):
- A latent of side n holds frequencies up to n/2 and has (n/2)² tokens. Full res at 2K: n = 256, 16,384 tokens.
- Our grid grows in steps of 2 latents, at most 2x per growth. SPEED-3 on the climber: 64, 128, 256 at steps 27 and 36.
- SNR of ring w at step k = (1 − σ_k)² P[w] / σ_k². A ring has emerged when SNR > δ = 0.01. The frontier is the last ring of
  the run of emerged rings counted up from ring 1 (`project_website_viz/README.md`, Definitions).
- Per-step real data: `data/capture_v3/<idx>/` (x0-hat frames, spectra, rule trace, ring stats) for cinematic prompts
  14 (climber), 50 (mountain lake, smooth), 12 (Kyoto torii, detailed), 35, 58, 99, 54; `data/sfs_v3.{npz,json}`;
  `social/data/e12_rule.json` (the rule's per-step test on the climber); `social/data/m4trace/` (climber x_t frames).
- Climber: full res 70.5 s vs ours 13.2 s (5.3x). Per-prompt speedups: `data/sfs_v3.json`.

| Clip | Script | Length | What you see | Point |
|---|---|---|---|---|
| C1_SeaLevel | x_concepts_a_v1.py | 15 s | The radial power spectrum ln P(w) of two real images drawn as mountain ranges (low frequency left, high right): lake (50, steep, smooth) and torii (12, high ridge, detailed), thumbnails above. Noise is a sea; as the steps run, the sea level (noise floor ln(δ σ²/(1−σ)²)) drops and land surfaces from the left. The shoreline is the spectral frontier. Beside each, a small token grid grows only as new land appears; counts "N of 16,384 tokens". Ends on each image's speedup. | The frontier is where signal meets the falling noise; smooth images stay small longer. Opens Gordon's thread (foggy lake vs dense scene). |
| C7_Fog | x_concepts_a_v1.py | 12 s | The climber's mountain at one step: the left part above sea level is clear, the rest is under fog (we cannot see the final spectrum while sampling). White dots on the visible rings; a ruler lies along the visible slope and extends into the fog to the latent edge; where the extended line meets the next step's sea level is the new edge. Uses e12_rule.json numbers. | The estimator without equations: measure the clean low frequencies, extend the slope. |
| C2_TwoViews | x_concepts_b_v1.py | 12 s | Left: toy token grid over the climber (tokens colored by the mean of their pixels). Right: the 2D spectrum with an amber disc of radius n/2. Linked: add one row and column of tokens and the disc grows by one ring. Count "N of 16,384 tokens" and "frequencies up to n/2". | Nyquist made visible: latent size = how many frequencies it can hold. |
| C3_Zipper | x_concepts_b_v1.py | 14 s | Two copies of the same grid on the climber. Left "2x stages": at one step every token splits into four at once (a pop). Right "Spectral Tracing": rows and columns slide in a few at a time, like a zipper, following the real schedule. Counts on both. | Small steady growth vs big jumps that add a whole octave of noise. |
| C4_Goldilocks | x_concepts_c_v1.py | 14 s | Three grids over a detailed real image at the same step: too small (the fine pattern aliases into ripples, "too small"), too big (most tokens hold static, "too big"), just right (grid edge on the frontier, "just right"). Then the "just right" one keeps tracking as steps run. Labeled toy. | Growth timing matters in both directions: this is keep-or-grow with no plot. |
| C6_Progressive | x_concepts_c_v1.py | 13 s | A real image loads coarse to fine like a progressive JPEG (real DCT truncation of the final image), next to the climber's x0-hat frames doing the same. Then the "full size every step" way: each coarse frame computed on the full 16,384-token grid, a token counter running up; then ours on the growing grid with its smaller count. | A familiar picture of coarse-to-fine, and why full price for every coarse step is waste. |
| C5_Band | x_concepts_d_v1.py | 14 s | A toy song's spectrogram (numpy STFT of a synthetic track, labeled "toy"): bass enters first, chords next, hi-hats last. A recorder at full sample rate from second 0 wastes most of its samples (hatched); a recorder whose sample rate rises as instruments enter does not. Then the same picture morphs into the climber's image spectrogram with our amber trace. | The same idea in audio; sets up "next: audio and other continuous diffusion". |
| C8_Coastlines | x_concepts_d_v1.py | 15 s | Many real images (the capture prompts plus the 1000-prompt set's per-image data where spectra exist) each become their own mountain and shoreline curve, then fly into one bundle of frontier curves sorted smooth to detailed, colored blue to red. | No shared schedule fits every image; not cherry-picked. |

Versions: v1 (2026-12-06) first build. Scripts are versioned; never edit a rendered version in place.
