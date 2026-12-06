"""Source text of the Spectral Tracing X launch set. Run to print char counts (X counts each URL as 23)."""
import re, sys
M = {}
M[1] = """Does a foggy lake need the same compute as a brick wall? Their fine detail emerges from noise at very different times.

Introducing Spectral Tracing: a training-free sampler that watches each image form and grows the latent only when new detail appears. No fixed stages. 4.7× faster at 2048².

1/8🧵"""
M[2] = """Every image has its own spectral frontier: the highest frequency that rises above the noise at each denoising step.

In a diffusion spectrogram, each column is one step and each row is one spatial frequency. Color marks noise versus signal. Coarse shapes turn into signal early, fine detail late, and the frontier between them shifts from image to image."""
M[3] = """A latent of side n holds frequencies up to n/2 (the Nyquist limit). Every token above the spectral frontier computes pure noise.

Spectral Tracing keeps the latent just above each image's frontier, step by step. Smooth images stay small for most of the run, while detailed ones grow early. The number and size of stages come from sampling, not a hand-tuned schedule."""
M[4] = """How does Spectral Tracing find the frontier while sampling?

At each step, the model's clean estimate already resolves the low frequencies, and spectral power correlates across frequencies. We infer power at the latent's edge in closed form. When it rises above noise, the latent grows by a few tokens.

Smooth prompts run 5.45× faster (bottom 5%). Detailed ones run 3.94× faster (top 5%)."""
M[5] = """Spectral Tracing needs no training and no extra network calls.

On FLUX.2 [klein] at 2048², it samples 4.7× faster than full resolution with comparable quality. At the same speed, it beats TeaCache, Bottleneck Sampling and RALU in image quality.

It also works on video: 1.46× faster on Wan2.2-TI2V-5B and 1.42× faster on the autoregressive Self-Forcing."""
M[6] = """Bonus: Spectral Tracing works past a model's training resolution, where full-resolution sampling breaks.

At 4096², above FLUX.2 [klein]'s 4 MP training size, full-resolution sampling misspells signs, breaks layouts and repeats strips at the edge. Time-matched TeaCache, Bottleneck Sampling and RALU break too.

Spectral Tracing sets the layout on a small latent and reaches 4K only for the last steps. It is 6.75× faster and spells text right more often."""
M[7] = """Spectral Tracing only changes latent size, so it stacks with accelerators that cut steps, cache features or sparsify attention.

Combined, it is 2.5× faster than 4-step distilled FLUX.2 [klein] alone, 2.8× faster than TeaCache alone, and 4.0× faster than SpargeAttn alone."""
M[8] = """Work led by @BrianCChao and @<austin>, together with @<author3>, @<author4> and @GordonWetzstein

📄 Paper: https://arxiv.org/abs/<id>
🌐 Project page: https://<project-page>"""

# Reply only, never in a thread: for readers who ask how this differs from SPEED (Gordon's post, 2026-05-19).
REPLY_SPEED = """SPEED times its stages from dataset statistics, the same for every image. Spectral Tracing reads each image while it samples and has no fixed stages. Comparison in Sec. 4 of the paper."""

Q = {}
Q["brian"] = {
1: """This project started with a simple question: why pick a diffusion model's resolution schedule before we know what the image looks like?

In Spectral Tracing, each image decides. At every step, the sampler reads the spectrum of the model's clean estimate and grows the latent when new frequencies leave the noise. No training, no extra network calls.

Full breakdown in @GordonWetzstein's post below:""",
2: """[2/3] How does Spectral Tracing detect a new frequency before the image is done?

At every step, the denoiser already predicts the clean image. Its low frequencies are clear, and power at nearby frequencies moves together. A few low rings of its spectrum predict the power at the latent's edge in closed form.""",
3: """[3/3] Because the same closed-form estimate works at any frequency, Spectral Tracing leaves fixed 2× ladders behind. The latent grows by 2 latents per side at a time, staying just above the frontier.

Each growth is capped at 2×, so a noisy estimate cannot jump straight to full size.""",
}
Q["austin"] = {
1: """Fixed resolution schedules force every image onto the same compute budget before a single denoising step runs.

Our new work, Spectral Tracing, builds the schedule during sampling, per image: NO hand-set stages, NO tuning, NO training.

(See full thread below)""",
2: """[2/3] Is per-image timing enough? We gave a fixed 2-stage ladder (half, then full resolution) our per-image timing. It reaches 2.80× over full resolution. Tracing the frontier in small steps reaches 4.73×.

Both pieces matter: when to grow, and growing by just enough.""",
3: """[3/3] The honest limit of Spectral Tracing: speedup depends on content and resolution headroom. Dense scenes grow early (3.94× on the most detailed 5% of prompts). On 4-step Self-Forcing at 720p, video models only tolerate a 1.5× latent growth per side, giving 1.42×.""",
}
Q["author3"] = {
1: """Why pay full compute to denoise details an image does not even have?

In our new work, Spectral Tracing, we introduce a sampler that spends compute only on frequencies emerging from noise, following how diffusion builds an image from coarse to fine. (See full thread below)""",
2: """[2/3] The spectral frontier is a property of each image, not the model. Under identical settings, smooth scenes like fog, open sand or plain backdrops stay on a small latent for most steps (5.45× faster on the smoothest 5%), while dense scenes grow early.""",
3: """[3/3] Where Spectral Tracing goes next: higher resolutions and longer videos, where the gap between the full grid and the frontier is widest. At 2× the native resolution of Wan2.2-TI2V-5B (4× the pixels), it is already 1.90× faster than full resolution.""",
}

URL = re.compile(r"https?://\S+")
def xlen(s): return len(URL.sub("x" * 23, s))
if __name__ == "__main__":
    for k, v in M.items():
        head = v[:280]
        print(f"master {k}/{len(M)}: {xlen(v)} chars", "| name+Introducing+? in 280:" if k == 1 else "",
              ("Spectral Tracing" in head and "Introducing" in head and "?" in head) if k == 1 else "")
    for a, t in Q.items():
        for k, v in t.items(): print(f"{a} {k}: {xlen(v)} chars")
