"""Source text of the Spectral Tracing X launch set. Run to print char counts (X counts each URL as 23)."""
import re, sys
M = {}
M[1] = """Diffusion gets slow at high resolution because DiT compute grows with every token. Progressive samplers help, but they use one resolution schedule for every image. Does a foggy lake need the same schedule as a brick wall?

Introducing Spectral Tracing: a training-free sampler that grows the latent with each image's own spectral frontier.

1/8🧵"""
M[2] = """First, how to read a spectrogram of diffusion. Each column is one denoising step. Each row is one spatial frequency. The color shows whether that frequency is still mostly noise or already mostly signal.

Coarse shapes turn into signal early, fine detail late. The edge between the two is the spectral frontier: the highest frequency that has come out of the noise. It rises over the steps, and every image has its own."""
M[3] = """Our key idea uses the Nyquist limit: a latent of side n can only hold frequencies up to n/2. So every token above the frontier is compute spent on pure noise.

Fixed schedules waste it twice. Each 2× jump adds a whole octave of frequencies that stay noise for several more steps. And one dataset-average timing grows a smooth image too early and a detailed one too late.

So we size the latent just above each image's frontier."""
M[4] = """But how do we find the frontier while sampling?

The clean estimate already resolves the low frequencies, and power is correlated across frequencies. So we infer the power at the latent's edge in closed form. When it rises above the noise, the latent grows by a few tokens.

Smooth images stay small longer (5.45× faster on the smoothest 5% of prompts). Detailed ones grow early (3.94×)."""
M[5] = """Spectral Tracing needs no training and no extra network calls.

On FLUX.2 [klein] at 2048², it samples 4.7× faster than full resolution with comparable image quality. At the same speed, it beats TeaCache, Bottleneck Sampling and RALU in image quality.

On video, it is 1.46× faster on Wan2.2-TI2V-5B and 1.42× faster on the autoregressive Self-Forcing."""
M[6] = """Spectral Tracing also holds up beyond the native resolution. At 4096², above FLUX.2 [klein]'s 4 MP training size, full-resolution sampling breaks: misspelled signs, broken layouts, repeated strips at the edge. Time-matched SPEED, TeaCache, Bottleneck Sampling and RALU break too.

Ours sets the layout on a small latent, inside the training range, and reaches 4K only for the last few steps. It is 6.75× faster and spells text right more often."""
M[7] = """Spectral Tracing only changes the latent size, so it stacks with other accelerators that cut steps, cache features or sparsify attention.

Combined, it is 2.5× faster than 4-step distilled FLUX.2 [klein] alone, 2.8× faster than TeaCache alone, and 4.0× faster than SpargeAttn alone."""
M[8] = """Work led by @BrianCChao and @<austin>, together with @<author3>, @<author4> and @GordonWetzstein

📄 Paper: https://arxiv.org/abs/<id>
🌐 Project page: https://<project-page>"""

Q = {}
Q["brian"] = {
1: """This project started with a question we could not shake after SPEED: why does every image get the same resolution schedule, when a misty lake and a brick facade reveal their detail at very different times?

Our new work, Spectral Tracing, lets each image decide. It reads the spectrum of the model's own clean estimate during sampling and grows the latent as soon as new frequencies leave the noise. No training, no extra network calls, no dataset fit.

See the full breakdown in @GordonWetzstein's post below:""",
2: """[2/4] How do we know a frequency has left the noise before the image is done?

At every step the model already predicts the clean image. Its low frequencies are clear, and power at nearby frequencies moves together. So a few low rings of its spectrum predict the power at the latent's edge, in closed form.""",
3: """[3/4] The same estimate works at any frequency, so the latent is no longer stuck on a 2× ladder. It can grow by 2 latents per side at a time, just above the frontier.

One growth is capped at 2×, so one bad estimate cannot jump straight to full size.""",
4: """[4/4] Spectral Tracing builds on our earlier SPEED (Spectral Progressive Diffusion), which grows resolution along a single denoising trajectory.

SPEED times each stage from a dataset-average spectrum. Spectral Tracing measures each sample's own spectrum, and SPEED's 2- or 3-stage schedule becomes one special case.""",
}
Q["austin"] = {
1: """Every progressive sampler we know of picks its resolution stages before the first step.

Our new work, Spectral Tracing, picks them during sampling, per image: NO hand-set stages, NO dataset fit, NO training.

(See full thread below)""",
2: """[2/3] Is per-sample timing enough? We gave SPEED's 2-stage ladder our per-image timing. It reaches 2.80× over full resolution. Tracing the frontier in small steps reaches 4.73×.

Both pieces matter: when to grow, and growing by just enough.""",
3: """[3/3] The honest limit: the speedup depends on the content. Highly detailed images grow early (3.94× on the most detailed 5% of prompts), and few-step video models leave little room: 1.42× on 4-step Self-Forcing at 720p.""",
}
Q["author3"] = {
1: """Why should a foggy beach cost as much to generate as a forest full of leaves?

In our new work, Spectral Tracing, we introduce a sampler that spends compute only on the frequencies that have come out of the noise, motivated by how diffusion builds an image from coarse to fine. (See full thread below)""",
2: """[2/3] The frontier is a property of each image, not of the model. On the same model and settings, smooth images stay on a small latent for most of the steps and detailed ones grow early.""",
3: """[3/3] Where this goes next: higher resolutions and longer videos, where the gap between the full grid and the frontier is largest. At 4× the native pixel count of Wan2.2-TI2V-5B, Spectral Tracing is already 1.90× faster than full resolution.""",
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
