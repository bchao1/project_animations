"""Capture per-step states of one Self-Forcing 1080p `chunk` run for the video-tube clip (E16, 2026-12-07).

Reruns the release sampler (wavelet-diffusion experiments/self_forcing_speed/run_sf_speed.py, same flags as
experiments/sf_chunk_benchmark/config.json resolutions.1080, but on one GPU: --split only moves the low/mid grids
to a second GPU and is bit-exact without it) on one MovieGen prompt, arm chunk:0.01, seed = prompt index.
It changes nothing in the research repo: a forward hook on the generator records every denoising call.

Writes OUT/:
  states.pt      list of 28 dicts (block b, step k, grid hw, sigma, x_in = noisy input x_t, x0 = output x0hat), fp16 CPU
  spectra.npz    per state and latent frame: radial power of x0hat and x_t in full-grid units (bins 0..68),
                 plus the final latent's per-frame spectra
  frames/b{b}_k{k}_{xt,x0}_{f}.jpg   decoded frames of the block at that state, at the state's own grid size
                 (one block of context before it, at the same grid); f = pixel frame index in the block
  final/{i:03d}.jpg  the 81 decoded frames of the finished video
  run/           run_sf_speed's own output (results.jsonl with the plan, latent .pt, mp4)
Usage (job, 1 B200):  bash capture_sf_video.sh [prompt_idx]
"""
import json
import math
import os
import sys

PROMPT = int(sys.argv[1]) if len(sys.argv) > 1 else 164
OUT = sys.argv[2] if len(sys.argv) > 2 else f"/home/bchao/project_animations/spectral_frontier_sampling/data/generated/sf_tube/p{PROMPT:04d}"
WDREPO = "/home/bchao/wavelet-diffusion"
os.makedirs(f"{OUT}/frames", exist_ok=True)
os.makedirs(f"{OUT}/final", exist_ok=True)

sys.argv = ["run_sf_speed.py", "--full_hw", "136,234", "--mid_hw", "90,156", "--low_hw", "60,104", "--rope_mode", "dual",
            "--decode_after", "--num_frames", "21", "--seed", "0", "--arms", "chunk:0.01", "--out", f"{OUT}/run",
            "--prompts", f"{WDREPO}/experiments/sf_chunk_benchmark/prompts/moviegen_extended_1003.txt",
            "--prompt_offset", str(PROMPT), "--n_prompts", "1"]
sys.path.insert(0, f"{WDREPO}/experiments/self_forcing_speed")
import run_sf_speed as R  # noqa: E402  (chdirs into SF_ROOT)
import numpy as np  # noqa: E402
import torch  # noqa: E402

CAP = {"on": False, "calls": [], "pipe": None}
_orig_sample = R.sample


def _hook(mod, args, kwargs, out):
    if not CAP["on"]:
        return
    t = int(kwargs["timestep"].flatten()[0])
    if t == int(CAP["pipe"].args.context_noise):  # t = 0 context passes write the caches; skip
        return
    CAP["calls"].append(dict(t=t, x_in=kwargs["noisy_image_or_video"].detach().half().cpu(), x0=out[1].detach().half().cpu()))


def sample(pipe, *a, **kw):
    CAP["pipe"] = pipe
    if not getattr(pipe, "_cap_hooked", False):
        pipe.generator.register_forward_hook(_hook, with_kwargs=True)
        pipe._cap_hooked = True
    CAP["on"] = kw.get("plan") is not None  # only the chunk arm (not the warm-up)
    try:
        return _orig_sample(pipe, *a, **kw)
    finally:
        CAP["on"] = False


R.sample = sample
R.main()

pipe = CAP["pipe"]
calls = CAP["calls"]
assert len(calls) == 28, len(calls)
rec = [json.loads(l) for l in open(f"{OUT}/run/results.jsonl")][-1]
plan = rec["plan"]
sig = [1.0, 0.9375, 0.8333, 0.625]
FULL, MID, LOW = (136, 234), (90, 156), (60, 104)
states = []
for i, c in enumerate(calls):
    b, k = divmod(i, 4)
    hw = tuple(c["x0"].shape[-2:])
    states.append(dict(b=b, k=k, hw=hw, sigma=sig[k], t=c["t"], x_in=c["x_in"], x0=c["x0"]))
torch.save(states, f"{OUT}/states.pt")
lat = torch.load(f"{OUT}/run/p{PROMPT:04d}_chunk0.01.pt")  # [1, 21, 16, 136, 234]
print("plan", plan, "states", [(s["b"], s["k"], s["hw"]) for s in states], flush=True)


def radial(z):  # z [C, F, h, w] on its grid -> [F, 69] in full-grid units (power x HW/hw, as the rule reads the full grid)
    C, F, h, w = z.shape
    P = torch.fft.fftshift(torch.fft.fft2(z.float(), norm="ortho"), dim=(-2, -1))
    P = P.real ** 2 + P.imag ** 2
    fy = torch.fft.fftshift(torch.fft.fftfreq(h)) * h
    fx = torch.fft.fftshift(torch.fft.fftfreq(w)) * w
    r = torch.round(torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)).long().view(-1)
    out = torch.full((F, 69), float("nan"))
    nyq = min(h, w) // 2
    for f in range(F):
        pf = P[:, f].mean(0).reshape(-1)
        s = torch.bincount(r, weights=pf, minlength=200)[:nyq + 1]
        n = torch.bincount(r, minlength=200)[:nyq + 1].clamp(min=1)
        out[f, :nyq + 1] = (s / n) * (FULL[0] * FULL[1] / (h * w))
    return out.numpy()


spec = dict(x0=np.stack([radial(s["x0"][0].permute(1, 0, 2, 3)) for s in states]),
            xt=np.stack([radial(s["x_in"][0].permute(1, 0, 2, 3)) for s in states]),
            final=radial(lat[0].permute(1, 0, 2, 3)),
            hw=np.array([s["hw"] for s in states]), b=np.array([s["b"] for s in states]), k=np.array([s["k"] for s in states]),
            sigma=np.array([s["sigma"] for s in states]))
np.savez(f"{OUT}/spectra.npz", **spec)
json.dump(dict(prompt_idx=PROMPT, prompt=rec["prompt"], plan=plan, wall_s=rec["wall_s"], tokens=rec["tokens"]),
          open(f"{OUT}/meta.json", "w"), indent=1)

# ---- decode
from PIL import Image  # noqa: E402
dev = torch.device("cuda")
vae = pipe.vae.to(dev)


def dec(z):  # [1, F, C, h, w] -> uint8 [T, h*8, w*8, 3]
    v = (vae.decode_to_pixel(z.to(dev, torch.bfloat16), use_cache=False) * 0.5 + 0.5).clamp(0, 1)
    return (v[0].permute(0, 2, 3, 1) * 255).to(torch.uint8).cpu().numpy()


def save(a, p, q=90):
    Image.fromarray(a).save(p, quality=q)


fin = dec(lat)
for i, fr in enumerate(fin):
    save(fr, f"{OUT}/final/{i:03d}.jpg")
nfb = 3
for s in states:
    b, k, (h, w) = s["b"], s["k"], s["hw"]
    ctx = lat[:, max(0, b - 1) * nfb:b * nfb].float()  # one block of context (finished x0)
    if (h, w) != FULL and ctx.shape[1]:
        ctx = R.dct_low(ctx, h, w) * math.sqrt(h * w / (FULL[0] * FULL[1]))  # as the low/mid caches see it
    for kind, z in (("x0", s["x0"]), ("xt", s["x_in"])):
        zz = torch.cat([ctx, z.float()], 1) if ctx.shape[1] else z.float()
        px = dec(zz)
        px = px[-nfb * 4:] if ctx.shape[1] else px  # block 0: 1 + 4 + 4 = 9 frames
        for f, fr in enumerate(px):
            save(fr, f"{OUT}/frames/b{b}_k{k}_{kind}_{f:02d}.jpg")
    print("decoded", b, k, (h, w), flush=True)
print("CAPTURE DONE", flush=True)
