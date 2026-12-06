#!/usr/bin/env python
"""Real data for social C4_Goldilocks v2 (2026-12-06): one prompt (cinematic 12, Kyoto torii, seed 7000012), the release
sampler (cont_mode, 2K, klein base 9B) plus branches that put the SAME state on a smaller or larger grid.

Runs (all noise-matched: every grid starts from the DCT block of the same full-res seed noise):
  ours        cont_mode exactly as capture_v3.py (schedule checked against data/capture_v3/12/rule.json)
  fullres     256 grid at every step (the full-res sampler)
  big_<k>     from our state just before step k: grid -> 256 at step k (the sampler's own DCT paste), 256 to the end
  one_<k>_<n> from our state just before step k: grid -> n < ours at step k (exact inverse of the paste), one forward
  held_<n>    ours, but the grid never exceeds n; forced 2x growth at steps 48 and 49 to reach 256 at the end
  late_<n>    ours, grid capped at n up to step index 39, then ours again (2x cap per growth)
At the capture steps it saves x_t (latent, fp16), the x0-hat decode (jpg), and per-step forward times; finals as jpg.
For fullres / big at k it also decodes the band of x_t outside our grid's DCT block (what the extra tokens hold) and
measures how much of that band is the seed noise.

  bash scratch/c4_goldilocks_v2.sh      (PyTorchJob, 1 GPU; writes social/data/c4v2/)
"""
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

WD = Path("/home/bchao/wavelet-diffusion")
HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "social" / "data" / "c4v2"
sys.path.insert(0, str(WD))
spec = importlib.util.spec_from_file_location("cmb_run", WD / "experiments/cont_mode_benchmark/run.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
from experiments.fractional_expansion.run_oracle import dct2, idct2, upsample  # noqa: E402
from experiments.mlvae_aesthetic4k_2k.common2k import ring_index, ring_stats  # noqa: E402
from inference_progressive import flux2klein_pack, flux2klein_unpack, reset_scheduler_state  # noqa: E402
from PIL import Image  # noqa: E402

IDX, N, NF, DEV = 12, 50, 256, "cuda"
CAP = [35, 38, 40, 41]          # x0 indices (step = index + 1)
BR = [35, 38, 40]
SMALL = [64, 92, 110]


def downsample(x, sigma, n2):
    """exact inverse of run_oracle.upsample: keep the lowest n2 x n2 DCT block; returns (x', t')."""
    n1 = x.shape[-1]
    r = n1 / n2
    c = 1.0 - sigma + sigma / r
    return (idct2(dct2(x)[..., :n2, :n2]) / (r * c)).float(), (sigma / r) / c


def save_img(img, path, q=95):
    a = ((img[0].permute(1, 2, 0) + 1) * 127.5).round().clamp(0, 255).byte().cpu().numpy()
    Image.fromarray(a).save(path, quality=q)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    row = {int(r["prompt_index"]): r for r in csv.DictReader(open(WD / "experiments/figure_prompts/cinematic.csv"))}[IDX]
    tr, vae, sched = R.load_models(DEV)
    bn = R.bn_stats(vae, DEV)
    pipe = R.load_text_encoder()
    meta = {"idx": IDX, "seed": int(row["seed"]), "runs": {}}
    with torch.inference_mode():
        L = R.CFG["sampling"]["max_sequence_length"]
        emb = pipe.encode_prompt(prompt=row["prompt"], device=DEV, max_sequence_length=L)
        neg = pipe.encode_prompt(prompt=R.CFG["sampling"]["negative_prompt"], device=DEV, max_sequence_length=L)
        fwd = R.make_forward(tr, sched, emb, neg, g=R.CFG["sampling"]["guidance_scale"])
        z_full = R.initial_noise(int(row["seed"]), NF)
        z_dct = dct2(z_full.to(DEV).float())
        pre = {}

        def dec(lat):
            return R.decode(vae, lat, bn)

        def sample(tag, grid_fn, start=None, rule=None, cap=(), keep_pre=False):
            """generate_cont's loop (same paste, same t_eff rewind) with captures; start = (i0, x packed, h)."""
            R.setup_scheduler(sched, N, NF, DEV)
            if start is None:
                i0, h = 0, grid_fn(-1, None)
                x = flux2klein_pack(idct2(z_dct[..., :h, :h]).to(torch.bfloat16), h, h)
            else:
                i0, x, h = start
                x = x.clone()
                reset_scheduler_state(sched, i0)
            log = {"sizes": [], "K": [], "t_eff": [], "fwd_s": [], "grid": [], "sig": []}
            rings = {}
            for i in range(i0, N):
                if keep_pre and i in BR:
                    pre[i] = (x.clone(), h)
                h2 = grid_fn(i, h)
                if h2 != h:
                    sigma = float(sched.sigmas[i])
                    xu = flux2klein_unpack(x, h, h).float()
                    xf, t_eff = upsample(xu, sigma, h2, z_dct) if h2 > h else downsample(xu, sigma, h2)
                    sched.sigmas[i] = t_eff
                    sched.timesteps[i] = t_eff * 1000
                    reset_scheduler_state(sched, i)
                    h = h2
                    log["K"].append(i), log["sizes"].append(h), log["t_eff"].append(float(t_eff))
                    x = flux2klein_pack(xf.to(torch.bfloat16), h, h)
                sig = float(sched.sigmas[i])
                torch.cuda.synchronize()
                t0 = time.time()
                v = fwd(x, i, h)
                torch.cuda.synchronize()
                log["fwd_s"].append(time.time() - t0), log["grid"].append(h), log["sig"].append(sig)
                if rule is not None and h < NF:
                    if h not in rings:
                        rings[h] = ring_index(h, DEV)
                        rings[h] = (rings[h], rings[h][1].cpu().numpy())
                    st = ring_stats(flux2klein_unpack(x, h, h)[0], flux2klein_unpack(x.float() - sig * v.float(), h, h)[0],
                                    rings[h][0])
                    rule.observe(h, i, st, sig, rings[h][1])
                if i in cap:
                    xt = flux2klein_unpack(x.float(), h, h)
                    x0 = flux2klein_unpack(x.float() - sig * v.float(), h, h)
                    np.save(OUT / f"{tag}_xt_{i:02d}_n{h}.npy", xt[0].cpu().numpy().astype(np.float16))
                    np.save(OUT / f"{tag}_x0_{i:02d}_n{h}.npy", x0[0].cpu().numpy().astype(np.float16))
                    save_img(dec(x0), OUT / f"{tag}_x0_{i:02d}_n{h}.jpg")
                    save_img(dec(xt), OUT / f"{tag}_xtimg_{i:02d}_n{h}.jpg")
                x = sched.step(v, sched.timesteps[i], x, return_dict=False)[0]
            lat = flux2klein_unpack(x, NF, NF)
            save_img(dec(lat), OUT / f"{tag}_final.jpg")
            np.save(OUT / f"{tag}_final_lat.npy", lat[0].float().cpu().numpy().astype(np.float16))
            log["fwd_total_s"] = float(sum(log["fwd_s"]))
            meta["runs"][tag] = log
            (OUT / "meta.json").write_text(json.dumps(meta, default=float))
            print(tag, "K", log["K"], "sizes", log["sizes"], f"fwd {log['fwd_total_s']:.1f}s", flush=True)
            return log

        # ---- ours
        R.setup_scheduler(sched, N, NF, DEV)
        rule, _ = R.make_rule("cont_mode", "2k", sched.sigmas.detach().cpu().numpy().astype(np.float64))

        def ours_grid(i, h):
            return rule.ladder[0] if i < 0 else rule.next_grid(i, h)
        lo = sample("ours", ours_grid, rule=rule, cap=CAP, keep_pre=True)
        ref = json.loads((HERE / "data/capture_v3/12/rule.json").read_text())
        meta["ours_match"] = (lo["K"] == ref["K"] and lo["sizes"] == ref["sizes"])
        ours_g = lo["grid"]                                  # grid per step 0..49
        print("ours match", meta["ours_match"], flush=True)

        # ---- one-step too small, from our state just before step k
        meta["one"] = {}
        for k in BR:
            xk, hk = pre[k]
            for n in SMALL + [128]:
                if n >= hk:                                  # strictly below the grid before step k
                    continue
                R.setup_scheduler(sched, N, NF, DEV)
                sigma = float(sched.sigmas[k])
                xs, t2 = downsample(flux2klein_unpack(xk, hk, hk).float(), sigma, n)
                sched.sigmas[k] = t2
                sched.timesteps[k] = t2 * 1000
                xp = flux2klein_pack(xs.to(torch.bfloat16), n, n)
                v = fwd(xp, k, n)
                x0 = flux2klein_unpack(xp.float() - t2 * v.float(), n, n)
                save_img(dec(x0), OUT / f"one_{k:02d}_n{n}.jpg")
                np.save(OUT / f"one_{k:02d}_n{n}_x0.npy", x0[0].cpu().numpy().astype(np.float16))
                meta["one"][f"{k}_{n}"] = {"sigma": sigma, "t": float(t2)}
        (OUT / "meta.json").write_text(json.dumps(meta, default=float))

        # ---- full res
        sample("fullres", lambda i, h: NF, cap=CAP)

        # ---- too big at step k: our state pasted to 256
        for k in (35, 40):
            xk, hk = pre[k]
            sample(f"big_{k}", lambda i, h: NF, start=(k, xk, hk), cap=[c for c in CAP if c >= k])

        # ---- grid held small
        def held(n):
            def g(i, h):
                if i < 0:
                    return 64
                if i >= 49:
                    return NF
                if i >= 48:
                    return max(h, min(2 * n, NF))
                return max(h, min(ours_g[i], n))
            return g
        for n in SMALL:
            sample(f"held_{n}", held(n), cap=CAP)

        # ---- held small until index 39, then ours (2x cap)
        def late(n):
            def g(i, h):
                if i < 0:
                    return 64
                if i < 40:
                    return max(h, min(ours_g[i], n))
                return max(h, min(ours_g[i], 2 * h))
            return g
        for n in (92, 110):
            sample(f"late_{n}", late(n), cap=[40, 41])

        # ---- band of x_t outside our grid's DCT block (what the extra tokens hold), fullres and big_k
        bands = {}
        for tag, k in (("fullres", 35), ("fullres", 40), ("big_35", 35), ("big_40", 40)):
            xt = torch.from_numpy(np.load(OUT / f"{tag}_xt_{k:02d}_n{NF}.npy").astype(np.float32))[None].to(DEV)
            hk = ours_g[k]
            X = dct2(xt)
            m = torch.ones_like(X, dtype=torch.bool)
            m[..., :hk, :hk] = False
            sig = meta["runs"][tag]["sig"][k - meta["runs"][tag]["K"][0]] if tag.startswith("big") else \
                meta["runs"][tag]["sig"][k]
            hi, zh = X[m], z_dct[m]
            res = hi - sig * zh
            bands[f"{tag}_{k}"] = {"edge": hk, "sigma": sig, "n_coef": int(m.sum()),
                                   "cos_with_seed_noise": float((hi * zh).sum() / (hi.norm() * zh.norm())),
                                   "resid_frac": float((res.norm() / hi.norm()) ** 2),
                                   "hi_rms": float(hi.pow(2).mean().sqrt()), "noise_rms": float(sig * zh.pow(2).mean().sqrt())}
            Xh = torch.where(m, X, torch.zeros_like(X))
            Xl = torch.where(m, torch.zeros_like(X), X)
            save_img(dec(idct2(Xh).float()), OUT / f"{tag}_hi_{k:02d}.jpg")
            save_img(dec(idct2(Xl).float()), OUT / f"{tag}_lo_{k:02d}.jpg")
        meta["bands"] = bands
        print(json.dumps(bands, indent=1), flush=True)

        # ---- forward time per grid (CFG, 2 passes), 3 reps after a warm-up
        tt = {}
        R.setup_scheduler(sched, N, NF, DEV)
        for n in (64, 92, 110, 134, 144, 166, 200, 256):
            xp = flux2klein_pack(idct2(z_dct[..., :n, :n]).to(torch.bfloat16), n, n)
            fwd(xp, 30, n)
            ts = []
            for _ in range(3):
                torch.cuda.synchronize()
                t0 = time.time()
                fwd(xp, 30, n)
                torch.cuda.synchronize()
                ts.append(time.time() - t0)
            tt[n] = float(np.median(ts))
        meta["fwd_time_per_grid"] = tt
        (OUT / "meta.json").write_text(json.dumps(meta, default=float))
        print("times", tt, flush=True)
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
