#!/usr/bin/env python
"""Real data for social C4_Goldilocks v3 (2026-12-06): c4_goldilocks_v2.py for the other capture prompts, one model load.

Per prompt (cinematic list, release sampler cont_mode at 2K, klein base 9B; every run noise-matched to the same seed):
  ours          cont_mode as capture_v3.py (schedule checked against data/capture_v3/<idx>/rule.json)
  held_<n>      ours, but the grid never passes n; forced growth to min(2n, 256) at step index 48 and 256 at 49
  big_<k>       from our state just before step index k: grid -> 256 (the sampler's DCT paste), 256 to the end
  fullres       256 at every step; only its x_t at the candidate steps is used: the band outside our grid's DCT block
                (what the extra tokens of a 256 grid hold) is measured against the seed noise and decoded
Candidate steps CAND[idx] are where our grid edge is near the spectral frontier (data/sfs_v3.npz front_/ours_).
Saves (social/data/c4v3/<idx>/): x0-hat decodes (jpg) at each candidate step k and k + 1, finals (jpg), hi band decodes,
meta.json (grids, forward time per step, band stats). Timing: per-step forward times (sync'd, CFG, decodes outside).

  bash scratch/c4_goldilocks_v3.sh       (PyTorchJob, 1 GPU)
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
OUT0 = HERE / "social" / "data" / "c4v3"
sys.path.insert(0, str(WD))
spec = importlib.util.spec_from_file_location("cmb_run", WD / "experiments/cont_mode_benchmark/run.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
from experiments.fractional_expansion.run_oracle import dct2, idct2, upsample  # noqa: E402
from experiments.mlvae_aesthetic4k_2k.common2k import ring_index, ring_stats  # noqa: E402
from inference_progressive import flux2klein_pack, flux2klein_unpack, reset_scheduler_state  # noqa: E402
from PIL import Image  # noqa: E402

N, NF, DEV = 50, 256, "cuda"
CAND = {14: [41, 42, 43, 44], 50: [40, 41, 42, 43], 35: [43, 44, 45], 58: [36, 37, 38], 99: [43, 44, 45, 46],
        54: [43, 44, 45, 46]}


def downsample(x, sigma, n2):
    n1 = x.shape[-1]
    r = n1 / n2
    c = 1.0 - sigma + sigma / r
    return (idct2(dct2(x)[..., :n2, :n2]) / (r * c)).float(), (sigma / r) / c


def save_img(img, path, q=92):
    a = ((img[0].permute(1, 2, 0) + 1) * 127.5).round().clamp(0, 255).byte().cpu().numpy()
    Image.fromarray(a).save(path, quality=q)


def even(x):
    return max(64, 2 * int(round(x / 2)))


def main(ids):
    rows = {int(r["prompt_index"]): r for r in csv.DictReader(open(WD / "experiments/figure_prompts/cinematic.csv"))}
    tr, vae, sched = R.load_models(DEV)
    bn = R.bn_stats(vae, DEV)
    pipe = R.load_text_encoder()
    L = R.CFG["sampling"]["max_sequence_length"]

    def dec(lat):
        return R.decode(vae, lat, bn)

    with torch.inference_mode():
        neg = pipe.encode_prompt(prompt=R.CFG["sampling"]["negative_prompt"], device=DEV, max_sequence_length=L)
        for idx in ids:
            t_p = time.time()
            row = rows[idx]
            OUT = OUT0 / str(idx)
            OUT.mkdir(parents=True, exist_ok=True)
            if (OUT / "DONE").exists():
                print(idx, "done, skip", flush=True)
                continue
            cand = CAND[idx]
            meta = {"idx": idx, "name": row["name"], "seed": int(row["seed"]), "cand": cand, "runs": {}}
            emb = pipe.encode_prompt(prompt=row["prompt"], device=DEV, max_sequence_length=L)
            fwd = R.make_forward(tr, sched, emb, neg, g=R.CFG["sampling"]["guidance_scale"])
            z_dct = dct2(R.initial_noise(int(row["seed"]), NF).to(DEV).float())
            pre, xts = {}, {}

            def sample(tag, grid_fn, start=None, rule=None, cap=(), keep_pre=False, keep_xt=False, decode_x0=True):
                R.setup_scheduler(sched, N, NF, DEV)
                if start is None:
                    i0, h = 0, grid_fn(-1, None)
                    x = flux2klein_pack(idct2(z_dct[..., :h, :h]).to(torch.bfloat16), h, h)
                else:
                    i0, x, h = start
                    x = x.clone()
                    reset_scheduler_state(sched, i0)
                log = {"i0": i0, "sizes": [], "K": [], "fwd_s": [], "grid": [], "sig": []}
                rings = {}
                for i in range(i0, N):
                    if keep_pre and i in cand:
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
                        log["K"].append(i), log["sizes"].append(h)
                        x = flux2klein_pack(xf.to(torch.bfloat16), h, h)
                    sig = float(sched.sigmas[i])
                    if keep_xt and i in cand:
                        xts[i] = (flux2klein_unpack(x.float(), h, h).clone(), sig)
                    torch.cuda.synchronize()
                    t0 = time.time()
                    v = fwd(x, i, h)
                    torch.cuda.synchronize()
                    log["fwd_s"].append(time.time() - t0), log["grid"].append(h), log["sig"].append(sig)
                    if rule is not None and h < NF:
                        if h not in rings:
                            rings[h] = ring_index(h, DEV)
                            rings[h] = (rings[h], rings[h][1].cpu().numpy())
                        st = ring_stats(flux2klein_unpack(x, h, h)[0],
                                        flux2klein_unpack(x.float() - sig * v.float(), h, h)[0], rings[h][0])
                        rule.observe(h, i, st, sig, rings[h][1])
                    if decode_x0 and i in cap:
                        x0 = flux2klein_unpack(x.float() - sig * v.float(), h, h)
                        save_img(dec(x0), OUT / f"{tag}_x0_{i:02d}_n{h}.jpg")
                    x = sched.step(v, sched.timesteps[i], x, return_dict=False)[0]
                if decode_x0:
                    save_img(dec(flux2klein_unpack(x, NF, NF)), OUT / f"{tag}_final.jpg")
                log["fwd_total_s"] = float(sum(log["fwd_s"]))
                meta["runs"][tag] = log
                (OUT / "meta.json").write_text(json.dumps(meta, default=float))
                print(idx, tag, "K", log["K"], "sizes", log["sizes"], f"fwd {log['fwd_total_s']:.1f}s", flush=True)
                return log

            capk = sorted(set(cand) | {k + 1 for k in cand})
            R.setup_scheduler(sched, N, NF, DEV)
            rule, _ = R.make_rule("cont_mode", "2k", sched.sigmas.detach().cpu().numpy().astype(np.float64))
            lo = sample("ours", lambda i, h: rule.ladder[0] if i < 0 else rule.next_grid(i, h), rule=rule, cap=capk,
                        keep_pre=True)
            ref = json.loads((HERE / f"data/capture_v3/{idx}/rule.json").read_text())
            meta["ours_match"] = (lo["K"] == ref["K"] and lo["sizes"] == ref["sizes"])
            og = lo["grid"]
            print(idx, "ours match", meta["ours_match"], flush=True)

            # too small: about 0.5x and 0.65x of our grid at the middle candidate
            mid = og[cand[len(cand) // 2]]
            smalls = sorted({even(0.5 * mid), even(0.65 * mid)})
            meta["smalls"] = smalls

            def held(n):
                def g(i, h):
                    if i < 0:
                        return min(64, n)
                    if i >= 49:
                        return NF
                    if i >= 48:
                        return max(h, min(2 * n, NF))
                    return max(h, min(og[i], n))
                return g
            for n in smalls:
                sample(f"held_{n}", held(n), cap=capk)

            for k in cand:
                xk, hk = pre[k]
                sample(f"big_{k}", lambda i, h: NF, start=(k, xk, hk), cap=[k, k + 1])

            sample("fullres", lambda i, h: NF, keep_xt=True, decode_x0=False)
            bands = {}
            for k in cand:
                xt, sig = xts[k]
                hk = og[k]
                X = dct2(xt)
                m = torch.ones_like(X, dtype=torch.bool)
                m[..., :hk, :hk] = False
                hi, zh = X[m], z_dct[m]
                res = hi - sig * zh
                bands[str(k)] = {"edge": hk, "sigma": sig, "cos_with_seed_noise": float((hi * zh).sum() / (hi.norm() * zh.norm())),
                                 "resid_frac": float((res.norm() / hi.norm()) ** 2)}
                save_img(dec(idct2(torch.where(m, X, torch.zeros_like(X))).float()), OUT / f"fullres_hi_{k:02d}.jpg")
            meta["bands"] = bands
            meta["prompt_s"] = time.time() - t_p
            (OUT / "meta.json").write_text(json.dumps(meta, default=float))
            (OUT / "DONE").write_text("ok")
            print(idx, "bands", json.dumps(bands), f"prompt {meta['prompt_s']:.0f}s", flush=True)
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main([int(x) for x in sys.argv[1:]] or [14, 50, 35, 58, 99, 54])
