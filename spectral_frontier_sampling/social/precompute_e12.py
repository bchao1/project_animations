"""Data for E12_Test (2026-11-19): the rule's real per-step test for the climber (cinematic 14, paper Fig. 1 / Fig. 3).

Reuses the paper's Fig. 3 code (wavelet-diffusion figure_scripts/fig5_v10.py: make_rule, state) on the paper's rule
inputs (figures/fig5_frontier/rule_inputs_14.npz, from fig5_frontier_data.py 14: ring stats, sigma, counts and the trace
of the release cont_mode run). state() asserts that its estimate equals the stored trace and that its keep / grow equals
the shipped decision (decision "mode": P = ln P_hat - sd^2 + ln u vs the floor ln P*(s_{i+1}; delta)), and that the new
grid's Nyquist is the first ring past the edge whose line is below the floor.

Per coarse step i (0..45; steps 46..49 run at full res, no test): n, the next grid, the floor, the test value P at the edge,
the resolved rings (used) and their mapped powers (dots, + ln u as in the paper), and the line over rings tt (the online
estimate, + ln u), all in natural-log power. Steps before the rule can read anything (est = nan) have no line.

    source ~/wavelet-diffusion/configs/rhoda/env.sh && $PY precompute_e12.py
Writes data/e12_rule.json.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/home/bchao/wavelet-diffusion/figure_scripts")
sys.path.insert(0, "/home/bchao/wavelet-diffusion")
import fig5_v10 as F  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "e12_rule.json")
d = np.load(F.DATA, allow_pickle=True)
trace = json.loads(str(d["trace"]))
rule = F.make_rule()


def state(i, j, rec):
    """fig5_v10.state with the line capped at ring 128 (the prior's last ring; fig5_v10 goes to 1.32 omega_c, which
    passes 128 on the large grids). Same asserts: the estimate = the trace, keep / grow = the shipped decision, and the
    new Nyquist = the first ring past the edge whose line is below the floor."""
    sig, n = float(d["sig"][j]), int(rec["n"])
    st, cnt, wc = d[f"stats_{i:02d}"], d[f"cnt_{n}"], n // 2
    e, sd = rule.estimate(n, wc, st, sig, cnt)
    assert np.isclose(e, rec["est"]) and np.isclose(sd, rec["sd"])
    lnu = float(np.log(rec["u"]))
    floor, P = float(rule.lps[i + 1]), e - sd ** 2 + lnu
    nxt = trace[j + 1]["n"] if rec.get("next") is None else rec["next"]
    assert (P >= floor) == (rec.get("next") is not None), (i, P, floor, rec)
    C = st[0] / (1 - sig)
    obs = np.arange(2, int(round(0.375 * wc)) + 1)
    off, lam = rule.vae[n]["offset_vs_corpus_m"], rule.vae[n]["lambda"]
    rel = sig * np.sqrt(st[2, obs] / (2 * cnt[obs] * rule.n_ch / 2)) / ((1 - sig) * np.exp(rule.m[obs - 2] + off))
    used = obs[(rel < 0.5) & (C[obs] > 0)]
    mapped = rule.m[used - 2] + (np.log(C[used]) - rule.m[used - 2] - off[used - 2]) / lam[used - 2]
    tt = np.arange(obs.max(), min(128, int(round(1.32 * wc))) + 1)
    est = np.array([rule.estimate(n, t, st, sig, cnt) for t in tt])
    line = est[:, 0] - est[:, 1] ** 2 + lnu
    if nxt > n and nxt < 256:
        assert tt[(tt > wc) & (line < floor)][0] == nxt // 2, (i, nxt)
    return dict(P=float(P), used=used, mapped=mapped + lnu, tt=tt, line=line)


steps = []
for j, rec in enumerate(trace):
    i, n = int(rec["i"]), int(rec["n"])
    nxt = int(trace[j + 1]["n"]) if j + 1 < len(trace) else 256
    if rec.get("next") is not None:
        nxt = int(rec["next"])
    base = {"i": i, "n": n, "next": nxt, "fire": bool(rec["fire"]), "floor": float(rule.lps[i + 1])}
    if not np.isfinite(rec["est"]):
        steps.append(base)
        continue
    s = state(i, j, rec)
    base.update({"P": s["P"], "used": [int(x) for x in s["used"]], "mapped": [float(x) for x in s["mapped"]],
                 "tt": [int(x) for x in s["tt"]], "line": [float(x) for x in s["line"]]})
    steps.append(base)
json.dump({"K": [int(x) for x in d["K"]], "sizes": [int(x) for x in d["sizes"]], "steps": steps}, open(OUT, "w"))
fires = [s["i"] for s in steps if s["fire"]]
print("steps", len(steps), "fires", fires, "first line", next(s["i"] for s in steps if "line" in s))
