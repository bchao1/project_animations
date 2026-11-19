"""Per-step keep/grow plot data for clip M4 (2026-11-13). Replays the paper's Fig. 3 logic (figure_scripts/fig5_v9.py,
state()) at every step of the climber run (cinematic 14, cont_mode), not just steps 39 and 41.

    source ~/wavelet-diffusion/configs/rhoda/env.sh && cd ~/wavelet-diffusion && $PY -W ignore \
        ~/project_animations/spectral_frontier_sampling/social/precompute_m4.py
Writes social/data/m4_states.json: per step i (0-based) n, n2, wc, floor, P (shipped test value), used rings and their
mapped log power, the estimate line past the measured band (tt, line), all in the rule's log-power units.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/bchao/wavelet-diffusion/figure_scripts")
import fig5_v9 as F

rule = F.make_rule()
d = np.load(F.DATA)
trace = json.loads(str(d["trace"]))
out = []
for i in [int(x) for x in d["i"]]:
    try:
        s = F.state(rule, d, trace, i)
    except Exception as e:          # early steps: no estimate yet
        out.append(dict(i=i, err=repr(e)[:120]))
        continue
    out.append({k: (v.tolist() if isinstance(v, np.ndarray) else (float(v) if isinstance(v, (np.floating, float)) else int(v)))
                for k, v in s.items()})
p = Path(__file__).resolve().parent / "data" / "m4_states.json"
p.write_text(json.dumps(out))
print(p, sum("err" not in o for o in out), "of", len(out), "steps with an estimate")
for o in out:
    print(o["i"], o.get("n"), o.get("n2"), None if "err" in o else round(o["P"] - o["floor"], 2), o.get("err", "")[:60])

# v4 (2026-11-13): the noise floor of every step (rule.lps[i + 1]), so the clip can lower the floor before step 17 too.
fp = p.with_name("m4_floor.json")
fp.write_text(json.dumps([float(rule.lps[i + 1]) for i in range(len(rule.lps) - 1)]))
print(fp, len(rule.lps) - 1, "floors")
