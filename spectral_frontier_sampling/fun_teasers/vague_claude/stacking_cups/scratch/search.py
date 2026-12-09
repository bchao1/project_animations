"""random search over the B flight parameters: no collisions, flip visible in frame."""
import math, os, sys, random
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "scratch"))
NIT = int(sys.argv[1]) if len(sys.argv) > 1 else 300
sys.argv = ["x", "0", "0"]
import scene as S
import timeline as TL
from mathutils import Vector
import importlib.util
spec = importlib.util.spec_from_file_location("chk", os.path.join(HERE, "scratch", "check.py"))
src = open(os.path.join(HERE, "scratch", "check.py")).read().replace("\nmain()\n", "\n")
chk = {"__file__": os.path.join(HERE, "scratch", "check.py")}
exec(compile(src, "check", "exec"), chk)

def score(js=(0, 4, 9)):
    tot, n = 0.0, 0
    for j in js:
        k = j + 1
        for i in range(31):
            t = TL.T_GROW[j] + TL.G_DUR * i / 31
            st = S.cup_states(t)
            if st[k] is None or st[j] is None:
                continue
            Wk = chk["world_pts"](st[k]); Wj = chk["world_pts"](st[j])
            if any(chk["inside"](p, st[j]) for p in Wk) or any(chk["inside"](p, st[k]) for p in Wj):
                return 1e9
            if min(p.z for p in Wk) < -0.01:
                return 1e9
            tgt, fh, az, el = S.camera_pose(t)
            d = fh / (2 * S.TANV); a, e = math.radians(az), math.radians(el)
            cam = Vector((tgt[0] + d * math.sin(a) * math.cos(e), tgt[1] - d * math.cos(a) * math.cos(e), tgt[2] + d * math.sin(e)))
            fwd = (Vector(tgt) - cam).normalized(); right = fwd.cross(Vector((0, 0, 1))).normalized(); up = right.cross(fwd)
            out = 0
            for p in Wk:
                v = p - cam; zc = v.dot(fwd)
                if abs(v.dot(right) / zc / (18.0 / S.LENS)) > 0.97 or abs(v.dot(up) / zc / S.TANV) > 0.97:
                    out += 1
            th = abs(st[k]["rot"][1])
            w = 1.0 + 2.0 * math.sin(th)          # the middle of the flip matters most
            tot += w * out / len(Wk); n += w
    return tot / n

rnd = random.Random(1)
best = (1e9, None)
for it in range(NIT):
    prm = dict(FL_PF=rnd.uniform(0.5, 0.75), FL_X0=rnd.uniform(1.3, 2.4), FL_Z0=rnd.uniform(0.0, 0.8),
               FL_TOP=rnd.uniform(0.03, 0.3), FL_BUMP=rnd.uniform(0.0, 0.8), FL_QX=rnd.uniform(0.6, 1.0),
               FL_QTH=rnd.uniform(0.5, 1.0), CAM_ZB=rnd.uniform(0.6, 0.95), CAM_FB=rnd.uniform(0.36, 0.44))
    for kk, v in prm.items():
        setattr(S, kk, v)
    sc = score() - 0.15 * (prm["CAM_FB"] - 0.36)     # prefer a bigger subject a little
    if sc < best[0]:
        best = (sc, prm)
        print(round(sc, 4), {k: round(v, 3) for k, v in prm.items()}, flush=True)
