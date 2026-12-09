"""Geometry check without rendering (bpy python): for every frame, test that no cup surface enters another cup's
solid volume or the floor, and how much of each visible cup is inside the camera frame.
Usage: .../bpy45/bin/python scratch/check.py [t0 t1]"""
import math
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import scene as S  # noqa: E402
import timeline as TL  # noqa: E402
from mathutils import Euler, Vector  # noqa: E402

PROF = TL.profile(24)
PTS = [(r * math.sin(a), -r * math.cos(a), z) for _, r, z in PROF for a in [2 * math.pi * i / 24 for i in range(24)]]


def world_pts(s):
    R = Euler(s["rot"], "XYZ").to_matrix()
    L = Vector(s["loc"])
    return [L + R @ Vector((p[0] * s["sx"], p[1] * s["sx"], p[2] * s["sz"])) for p in PTS]


def inside(p, s):
    """is world point p inside the solid outer volume of cup state s (minus a small margin)?"""
    R = Euler(s["rot"], "XYZ").to_matrix()
    q = R.transposed() @ (p - Vector(s["loc"]))
    z = q.z / s["sz"]
    if z < 0.02 or z > 0.98:
        return False
    r = math.hypot(q.x, q.y) / s["sx"]
    ro = TL.radius_at(z)
    if r >= ro * 0.995:
        return False
    cavity = r < ro - TL.WALL * 1.05 and z < 1 - TL.WALL * 1.05      # inside the hollow: fine
    return not cavity


def main():
    t0, t1 = (float(sys.argv[1]), float(sys.argv[2])) if len(sys.argv) > 2 else (0.0, TL.DUR)
    bad = 0
    f = int(t0 * TL.FPS)
    while f / TL.FPS < t1:
        t = f / TL.FPS
        st = S.cup_states(t)
        vis = [k for k in range(TL.NC) if st[k] is not None]
        tgt, fh, az, el = S.camera_pose(t)
        d = fh / (2 * S.TANV)
        a, e = math.radians(az), math.radians(el)
        cam = Vector((tgt[0] + d * math.sin(a) * math.cos(e), tgt[1] - d * math.cos(a) * math.cos(e), tgt[2] + d * math.sin(e)))
        fwd = (Vector(tgt) - cam).normalized()
        right = fwd.cross(Vector((0, 0, 1))).normalized()
        up = right.cross(fwd)
        msgs = []
        for k in vis:
            W = world_pts(st[k])
            if min(p.z for p in W) < -0.01 * TL.H[k]:
                msgs.append(f"cup{k} below floor {min(p.z for p in W):.3f}")
            for j in vis:
                if j == k:
                    continue
                n = sum(1 for p in W if inside(p, st[j]))
                if n:
                    msgs.append(f"cup{k} in cup{j} ({n} pts)")
            out = 0
            for p in W:
                v = p - cam
                zc = v.dot(fwd)
                x, y = v.dot(right) / zc / (18.0 / S.LENS), v.dot(up) / zc / S.TANV
                if abs(x) > 1 or abs(y) > 1:
                    out += 1
            if out:
                msgs.append(f"cup{k} {100 * out // len(W)}% out of frame")
        if msgs:
            bad += 1
            print(f"{t:6.3f}", "; ".join(msgs))
        f += 2
    print("frames with notes:", bad)


main()
