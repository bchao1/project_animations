"""2D designs of the 15 snowflake stages (env anim): python make_flakes.py
Writes data/flakes.json (per stage: outline contours in scene units, frost beads, new tips for sparkles) and
data/tex/bump_SS.png (ridge height map), plus scratch/flakes_sheet.png to look at.

Each stage is the union of simple six-fold pieces. The outer radius is R[k] = SIZES[k] / 64 (real schedule OURS[50]).
Detail comes coarse first, fine last:
  stage 0      plain hexagon plate
  stages 1-3   the edges cave in: hexagon -> sectored star -> six arms
  stages 4-8   arms lengthen, side branches bud near the centre and grow (longest near the centre)
  stages 9-12  twigs on the side branches, then small barbs along the edges
  stages 13-14 tip plates and frost beads at the tips (beads are 3D spheres, built in scene.py)
"""
import json
import math
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import timeline as TL  # noqa: E402

PX = 0.002                       # scene units per raster pixel
ROT = [math.pi / 2 + a * math.pi / 3 for a in range(6)]   # arm directions (one arm points up)
BX = [0.95, 1.25, 1.55, 1.85, 2.15, 2.45, 2.75, 3.05, 3.35, 3.62]   # side-branch roots along an arm


def core(k):
    """centre plate: (circumradius, how far its edges cave in). Stages 0-2 it is the whole flake; later it settles
    into a small hexagonal plate at the root of the arms."""
    R = TL.R[k]
    return [(R, 0.0), (R, 0.16), (R, 0.36), (0.95, 0.50), (0.75, 0.42), (0.60, 0.32)][k] if k < 6 else (0.52, 0.24)


def core_outline(Rc, d, n=720):
    """hexagon of circumradius Rc (corners on the arm directions) whose edge midpoints cave in by fraction d."""
    pts = []
    for i in range(n):
        th = 2 * math.pi * i / n
        tp = ((th - math.pi / 2) % (math.pi / 3)) - math.pi / 6       # -30..30 deg, 0 = edge midpoint
        r = Rc * math.cos(math.pi / 6) / math.cos(tp)
        r *= 1 - d * math.cos(3 * tp) ** 2
        pts.append((r * math.cos(th), r * math.sin(th)))
    return pts


def strip(L, w0, w1, tl):
    """tapered piece along +u from u=0 to u=L, pointed tip of length tl, in local (u, v)."""
    tl = min(tl, 0.5 * L)
    return [(-0.02, -w0 / 2), (L - tl, -w1 / 2), (L, 0.0), (L - tl, w1 / 2), (-0.02, w0 / 2)]


def place(pts, ox, oy, ang):
    c, s = math.cos(ang), math.sin(ang)
    return [(ox + u * c - v * s, oy + u * s + v * c) for u, v in pts]


def branch_len(x, R):
    return max(0.0, min(0.55 * (R - x - 0.12), 0.62 * x, 1.3))


def stage_design(k):
    """-> polys (list of point lists, union), ridges (list of (polyline, width)), beads [(x,y,r)], tips [(x,y,level)]"""
    R = TL.R[k]
    polys, ridges, beads, tips = [], [], [], []
    Rc, d = core(k)
    polys.append(core_outline(Rc, d))
    # growth rings in the plate (bump only), corners on the arm directions
    for f, k0 in ((0.62, 1), (0.34, 3)):
        if k >= k0:
            hx = [(f * Rc * math.cos(a), f * Rc * math.sin(a)) for a in ROT]
            ridges.append((hx + [hx[0]], 0.016))
    barb = {11: 0.024, 12: 0.034, 13: 0.04, 14: 0.046}.get(k, 0.0)
    for a, ang in enumerate(ROT):
        loc = []          # pieces in arm-local coords (arm along +u)
        lr = []
        if k >= 3:
            loc.append(strip(R, 0.17, 0.10, 0.09))
            lr.append(([(0.0, 0.0), (R - 0.05, 0.0)], 0.022))
            tips.append((R, 0.0, 0))
        if k >= 13:                                   # small hexagonal tip plate
            hr = 0.09 if k == 13 else 0.125
            loc.append([(R - hr + hr * math.cos(math.pi / 3 * i), hr * math.sin(math.pi / 3 * i)) for i in range(6)])
            beads.append((R + 0.01, 0.0, 0.045))
        for x in BX:
            L = branch_len(x, R)
            if L < 0.03 or k < 4:
                continue
            for sg in (1, -1):
                bang = sg * math.pi / 3
                loc.append(place(strip(L, 0.085, 0.05, 0.06), x, 0.0, bang))
                lr.append((place([(0.0, 0.0), (max(0.0, L - 0.04), 0.0)], x, 0.0, bang), 0.016))
                tips.append((x + L * math.cos(bang), L * math.sin(bang), 1))
                if k >= 13:
                    beads.append((x + (L + 0.005) * math.cos(bang), (L + 0.005) * math.sin(bang), 0.032))
                # twigs on the branch: one side parallel to the arm (outward), the other side at 120 deg
                g = {9: 0.4, 10: 0.7}.get(k, 1.0 if k >= 11 else 0.0)
                if g > 0 and L > 0.3:
                    s = 0.14
                    while s < L - 0.12:
                        lt = min(0.16, 0.38 * (L - s - 0.06)) * g
                        if lt > 0.025:
                            bx, by = x + s * math.cos(bang), s * math.sin(bang)
                            for tang in (0.0, sg * 2 * math.pi / 3):
                                loc.append(place(strip(lt, 0.042, 0.026, 0.035), bx, by, tang))
                                ex, ey = bx + lt * math.cos(tang), by + lt * math.sin(tang)
                                tips.append((ex, ey, 2))
                                if k >= 14:
                                    beads.append((ex, ey, 0.022))
                        s += 0.13
                # barbs along the branch edges, pointing to its tip
                if barb > 0 and L > 0.2:
                    s = 0.10
                    while s < L - 0.10:
                        for side in (1, -1):
                            w = 0.085 / 2 - (0.035 / 2) * s / L
                            p = [(s, side * w * 0.8), (s + 0.025, side * w * 0.8),
                                 (s + 0.025 + 0.5 * barb, side * (w + 0.866 * barb))]
                            loc.append(place(p, x, 0.0, bang))
                        s += 0.075
        # barbs along the main arm edges
        if barb > 0:
            u = 0.55
            while u < R - 0.16:
                for side in (1, -1):
                    w = 0.17 / 2 - (0.07 / 2) * u / R
                    p = [(u, side * w * 0.8), (u + 0.03, side * w * 0.8), (u + 0.03 + 0.5 * barb, side * (w + 0.866 * barb))]
                    loc.append(p)
                    if k >= 14 and int(u / 0.08) % 3 == 0:
                        beads.append((u + 0.03 + 0.5 * barb, side * (w + 0.866 * barb), 0.016))
                u += 0.08
        for p in loc:
            polys.append(place(p, 0.0, 0.0, ang))
        for pl, w in lr:
            ridges.append((place(pl, 0.0, 0.0, ang), w))
    # beads and tips are in arm-local coords, appended once per arm in arm order (main() rotates them)
    return polys, ridges, beads, tips


def rasterize(k):
    R = TL.R[k]
    E = R + 0.2
    N = int(math.ceil(2 * E / PX))
    polys, ridges, beads_l, tips_l = stage_design(k)
    m = Image.new("L", (N, N), 0)
    dr = ImageDraw.Draw(m)
    w2p = lambda x, y: ((x + E) / PX, (E - y) / PX)                    # noqa: E731
    for p in polys:
        dr.polygon([w2p(x, y) for x, y in p], fill=255)
    h = Image.new("L", (N, N), 0)
    dh = ImageDraw.Draw(h)
    for pl, w in ridges:
        dh.line([w2p(x, y) for x, y in pl], fill=255, width=max(2, int(w / PX)), joint="curve")
    h = h.filter(ImageFilter.GaussianBlur(3.0))
    # faceted relief: height = distance to the outline (capped), so every arm, branch and twig gets a roof-shaped
    # ridge and the plate a sloped rim; the growth rings sit on top. Stands in for a bevel.
    dist = cv2.distanceTransform((np.asarray(m) > 127).astype(np.uint8), cv2.DIST_L2, 5) * PX
    roof = np.clip(dist / 0.085, 0, 1) ** 0.75
    hh = np.clip(0.8 * roof + 0.2 * np.asarray(h, float) / 255.0 * (roof > 0), 0, 1)
    h = Image.fromarray((hh * 255).astype(np.uint8))
    return E, N, np.asarray(m), np.asarray(h), beads_l, tips_l


def main():
    os.makedirs(os.path.join(HERE, "data", "tex"), exist_ok=True)
    out = {"stages": []}
    thumbs = []
    prev_tips = set()
    for k in range(TL.NST):
        E, N, m, h, beads_l, tips_l = rasterize(k)
        # beads and tips: stage_design appended them per arm in arm-local coords; recover the arm of each by order
        beads, tips = [], []
        # re-run per arm to know which arm each item belongs to (cheap)
        polys, ridges, b_all, t_all = stage_design(k)
        nb, nt = len(b_all) // 6, len(t_all) // 6
        for a, ang in enumerate(ROT):
            c, s = math.cos(ang), math.sin(ang)
            for x, y, r in b_all[a * nb:(a + 1) * nb]:
                beads.append([x * c - y * s, x * s + y * c, r])
            for x, y, lv in t_all[a * nt:(a + 1) * nt]:
                tips.append([round(x * c - y * s, 3), round(x * s + y * c, 3), lv])
        key = lambda p: (round(p[0], 2), round(p[1], 2))                 # noqa: E731
        new = [p for p in tips if key(p) not in prev_tips]
        prev_tips = {key(p) for p in tips}
        if k == 0:
            new = [[TL.R[0] * math.cos(a), TL.R[0] * math.sin(a), 0] for a in ROT]
        cs, hier = cv2.findContours((m > 127).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        conts = []
        for ci, c in enumerate(cs):
            hole = hier[0][ci][3] != -1
            c = cv2.approxPolyDP(c, 0.7, True)[:, 0, :].astype(float)
            if len(c) < 3 or abs(cv2.contourArea(c.astype(np.float32))) < (400 if hole else 20):
                continue                                                  # drop specks and pin holes
            xy = np.stack([c[:, 0] * PX - E, E - c[:, 1] * PX], 1)
            conts.append(np.round(xy, 4).tolist())
        Image.fromarray(h).save(os.path.join(HERE, "data", "tex", f"bump_{k:02d}.png"))
        out["stages"].append({"k": k, "R": TL.R[k], "E": E, "contours": conts, "beads": beads, "new_tips": new,
                              "npts": int(sum(len(c) for c in conts))})
        print(f"stage {k:2d} R {TL.R[k]:.3f} contours {len(conts)} pts {out['stages'][-1]['npts']} beads {len(beads)} "
              f"new tips {len(new)}", flush=True)
        th = Image.fromarray(np.maximum(m // 2, h)).resize((256, 256), Image.LANCZOS)
        thumbs.append(th)
    json.dump(out, open(os.path.join(HERE, "data", "flakes.json"), "w"))
    sheet = Image.new("L", (256 * 5, 256 * 3))
    for i, th in enumerate(thumbs):
        sheet.paste(th, (256 * (i % 5), 256 * (i // 5)))
    os.makedirs(os.path.join(HERE, "scratch"), exist_ok=True)
    sheet.save(os.path.join(HERE, "scratch", "flakes_sheet.png"))


if __name__ == "__main__":
    main()
