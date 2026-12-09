"""Nautilus teaser: Blender (bpy 4.5) scene, per-frame animation and render. No text on screen.

Run with the bpy venv:
  LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib /home/bchao/bulk/envs/bpy45/bin/python scene.py \
      --mode preview|final --times 0,6.2,12 | --frames 0:1230 [--stride 2] [--out DIR] [--device CPU|GPU]
      [--res 480x270] [--samples 12]
Frames go to DIR/f_0000.png (stills: DIR/still_<mode>_<t>.png). Existing frames are skipped (resumable).

The shell is a log spiral r = R(th) = exp(B th) in the x-z plane. Each whorl section is a crescent (an ellipse minus
the previous whorl, which is the same ellipse scaled by 1/3), so the whole shell is self-similar. Chamber 0 is the first
small shell (th < 0, with its own small septa); chamber j = 1..8 runs from TH[j-1] to TH[j], and its aperture radius is
SIZES[j] / 64 (the real schedule). Each chamber is two half-solids (near half v < 0, far half v > 0) so the near half
can lift off for the cut-away.
"""
import argparse
import math
import os
import random
import sys

import bpy
import bmesh  # noqa: E402  (bpy first)
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import timeline as TL  # noqa: E402
from timeline import clamp, ease, ease_out  # noqa: E402

LENS = 60.0
TANV = 18.0 * 9 / 16 / LENS
TANH = 18.0 / LENS
B = TL.B_SPIRAL
TH = TL.TH
TH_MIN = -5 * math.pi
ALPHA_FIX = math.radians(-100)          # world direction of the aperture (from the spiral centre) once the shell settles
GOLD = (1.0, 0.70, 0.40)
AMBER = (1.0, 0.44, 0.13)


def lerp(a, b, x):
    return a + (b - a) * x


def R(th):
    return np.exp(B * np.asarray(th, float))


# ------------------------------------------------------------------ crescent section (normalized, R = 1)
EC, EA, EB = 0.60, 0.40, 0.46            # ellipse centre (radial), radial and lateral semi-axes
K2 = 1.03 / TL.W_WHORL                   # dorsal wall = this ellipse scaled by K2 (a hair above the previous whorl)
TAU = 0.024                              # wall thickness


def _crescent_half(c, a, b, c2, a2, b2, n1=30, n2=10):
    """half section (v >= 0) from the venter (v = 0, outer edge) over the flank to the horn where the ellipse meets the
    dorsal ellipse, then along the dorsal ellipse to its outer point (v = 0). Returns (n1 + n2 - 1, 2) array (u, v)."""
    def f(psi):
        u, v = c + a * math.cos(psi), b * math.sin(psi)
        return ((u - c2) / a2) ** 2 + (v / b2) ** 2 - 1
    lo, hi = 0.0, math.pi
    for _ in range(60):
        m = 0.5 * (lo + hi)
        if f(m) > 0:
            lo = m
        else:
            hi = m
    psi_i = 0.5 * (lo + hi)
    ui, vi = c + a * math.cos(psi_i), b * math.sin(psi_i)
    psi2_i = math.atan2(vi / b2, (ui - c2) / a2)

    def arc(cx, ax, bx, p0, p1, n):
        ps = np.linspace(p0, p1, 400)
        pts = np.stack([cx + ax * np.cos(ps), bx * np.sin(ps)], 1)
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        s = np.linspace(0, d[-1], n)
        return np.stack([np.interp(s, d, pts[:, 0]), np.interp(s, d, pts[:, 1])], 1)
    p1 = arc(c, a, b, 0.0, psi_i, n1)
    p2 = arc(c2, a2, b2, psi2_i, 0.0, n2)
    return np.vstack([p1, p2[1:]])


OUT_P = _crescent_half(EC, EA, EB, EC * K2, EA * K2, EB * K2)
IN_P = _crescent_half(EC, EA - TAU, EB - TAU, EC * K2, EA * K2 + TAU, EB * K2 + TAU)
NP = len(OUT_P)
_d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(OUT_P, axis=0), axis=1))]
QP = _d / _d[-1]                         # 0 at the venter .. 1 at the dorsal mid line
Q_HORN = QP[29]


def stripe_phase(th):
    """stripe phase along the spiral: 1.1 stripes per radian on the first shell, rising to 3.6 at the last aperture
    (coarse first, fine last; also finer relative to the shell size)."""
    th = np.asarray(th, float)
    n0, n1, T = 1.1, 3.6, TH[-1]
    return np.where(th < 0, n0 * th, n0 * th + 0.5 * (n1 - n0) * th ** 2 / T)


def stripe_duty(th):
    th = np.asarray(th, float)
    return 0.50 - 0.20 * np.clip(th / TH[-1], 0, 1)


def to_xyz(th, u, v):
    r = R(th)
    return np.stack([r * u * np.cos(th), r * v, r * u * np.sin(th)], -1)


# ------------------------------------------------------------------ mesh helpers
class Builder:
    """faces are given on 'base' vertex ids; each surface group gets its own vertex copies (hard edges between groups)."""

    def __init__(self):
        self.src, self.faces, self.mat, self.smooth = [], [], [], []
        self._maps = {}

    def face(self, ids, grp, mat, smooth=True):
        mp = self._maps.setdefault(grp, {})
        out = []
        for i in ids:
            if i not in mp:
                mp[i] = len(self.src)
                self.src.append(i)
            out.append(mp[i])
        self.faces.append(out)
        self.mat.append(mat)
        self.smooth.append(smooth)

    def mesh(self, name, base_xyz, uv_fn=None):
        src = np.asarray(self.src)
        self.src = src
        me = bpy.data.meshes.new(name)
        bm = bmesh.new()
        vs = [bm.verts.new(tuple(p)) for p in base_xyz[src]]
        bm.verts.ensure_lookup_table()
        for f, m, s in zip(self.faces, self.mat, self.smooth):
            ff = bm.faces.new([vs[i] for i in f])
            ff.material_index = m
            ff.smooth = s
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(me)
        bm.free()
        for nm in ("UV0", "UV1", "UV2"):
            me.uv_layers.new(name=nm)
        lv = np.zeros(len(me.loops), int)
        me.loops.foreach_get("vertex_index", lv)
        self.loop_v = lv
        return me


class HalfShell:
    """one chamber half (sign = +1 far, -1 near) between th0 and th1 with K rings; geometry can be re-posed per frame."""

    def __init__(self, name, th0, th1, sign, per_rad=30):
        self.th0, self.sign = th0, sign
        self.K = K = max(6, int(math.ceil((th1 - th0) * per_rad)))
        N = NP

        def bid(i, layer, k):            # base vertex id: ring i, layer 0 outer / 1 inner, point k
            return (i * 2 + layer) * N + k
        b = Builder()
        for i in range(K):
            for k in range(N - 1):
                b.face([bid(i, 0, k), bid(i, 0, k + 1), bid(i + 1, 0, k + 1), bid(i + 1, 0, k)], "out", 0)
                b.face([bid(i, 1, k), bid(i + 1, 1, k), bid(i + 1, 1, k + 1), bid(i, 1, k + 1)], "in", 1)
            for k, g in ((0, "rimv"), (N - 1, "rimd")):
                b.face([bid(i, 0, k), bid(i + 1, 0, k), bid(i + 1, 1, k), bid(i, 1, k)], g, 1, False)
        for i, g in ((0, "cap0"), (K, "cap1")):
            for k in range(N - 1):
                b.face([bid(i, 0, k), bid(i, 1, k), bid(i, 1, k + 1), bid(i, 0, k + 1)], g, 1, False)
        self.b = b
        xyz, uvs = self.base(th0, th1)
        self.me = b.mesh(name, xyz)
        self.set_uv(uvs)
        self.obj = bpy.data.objects.new(name, self.me)

    def base(self, th0, th1):
        K, N = self.K, NP
        th = th0 + (th1 - th0) * np.arange(K + 1) / K               # (K+1,)
        u = np.stack([OUT_P[:, 0], IN_P[:, 0]])                     # (2, N)
        v = np.stack([OUT_P[:, 1], IN_P[:, 1]]) * self.sign
        T = np.broadcast_to(th[:, None, None], (K + 1, 2, N))
        xyz = to_xyz(T, np.broadcast_to(u, T.shape), np.broadcast_to(v, T.shape)).reshape(-1, 3)
        Q = np.broadcast_to(QP[None, None, :], T.shape).reshape(-1)
        Tf = T.reshape(-1)
        ph = stripe_phase(Tf) + 0.55 * (Q_HORN - np.minimum(Q, Q_HORN)) ** 1.6 * 2.0
        s = (Tf - th0) / max(1e-6, th1 - th0)
        uvs = (np.stack([ph, Q], 1), np.stack([s, Tf - th0], 1), np.stack([stripe_duty(Tf), Tf], 1))
        return xyz, uvs

    def set_uv(self, uvs):
        lv = self.b.loop_v
        src = self.b.src
        for nm, arr in zip(("UV0", "UV1", "UV2"), uvs):
            a = arr[src][lv]
            self.me.uv_layers[nm].data.foreach_set("uv", a.astype(np.float32).ravel())

    def pose(self, th1):
        xyz, uvs = self.base(self.th0, th1)
        self.me.vertices.foreach_set("co", xyz[self.b.src].astype(np.float32).ravel())
        self.set_uv(uvs)
        self.me.update()


def septum_mesh(name, ths, sign, dish=0.20, thick=0.030, M=6):
    """dished septa (concave toward the aperture) at spiral angles ths, as thin solids, half sign."""
    N = NP
    C = np.array([0.62, 0.0])
    r = np.linspace(0.0, 1.0, M + 1)[1:]                                # rings, outer ring touches the inner wall
    b = Builder()
    per = 2 * (M * N + 1)

    def bid(s, layer, m, k):                                            # m = -1 -> centre point
        if m < 0:
            return s * per + layer * (M * N + 1)
        return s * per + layer * (M * N + 1) + 1 + m * N + k
    pts = []
    for s_, th_s in enumerate(ths):
        for layer in (0, 1):
            dth = -dish + (thick if layer else 0.0)
            pts.append(to_xyz(th_s + dth * 1.0, C[0], 0.0)[None])
            for m in range(M):
                uv = C + (IN_P - C) * r[m]
                d = -dish * (1 - r[m] ** 2) + (thick if layer else 0.0)
                pts.append(to_xyz(th_s + d, uv[:, 0], uv[:, 1] * sign))
        for layer, g in ((0, "a"), (1, "b")):
            for k in range(N - 1):
                ids = [bid(s_, layer, -1, 0), bid(s_, layer, 0, k), bid(s_, layer, 0, k + 1)]
                b.face(ids if layer == 0 else ids[::-1], (s_, g), 0)
                for m in range(M - 1):
                    ids = [bid(s_, layer, m, k), bid(s_, layer, m + 1, k), bid(s_, layer, m + 1, k + 1),
                           bid(s_, layer, m, k + 1)]
                    b.face(ids if layer == 0 else ids[::-1], (s_, g), 0)
        for k in (0, N - 1):                                            # cut rims along the two spokes on v = 0
            ids = [bid(s_, 0, -1, 0), bid(s_, 1, -1, 0), bid(s_, 1, 0, k), bid(s_, 0, 0, k)]
            b.face(ids, (s_, "rim", k), 0, False)
            for m in range(M - 1):
                b.face([bid(s_, 0, m, k), bid(s_, 1, m, k), bid(s_, 1, m + 1, k), bid(s_, 0, m + 1, k)],
                       (s_, "rim", k), 0, False)
        for k in range(N - 1):
            b.face([bid(s_, 0, M - 1, k), bid(s_, 0, M - 1, k + 1), bid(s_, 1, M - 1, k + 1), bid(s_, 1, M - 1, k)],
                   (s_, "edge"), 0, False)
    xyz = np.vstack(pts)
    me = b.mesh(name, xyz)
    return me


def tube_mesh(name, pts, r0, r1, nseg=14):
    """tapered tube along polyline pts (n, 3) with a round tip; base open (hidden inside the body)."""
    pts = np.asarray(pts, float)
    n = len(pts)
    bm = bmesh.new()
    rings = []
    tang = np.gradient(pts, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    ref = np.array([0.0, 0.0, 1.0])
    for i in range(n):
        t = tang[i]
        a = np.cross(t, ref)
        if np.linalg.norm(a) < 1e-3:
            a = np.cross(t, [0, 1, 0])
        a /= np.linalg.norm(a)
        c = np.cross(t, a)
        rr = lerp(r0, r1, i / (n - 1))
        rings.append([bm.verts.new(tuple(pts[i] + rr * (math.cos(2 * math.pi * s / nseg) * a +
                                                        math.sin(2 * math.pi * s / nseg) * c))) for s in range(nseg)])
    for i in range(n - 1):
        for s in range(nseg):
            s2 = (s + 1) % nseg
            bm.faces.new((rings[i][s], rings[i][s2], rings[i + 1][s2], rings[i + 1][s]))
    # hemispherical tip
    t, prev = tang[-1], rings[-1]
    a = np.cross(t, ref)
    a /= np.linalg.norm(a)
    c = np.cross(t, a)
    for k in range(1, 4):
        ang = math.pi / 2 * k / 4
        ring = [bm.verts.new(tuple(pts[-1] + r1 * math.sin(ang) * t + r1 * math.cos(ang) *
                                   (math.cos(2 * math.pi * s / nseg) * a + math.sin(2 * math.pi * s / nseg) * c)))
                for s in range(nseg)]
        for s in range(nseg):
            s2 = (s + 1) % nseg
            bm.faces.new((prev[s], prev[s2], ring[s2], ring[s]))
        prev = ring
    tip = bm.verts.new(tuple(pts[-1] + r1 * t))
    for s in range(nseg):
        bm.faces.new((prev[s], prev[(s + 1) % nseg], tip))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return me


def sphere_mesh(name, seg=48, rings=24):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=rings, radius=1.0)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return me


# ------------------------------------------------------------------ materials
def node(nt, kind, **kw):
    n = nt.nodes.new(kind)
    for k, v in kw.items():
        setattr(n, k, v)
    return n


def math_(nt, op, a=None, b=None, clamp_=False):
    n = node(nt, "ShaderNodeMath", operation=op)
    n.use_clamp = clamp_
    for i, x in enumerate((a, b)):
        if x is None:
            continue
        if isinstance(x, (int, float)):
            n.inputs[i].default_value = x
        else:
            nt.links.new(x, n.inputs[i])
    return n.outputs[0]


def smooth(nt, x, e0, e1):
    """smoothstep(e0, e1, x) (e0 > e1 gives the falling version)."""
    mr = node(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    mr.inputs["From Min"].default_value = e0
    mr.inputs["From Max"].default_value = e1
    if not isinstance(x, (int, float)):
        nt.links.new(x, mr.inputs["Value"])
    return mr


def uvsplit(nt, name):
    a = node(nt, "ShaderNodeUVMap")
    a.uv_map = name
    s = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(a.outputs["UV"], s.inputs[0])
    return s.outputs["X"], s.outputs["Y"]


def objchan(nt):
    oi = node(nt, "ShaderNodeObjectInfo")
    s = node(nt, "ShaderNodeSeparateColor")
    nt.links.new(oi.outputs["Color"], s.inputs[0])
    return s.outputs[0], s.outputs[1], s.outputs[2], oi.outputs["Alpha"]


def mat_shell_outer():
    """cream shell with rust tiger stripes (phase in UV0.x, section position in UV0.y, duty in UV2.x), glossy coat,
    a glowing suture line at the chamber start (object colour R = strength, G = sweep front)."""
    m = bpy.data.materials.new("shell_out")
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    ph, q = uvsplit(nt, "UV0")
    s, dth = uvsplit(nt, "UV1")
    duty, _ = uvsplit(nt, "UV2")
    cR, cG, cB, cA = objchan(nt)
    noi = node(nt, "ShaderNodeTexNoise")
    noi.inputs["Scale"].default_value = 3.0
    noi.inputs["Detail"].default_value = 4.0
    tc = node(nt, "ShaderNodeTexCoord")
    sc = node(nt, "ShaderNodeVectorMath", operation="SCALE")
    nt.links.new(tc.outputs["UV"], sc.inputs[0])
    sc.inputs["Scale"].default_value = 1.0
    uv0 = node(nt, "ShaderNodeUVMap")
    uv0.uv_map = "UV0"
    nt.links.new(uv0.outputs["UV"], noi.inputs["Vector"])
    wob = math_(nt, "MULTIPLY", math_(nt, "SUBTRACT", noi.outputs["Fac"], 0.5), 0.22)
    fr = math_(nt, "FRACT", math_(nt, "ADD", ph, wob))
    st = smooth(nt, math_(nt, "SUBTRACT", fr, duty), 0.035, -0.035)     # 1 inside the stripe
    st.inputs["Value"].default_value = 0
    mask = smooth(nt, q, 0.07, 0.30)
    mask2 = smooth(nt, q, Q_HORN + 0.02, Q_HORN - 0.06)
    mm = math_(nt, "MULTIPLY", math_(nt, "MULTIPLY", st.outputs[0], mask.outputs[0]), mask2.outputs[0])
    # stripes a bit fainter toward the venter
    mix = node(nt, "ShaderNodeMix", data_type="RGBA")
    mix.inputs["A"].default_value = (0.86, 0.74, 0.58, 1)
    mix.inputs["B"].default_value = (0.42, 0.13, 0.05, 1)
    nt.links.new(mm, mix.inputs["Factor"])
    # gentle darker tone near the umbilicus seam
    nt.links.new(mix.outputs["Result"], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.36
    p.inputs["Coat Weight"].default_value = 0.7
    p.inputs["Coat Roughness"].default_value = 0.06
    p.inputs["Specular IOR Level"].default_value = 0.5
    p.inputs["Sheen Weight"].default_value = 0.15
    # suture glow: a line at the chamber start, sweeping from the umbilicus to the venter
    line = smooth(nt, dth, 0.0, 0.055)
    line.inputs["To Min"].default_value = 1.0
    line.inputs["To Max"].default_value = 0.0
    front = math_(nt, "MULTIPLY", math_(nt, "SUBTRACT", 1.0, cG), Q_HORN)
    fm = smooth(nt, math_(nt, "SUBTRACT", q, front), -0.10, 0.0)
    g = math_(nt, "MULTIPLY", math_(nt, "MULTIPLY", line.outputs[0], fm.outputs[0]), math_(nt, "MULTIPLY", cR, 22.0))
    p.inputs["Emission Color"].default_value = (*AMBER, 1)
    nt.links.new(g, p.inputs["Emission Strength"])
    nt.links.new(cA, p.inputs["Alpha"])
    return m


def mat_nacre(name, septum=False):
    """pearly inside: thin-film iridescence, a faint warm glow (base value node 'base'), plus the chamber light
    (object colour B = strength, G = sweep front along the chamber, UV1.x = position in the chamber)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (0.90, 0.84, 0.80, 1)
    p.inputs["Metallic"].default_value = 0.25
    p.inputs["Roughness"].default_value = 0.20
    p.inputs["Thin Film Thickness"].default_value = 420.0
    p.inputs["Thin Film IOR"].default_value = 1.45
    p.inputs["Coat Weight"].default_value = 0.4
    s, _ = uvsplit(nt, "UV1")
    cR, cG, cB, cA = objchan(nt)
    sw = smooth(nt, math_(nt, "SUBTRACT", s, cG), 0.02, -0.12)
    base = node(nt, "ShaderNodeValue")
    base.name = "base"
    base.outputs[0].default_value = 0.10
    if septum:                               # the septa glow evenly: bright curved lines in the cut-away
        prof = 1.0
        gain = 4.0
    else:                                    # brighter toward the chamber's front septum, so each chamber reads
        prof = math_(nt, "ADD", 0.10, math_(nt, "MULTIPLY", math_(nt, "POWER", s, 2.5), 0.90))
        gain = 2.6
    lit = math_(nt, "MULTIPLY", math_(nt, "MULTIPLY", cB, gain), sw.outputs[0])
    lit = math_(nt, "MULTIPLY", lit, prof)
    g = math_(nt, "ADD", base.outputs[0], lit)
    p.inputs["Emission Color"].default_value = (*AMBER, 1)
    nt.links.new(g, p.inputs["Emission Strength"])
    nt.links.new(cA, p.inputs["Alpha"])
    return m


def mat_plain(name, rgb, rough, coat=0.0, sheen=0.0, sss=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*rgb, 1)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Coat Weight"].default_value = coat
    p.inputs["Coat Roughness"].default_value = 0.08
    p.inputs["Sheen Weight"].default_value = sheen
    if sss:
        p.inputs["Subsurface Weight"].default_value = sss
        p.inputs["Subsurface Radius"].default_value = (0.4, 0.2, 0.15)
        p.inputs["Subsurface Scale"].default_value = 0.02
    return m


def mat_skin_glow(name, rgb, rough, spots=None):
    """animal skin: base colour (optional cream spots from a Voronoi pattern), a faint warm glow (value 'glow')."""
    m = mat_plain(name, rgb, rough, coat=0.25, sheen=0.4)
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    if spots:
        tc = node(nt, "ShaderNodeTexCoord")
        vo = node(nt, "ShaderNodeTexVoronoi")
        vo.feature = "F1"
        vo.inputs["Scale"].default_value = spots
        nt.links.new(tc.outputs["Object"], vo.inputs["Vector"])
        mr = smooth(nt, vo.outputs["Distance"], 0.16, 0.26)
        mix = node(nt, "ShaderNodeMix", data_type="RGBA")
        mix.inputs["A"].default_value = (0.92, 0.80, 0.66, 1)
        mix.inputs["B"].default_value = (*rgb, 1)
        nt.links.new(mr.outputs[0], mix.inputs["Factor"])
        nt.links.new(mix.outputs["Result"], p.inputs["Base Color"])
    gv = node(nt, "ShaderNodeValue")
    gv.name = "glow"
    gv.outputs[0].default_value = 0.0
    p.inputs["Emission Color"].default_value = (*GOLD, 1)
    nt.links.new(gv.outputs[0], p.inputs["Emission Strength"])
    return m


def mat_eye():
    """big soft eye: looks along its local -Y. Dark pupil, warm amber iris ring, cream rim; very glossy."""
    m = bpy.data.materials.new("eye")
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    tc = node(nt, "ShaderNodeTexCoord")
    sp = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sp.inputs[0])
    d = math_(nt, "MULTIPLY", sp.outputs["Y"], -1.0)
    ramp = node(nt, "ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.interpolation = "EASE"
    cr.elements[0].position = 0.0
    cr.elements[0].color = (0.80, 0.68, 0.56, 1)
    cr.elements[1].position = 0.40
    cr.elements[1].color = (0.36, 0.17, 0.06, 1)
    e = cr.elements.new(0.62)
    e.color = (0.55, 0.30, 0.09, 1)
    e = cr.elements.new(0.76)
    e.color = (0.015, 0.010, 0.012, 1)
    e = cr.elements.new(1.0)
    e.color = (0.005, 0.004, 0.006, 1)
    nt.links.new(d, ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.18
    p.inputs["Coat Weight"].default_value = 1.0
    p.inputs["Coat Roughness"].default_value = 0.02
    return m


def mat_emit(name, rgb, strength):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    em = node(nt, "ShaderNodeEmission")
    em.inputs["Color"].default_value = (*rgb, 1)
    em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    return m


def mat_glow(name, edge0, edge1, gauss=False):
    """additive soft disc on a 2x2 plane: emission = obj colour rgb * obj alpha * falloff(radius), plus transparent."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    out = nt.nodes["Material Output"]
    tc = node(nt, "ShaderNodeTexCoord")
    ln = node(nt, "ShaderNodeVectorMath", operation="LENGTH")
    nt.links.new(tc.outputs["Object"], ln.inputs[0])
    mr = smooth(nt, ln.outputs["Value"], edge0, edge1)
    mr.inputs["To Min"].default_value = 1.0
    mr.inputs["To Max"].default_value = 0.0
    fall = mr.outputs["Result"]
    if gauss:
        fall = math_(nt, "POWER", fall, 2.2)
    oi = node(nt, "ShaderNodeObjectInfo")
    mul = math_(nt, "MULTIPLY", oi.outputs["Alpha"], fall)
    em = node(nt, "ShaderNodeEmission")
    nt.links.new(oi.outputs["Color"], em.inputs["Color"])
    nt.links.new(mul, em.inputs["Strength"])
    tr = node(nt, "ShaderNodeBsdfTransparent")
    add = node(nt, "ShaderNodeAddShader")
    nt.links.new(tr.outputs[0], add.inputs[0])
    nt.links.new(em.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], out.inputs["Surface"])
    return m


def mat_ray():
    """god ray on a 2x2 plane: soft across x, bright at the top (y = 1), fading down; obj colour * alpha."""
    m = bpy.data.materials.new("ray")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    out = nt.nodes["Material Output"]
    tc = node(nt, "ShaderNodeTexCoord")
    sp = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sp.inputs[0])
    ax = math_(nt, "ABSOLUTE", sp.outputs["X"])
    across = smooth(nt, ax, 0.0, 1.0)
    across.inputs["To Min"].default_value = 1.0
    across.inputs["To Max"].default_value = 0.0
    along = smooth(nt, sp.outputs["Y"], -1.0, 0.9)
    top = smooth(nt, sp.outputs["Y"], 1.0, 0.85)
    f = math_(nt, "MULTIPLY", math_(nt, "MULTIPLY", math_(nt, "POWER", across.outputs[0], 1.6), along.outputs[0]),
              top.outputs[0])
    oi = node(nt, "ShaderNodeObjectInfo")
    mul = math_(nt, "MULTIPLY", oi.outputs["Alpha"], f)
    em = node(nt, "ShaderNodeEmission")
    nt.links.new(oi.outputs["Color"], em.inputs["Color"])
    nt.links.new(mul, em.inputs["Strength"])
    tr = node(nt, "ShaderNodeBsdfTransparent")
    add = node(nt, "ShaderNodeAddShader")
    nt.links.new(tr.outputs[0], add.inputs[0])
    nt.links.new(em.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], out.inputs["Surface"])
    return m


def mat_bubble():
    """air bubble without refraction: transparent, a bright rim (layer weight) and a small top highlight."""
    m = bpy.data.materials.new("bubble")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    out = nt.nodes["Material Output"]
    lw = node(nt, "ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.35
    rim = math_(nt, "POWER", lw.outputs["Facing"], 2.5)
    oi = node(nt, "ShaderNodeObjectInfo")
    em = node(nt, "ShaderNodeEmission")
    em.inputs["Color"].default_value = (0.75, 0.92, 1.0, 1)
    nt.links.new(math_(nt, "MULTIPLY", math_(nt, "MULTIPLY", rim, 2.2), oi.outputs["Alpha"]), em.inputs["Strength"])
    gl = node(nt, "ShaderNodeBsdfGlossy")
    gl.inputs["Roughness"].default_value = 0.05
    tr = node(nt, "ShaderNodeBsdfTransparent")
    mixs = node(nt, "ShaderNodeMixShader")
    mixs.inputs["Fac"].default_value = 0.12
    nt.links.new(tr.outputs[0], mixs.inputs[1])
    nt.links.new(gl.outputs[0], mixs.inputs[2])
    add = node(nt, "ShaderNodeAddShader")
    nt.links.new(mixs.outputs[0], add.inputs[0])
    nt.links.new(em.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], out.inputs["Surface"])
    return m


# ------------------------------------------------------------------ shell bbox at stage scale 1 (aperture at ALPHA_FIX)
def shell_bbox():
    th = np.linspace(-2 * math.pi, 0, 600)
    pts = to_xyz(th[:, None], OUT_P[None, :, 0], 0 * OUT_P[None, :, 1]).reshape(-1, 3)
    b = 0.0 - ALPHA_FIX                       # rotate the aperture (th = 0) to ALPHA_FIX
    x = pts[:, 0] * math.cos(b) + pts[:, 2] * math.sin(b)
    z = -pts[:, 0] * math.sin(b) + pts[:, 2] * math.cos(b)
    ap = np.array([math.cos(ALPHA_FIX), math.sin(ALPHA_FIX)]) * 0.62
    fw = np.array([-math.sin(ALPHA_FIX), math.cos(ALPHA_FIX)])
    tip = ap + 0.45 * fw                      # the tentacles
    x = np.r_[x, tip[0]]
    z = np.r_[z, tip[1]]
    return (0.5 * (x.min() + x.max()), 0.5 * (z.min() + z.max())), (x.max() - x.min(), z.max() - z.min())


BB_C, BB_S = shell_bbox()


# ------------------------------------------------------------------ scene
def build():
    sc = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    col = sc.collection

    def add(o, parent=None):
        col.objects.link(o)
        if parent is not None:
            o.parent = parent
        return o
    root = add(bpy.data.objects.new("root", None))
    spin = add(bpy.data.objects.new("spin", None), root)
    near = add(bpy.data.objects.new("near", None), spin)            # carries the near halves for the lift-off

    m_out = mat_shell_outer()
    m_in = mat_nacre("nacre")
    m_sep = mat_nacre("septum", septum=True)
    segs = []
    bounds = [TH_MIN] + TH                                           # chamber k spans bounds[k] .. bounds[k+1]
    for k in range(TL.G + 1):
        pair = {}
        for sign, nm in ((1, "far"), (-1, "near")):
            hs = HalfShell(f"ch{k}_{nm}", bounds[k], bounds[k + 1], sign, per_rad=26 if k == 0 else 34)
            hs.me.materials.append(m_out)
            hs.me.materials.append(m_in)
            add(hs.obj, spin if sign > 0 else near)
            hs.obj.color = (0, 0, 0, 1)
            pair[nm] = hs
        segs.append(pair)
    # septa: inner small ones (chamber 0) and one at the start of each later chamber
    d_in = 2 * math.pi / 11
    inner = [-d_in * k for k in range(1, int(-TH_MIN / d_in))]
    sept_in, sept = {}, []
    for sign, nm in ((1, "far"), (-1, "near")):
        me = septum_mesh(f"sep_in_{nm}", inner, sign)
        me.materials.append(m_sep)
        o = add(bpy.data.objects.new(f"sep_in_{nm}", me), spin if sign > 0 else near)
        o.color = (0, 0, 0, 1)
        sept_in[nm] = o
    for j in range(TL.G):                                             # septum j sits at TH[j], closes chamber j
        pair = {}
        for sign, nm in ((1, "far"), (-1, "near")):
            me = septum_mesh(f"sep{j}_{nm}", [TH[j]], sign)
            me.materials.append(m_sep)
            o = add(bpy.data.objects.new(f"sep{j}_{nm}", me), spin if sign > 0 else near)
            o.color = (0, 0, 0, 1)
            pair[nm] = o
        sept.append(pair)

    # ---- the animal (local: +X out of the aperture, +Z dorsal, Y lateral; unit = aperture radius)
    ani = add(bpy.data.objects.new("animal", None), spin)
    sph = sphere_mesh("sph")
    m_skin = mat_skin_glow("skin", (0.86, 0.60, 0.46), 0.45)
    m_hood = mat_skin_glow("hood", (0.55, 0.22, 0.09), 0.5, spots=7.0)
    m_tent = mat_skin_glow("tent", (0.93, 0.74, 0.62), 0.42)
    m_eye = mat_eye()
    m_cl = mat_emit("catch", (1.0, 0.97, 0.92), 18.0)

    def blob(nm, me, mat, loc, scl, rot=(0, 0, 0), parent=ani):
        o = bpy.data.objects.new(nm, me if len(me.materials) else me)
        o.data = me.copy()
        o.data.materials.append(mat)
        add(o, parent)
        o.location, o.scale, o.rotation_euler = loc, scl, rot
        return o
    blob("body", sph, m_skin, (-0.10, 0.0, -0.06), (0.30, 0.37, 0.27))
    blob("hood", sph, m_hood, (0.02, 0.0, 0.13), (0.26, 0.31, 0.13), (0, math.radians(-12), 0))
    eyes = []
    for side in (-1, 1):
        e = blob(f"eye{side}", sph, m_eye, (0.07, 0.30 * side, 0.02), (0.115, 0.115, 0.115),
                 (0, 0, math.radians(28 if side < 0 else 180 - 28)))
        cl = blob(f"catch{side}", sph, m_cl, (0.0, -1.02, 0.0), (0.20, 0.20, 0.20), parent=e)
        cl.location = (0.35 * -side, -0.90, 0.38)
        cl.visible_shadow = False
        eyes.append((e, cl))
    tents = []
    rnd = random.Random(5)
    n_t = 11
    for k in range(n_t):
        phi = math.radians(lerp(-160, -20, k / (n_t - 1)))
        base = np.array([0.10, 0.22 * math.cos(phi), -0.06 + 0.17 * math.sin(phi)])
        out = np.array([0.0, math.cos(phi), math.sin(phi)])
        Ln = rnd.uniform(0.26, 0.40) * (1.0 - 0.25 * abs(math.cos(phi)))
        pts = []
        curl = rnd.uniform(-0.6, 0.6)
        for i in range(10):
            s = i / 9
            p = (np.array([1.0, 0, 0]) * (0.95 * s) + out * (0.55 * s + 0.25 * s * s)) * Ln
            p[2] -= 0.45 * Ln * s * s
            p[1] += curl * 0.18 * Ln * s ** 2.5
            pts.append(p)
        me = tube_mesh(f"tent{k}", pts, 0.034, 0.020)
        me.materials.append(m_tent)
        o = add(bpy.data.objects.new(f"tent{k}", me), ani)
        o.location = tuple(base)
        tents.append({"o": o, "ph": rnd.uniform(0, 6.28), "w": rnd.uniform(0.7, 1.2), "phi": phi})

    # ---- lights and background (children of the rig: it follows the camera target, scales with size, faces the cam)
    rig = add(bpy.data.objects.new("rig", None))

    def area(name, loc, rot, size, color, energy):
        ld = bpy.data.lights.new(name, "AREA")
        ld.size = size
        ld.color = color
        ld.energy = energy
        ld.shape = "DISK"
        o = add(bpy.data.objects.new(name, ld), rig)
        o.location = loc
        o.rotation_euler = rot
        return o
    lights = {
        "key": (area("key", (2.4, -3.0, 2.8), (math.radians(50), 0, math.radians(38)), 2.4, (1.0, 0.82, 0.62), 230), 230),
        "top": (area("top", (-0.6, 0.6, 4.2), (0, 0, 0), 3.0, (0.55, 0.78, 1.0), 150), 150),
        "rim": (area("rim", (-2.6, 2.8, 1.6), (math.radians(-62), 0, math.radians(-140)), 1.4, (0.45, 0.80, 1.0), 380), 380),
        "fill": (area("fill", (-2.6, -2.8, -1.2), (math.radians(110), 0, math.radians(-45)), 3.0, (0.30, 0.45, 0.75), 45), 45),
    }
    m_bokeh = mat_glow("bokeh", 0.72, 1.0)
    m_soft = mat_glow("soft", 0.0, 1.0, gauss=True)
    m_ray = mat_ray()
    bpy.ops.mesh.primitive_plane_add(size=2)
    disc = bpy.context.object.data
    bpy.data.objects.remove(bpy.context.object, do_unlink=True)

    def plane(nm, mat, parent=rig):
        me = disc.copy()
        me.materials.append(mat)
        o = add(bpy.data.objects.new(nm, me), parent)
        o.visible_shadow = False
        o.visible_diffuse = False
        o.visible_glossy = False
        return o
    halo = plane("halo", m_soft)
    halo.location = (0.6, 9.0, 2.4)
    halo.rotation_euler = (math.radians(90), 0, 0)
    halo.scale = (13, 9, 1)
    halo.color = (0.05, 0.22, 0.42, 0.55)
    halo2 = plane("halo2", m_soft)
    halo2.location = (-0.3, 7.0, 0.4)
    halo2.rotation_euler = (math.radians(90), 0, 0)
    halo2.scale = (4.2, 3.4, 1)
    halo2.color = (0.10, 0.36, 0.55, 0.30)
    glow = plane("apglow", m_soft, ani)                               # warm glow at the aperture (pulses)
    glow.location = (0.25, 0.0, -0.05)
    glow.scale = (0.9, 0.9, 1)
    glow.color = (1.0, 0.62, 0.32, 0.0)
    glow.visible_camera = True
    rays = []
    rr = random.Random(3)
    for k in range(6):
        o = plane(f"ray{k}", m_ray)
        rays.append({"o": o, "x": rr.uniform(-5.5, 3.5), "y": rr.uniform(5.0, 8.5), "w": rr.uniform(0.25, 0.7),
                     "a": rr.uniform(0.18, 0.40), "ph": rr.uniform(0, 6.28), "tilt": rr.uniform(14, 22)})
    rnd = random.Random(7)
    bokeh = []
    for k in range(20):
        o = plane(f"bokeh{k}", m_bokeh)
        warm = k % 6 == 0
        bokeh.append({"o": o, "p": (rnd.uniform(-8.0, 8.0), rnd.uniform(5.5, 12.0), rnd.uniform(-3.5, 4.5)),
                      "r": rnd.uniform(0.10, 0.30), "ph": rnd.uniform(0, 6.28), "w": rnd.uniform(0.3, 1.0),
                      "c": (1.0, 0.62, 0.30) if warm else rnd.choice([(0.45, 0.75, 1.0), (0.55, 0.85, 0.95),
                                                                       (0.35, 0.60, 1.0)]),
                      "k": rnd.uniform(0.12, 0.38) * (1.2 if warm else 1.0)})
    dust = []
    for k in range(170):
        L = (1.0, 2.0, 4.2)[k % 3]                                      # marine snow, fixed in the world
        o = add(bpy.data.objects.new(f"dust{k}", disc.copy()))
        o.data.materials.append(m_soft)
        o.visible_shadow = False
        o.visible_diffuse = False
        o.visible_glossy = False
        dust.append({"o": o, "L": L, "p": (rnd.uniform(-3.0, 3.0) * L, rnd.uniform(-1.5, 3.5) * L,
                                           rnd.uniform(-2.4, 1.6) * L),
                     "r": rnd.uniform(0.008, 0.020) * L ** 0.85, "ph": rnd.uniform(0, 6.28),
                     "v": rnd.uniform(0.03, 0.07)})
    m_bub = mat_bubble()
    bub_me = sphere_mesh("bub", 24, 12)
    bub_me.materials.append(m_bub)
    bubbles = []
    for k in range(18):
        o = add(bpy.data.objects.new(f"bub{k}", bub_me))
        o.visible_shadow = False
        bubbles.append({"o": o, "dx": rnd.uniform(-0.25, 0.25), "dy": rnd.uniform(-0.3, 0.3),
                        "r": rnd.uniform(0.025, 0.055), "v": rnd.uniform(0.9, 1.4), "ph": rnd.uniform(0, 6.28),
                        "d": rnd.uniform(0.0, 0.25)})

    cd = bpy.data.cameras.new("cam")
    cd.lens = LENS
    cd.sensor_width = 36
    cd.sensor_fit = "HORIZONTAL"
    cd.dof.use_dof = True
    cd.clip_start = 0.05
    cd.clip_end = 2000
    cam = add(bpy.data.objects.new("cam", cd))
    sc.camera = cam
    aim = add(bpy.data.objects.new("aim", None))
    c = cam.constraints.new("TRACK_TO")
    c.target = aim
    c.track_axis = "TRACK_NEGATIVE_Z"
    c.up_axis = "UP_Y"
    for b in bokeh + dust + [{"o": glow}]:
        cr = b["o"].constraints.new("COPY_ROTATION")
        cr.target = cam

    w = sc.world or bpy.data.worlds.new("world")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.004, 0.014, 0.032, 1)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
    return {"root": root, "spin": spin, "near": near, "segs": segs, "sept_in": sept_in, "sept": sept, "ani": ani,
            "eyes": eyes, "tents": tents, "rig": rig, "lights": lights, "halo": [(halo, 0.55), (halo2, 0.30)],
            "apglow": glow, "rays": rays, "bokeh": bokeh, "dust": dust, "bubbles": bubbles, "cam": cam, "aim": aim,
            "mats": {"nacre": m_in, "septum": m_sep, "skin": m_skin, "hood": m_hood, "tent": m_tent}}


# ------------------------------------------------------------------ animation state
CAM_TAU = 0.45
SPIN_LAG = 0.42


def r_display(t):
    """aperture radius the camera frames: it follows each growth with a lag."""
    h = TL.R_AP[0]
    for j in range(TL.G):
        if t > TL.T_LAND[j]:
            h += (TL.R_AP[j + 1] - TL.R_AP[j]) * (1 - math.exp(-(t - TL.T_LAND[j]) / CAM_TAU))
    return h


def theta_spin(t):
    """the shell rolls so the aperture comes back to ALPHA_FIX, a little after each growth (the animal first moves
    forward on screen, then the shell settles)."""
    th = 0.0
    for j in range(TL.G):
        th += (TH[j + 1] - TH[j]) * ease((t - TL.T_GROW[j]) / (TL.G_DUR + SPIN_LAG))
    return th


def bob(t):
    return 0.05 * math.sin(2 * math.pi * t / 4.0)


def pulse(t, t0, rise=0.06, decay=0.45):
    u = t - t0
    if u < 0:
        return 0.0
    return min(1.0, u / rise) * math.exp(-max(0.0, u - rise) / decay)


def camera_pose(t):
    """(target xyz, distance, azimuth deg, elevation deg, fstop, rig size)."""
    h = r_display(t)
    if t < TL.T_LAND[0]:
        x = ease(t / 6.0)
        f, az, el = lerp(0.45, 0.46, x), lerp(30, 24, x), lerp(6, 5, x)
    elif t < TL.T_C0:
        x = (t - TL.T_LAND[0]) / (TL.T_C0 - TL.T_LAND[0])
        f, az, el = lerp(0.46, 0.49, x), lerp(24, 18, ease(x)), 5
    elif t < TL.T_CUT0:
        x = ease((t - TL.T_C0) / (TL.T_CUT0 - TL.T_C0))
        f, az, el = lerp(0.49, 0.52, x), lerp(18, -14, x), lerp(5, 3, x)
    else:
        x = ease((t - TL.T_CUT0) / (TL.T_SIDE - TL.T_CUT0))
        f, az, el = lerp(0.52, 0.60, x), lerp(-14, 0, x), lerp(3, 1, x)
        push = 0.03 * ease((t - TL.T_SIDE) / (TL.DUR - TL.T_SIDE))
        f += push
    tgt = (BB_C[0] * h, 0.0, BB_C[1] * h + bob(t) * h)
    need = max(BB_S[1], BB_S[0] * 9 / 16) * h
    d = need / (f * 2 * TANV)
    fstop = 1.3 + 2.2 * ease((t - TL.T_CUT0) / 2.0)
    return tgt, d, az, el, fstop, h


def tent_pose(td, t, j_land):
    """small sway; a flutter after each landing."""
    a = 0.10 * math.sin(td["w"] * 2 * math.pi * t / 2.2 + td["ph"])
    b = 0.08 * math.sin(td["w"] * 2 * math.pi * t / 3.1 + 2 * td["ph"])
    for tl in TL.T_LAND:
        u = t - tl
        if 0 <= u < 0.6:
            a += 0.22 * math.sin(math.pi * u / 0.3) * (1 - u / 0.6)
    u = t - TL.T_END
    if 0 <= u < 1.0:
        a += 0.25 * math.sin(math.pi * u / 0.35) * (1 - u)
    return (b, -a * 0.6, a * math.sin(td["phi"]))


def blink_amount(t):
    for tb in (TL.T_BLINK0, TL.T_BLINK1, TL.T_END + 0.75):
        u = (t - tb) / 0.22
        if 0 <= u < 1:
            return math.sin(math.pi * u)
    return 0.0


def apply(S, t):
    j, p = TL.grow_progress(t)
    th_a = TL.aperture_theta(t)
    r_a = float(R(th_a))
    # chambers: visible up to the current one; the growing one is re-posed
    for k, pair in enumerate(S["segs"]):
        vis = k < j or (k == j and (j == 0 or p > 0.005))
        for nm, hs in pair.items():
            hs.obj.hide_render = not vis
            if vis and k == j and k > 0:
                th1 = TH[k - 1] + max(p, 0.02) * (TH[k] - TH[k - 1])
                key = round(th1, 5)
                if getattr(hs, "_posed", None) != key:
                    hs.pose(th1)
                    hs._posed = key
    for jj, pair in enumerate(S["sept"]):
        # septum jj closes chamber jj once chamber jj+1 has grown over half way
        on = j > jj + 1 or (j == jj + 1 and p > 0.6)
        for o in pair.values():
            o.hide_render = not on
    # suture pulse (R, G) on the outer surface of each newly landed chamber; chamber light (B, G) in the ladder
    for k, pair in enumerate(S["segs"]):
        R_, G_, B_ = 0.0, 0.0, 0.0
        if 1 <= k <= TL.G:
            tl = TL.T_LAND[k - 1]
            R_ = 0.0 if t < tl else math.exp(-(t - tl) / 0.40) * min(1.0, (t - tl) / 0.05)
            G_ = ease((t - tl) / 0.30)
        tk = TL.T_LIGHT[k]
        if t >= tk - 0.02:
            last = k == TL.G
            rise = 0.42 if k == 0 else 0.25
            u = (t - tk) / rise
            B_ = (0.60 + (1.0 if last else 0.6) * math.exp(-max(0.0, t - tk - rise) / 0.5)) * ease(u / 0.6)
            if t >= TL.T_END:
                B_ *= 1.0 + 0.35 * math.exp(-(t - TL.T_END) / 0.8)       # all chambers swell with the strum
            G_ = 1.15 * ease_out(u)
            R_ = 0.0
        for nm, hs in pair.items():
            hs.obj.color = (R_, G_, B_, hs.obj.color[3])
        if k >= 1:
            sp = S["sept"][k - 1]
            for o in sp.values():
                o.color = (0, 1.2, B_ * 0.8, o.color[3])
        else:
            for o in S["sept_in"].values():
                o.color = (0, 1.2, B_ * 0.8, o.color[3])
    # the near half lifts off and fades for the cut-away
    x = ease((t - TL.T_CUT0) / (TL.T_CUT1 - TL.T_CUT0))
    a_near = 1.0 - ease((t - TL.T_CUT0 - 0.35) / (TL.T_CUT1 - TL.T_CUT0 - 0.35))
    for pair in S["segs"]:
        o = pair["near"].obj
        o.color = (*o.color[:3], a_near)
        if a_near <= 0.001:
            o.hide_render = True
    for o in [S["sept_in"]["near"]] + [pr["near"] for pr in S["sept"]]:
        o.color = (*o.color[:3], a_near)
        if a_near <= 0.001:
            o.hide_render = True
    # transforms: root drifts and turns; spin rolls the shell; near group lifts toward the camera
    h = r_display(t)
    yaw = math.radians(8) * math.sin(2 * math.pi * t / 9.0 + 0.4) * (1 - ease((t - TL.T_C0) / 2.5))
    yaw += math.radians(-10) * ease((t - TL.T_C0) / 2.5) * (1 - ease((t - TL.T_CUT0) / 1.6))
    rock = math.radians(4) * math.sin(2 * math.pi * t / 5.3) * (1 - ease((t - TL.T_CUT0) / 1.5))
    S["root"].location = (0.0, 0.0, bob(t) * h)
    S["root"].rotation_euler = (0.0, 0.0, yaw)
    beta = theta_spin(t) - ALPHA_FIX + rock
    S["spin"].rotation_euler = (0.0, beta, 0.0)
    wx, wy, wz = 1.3 * h * x, -1.1 * h * x, 0.9 * h * x         # lift-off offset in the root frame
    S["near"].location = (wx * math.cos(beta) - wz * math.sin(beta), wy, wx * math.sin(beta) + wz * math.cos(beta))
    # the animal sits in the aperture
    ani = S["ani"]
    ani.location = (0.62 * r_a * math.cos(th_a), 0.0, 0.62 * r_a * math.sin(th_a))
    ani.rotation_euler = (0.0, -(th_a + math.pi / 2), 0.0)
    breathe = 1.0 + 0.012 * math.sin(2 * math.pi * t / 1.0)
    ani.scale = (r_a * breathe, r_a, r_a)
    if j >= 1 and p < 1.0:                                       # moves forward with the new chamber, a little lean
        ani.location = (ani.location[0], 0.0, ani.location[2])
    bl = blink_amount(t)
    for e, cl in S["eyes"]:
        e.scale = (0.115, 0.115, 0.115 * (1 - 0.9 * bl))
        cl.hide_render = bl > 0.5
    for td in S["tents"]:
        td["o"].rotation_euler = tent_pose(td, t, j)
    glow_ani = 0.0
    if t >= TL.T_END:
        glow_ani = 0.6 * math.exp(-(t - TL.T_END) / 1.2) + 0.12
    for nm in ("skin", "tent"):
        S["mats"][nm].node_tree.nodes["glow"].outputs[0].default_value = glow_ani * (1.0 if nm == "skin" else 0.6)
    # aperture glow: one gentle glow in the intro, a pulse on each landing, the resolve
    g = 0.10 + 0.55 * pulse(t, TL.T_GLOW, 0.5, 1.0)
    for tl in TL.T_LAND:
        g += 0.45 * pulse(t, tl, 0.04, 0.35)
    g += 0.8 * pulse(t, TL.T_END, 0.05, 1.0)
    S["apglow"].color = (1.0, 0.62, 0.32, g * (1 - 0.7 * ease((t - TL.T_CUT0) / 1.5) * (t < TL.T_END)))
    base = 0.10 + 0.25 * pulse(t, TL.T_GLOW, 0.5, 1.0)
    base *= 1.0 - 0.85 * ease((t - TL.T_CUT0) / 1.8)
    for nm in ("nacre", "septum"):
        S["mats"][nm].node_tree.nodes["base"].outputs[0].default_value = base
    # camera and rig
    tgt, dist, az, el, fstop, size = camera_pose(t)
    a, e = math.radians(az), math.radians(el)
    cam, aim = S["cam"], S["aim"]
    aim.location = tgt
    cam.location = (tgt[0] + dist * math.sin(a) * math.cos(e), tgt[1] - dist * math.cos(a) * math.cos(e),
                    tgt[2] + dist * math.sin(e))
    cam.data.dof.focus_distance = max(0.1, dist - 0.1 * size)
    cam.data.dof.aperture_fstop = fstop * size
    rig = S["rig"]
    rig.location = tgt
    rig.scale = (size, size, size)
    rig.rotation_euler = (0, 0, a)
    dim = 1.0 - 0.72 * ease((t - 13.7) / 1.1)                 # lights down for the cut-away: the glow takes over
    for name, (o, e0) in S["lights"].items():
        o.data.energy = e0 * size * size * dim
    for o, k in S["halo"]:
        o.color = (*o.color[:3], k * (1.0 - 0.3 * ease((t - 13.7) / 1.1) + 0.3 * pulse(t, TL.T_END, 0.05, 1.5)))
    for r in S["rays"]:
        o = r["o"]
        sway = 0.25 * math.sin(0.35 * t + r["ph"])
        o.location = (r["x"] + sway, r["y"], 3.0)
        o.rotation_euler = (math.radians(90), math.radians(r["tilt"]), 0)
        o.scale = (r["w"], 6.5, 1)
        o.color = (0.45, 0.75, 1.0, r["a"] * (0.75 + 0.25 * math.sin(0.6 * t + 2 * r["ph"])))
    for b in S["bokeh"]:
        x_, y_, z_ = b["p"]
        b["o"].location = (x_ + 0.15 * math.sin(0.3 * t + b["ph"]), y_, z_ + 0.12 * math.sin(0.25 * t + 2 * b["ph"]))
        b["o"].scale = (b["r"],) * 3
        tw = 0.75 + 0.25 * math.sin(b["w"] * t * 2.0 + b["ph"])
        b["o"].color = (*b["c"], b["k"] * tw)
    for m_ in S["dust"]:
        x_, y_, z_ = m_["p"]
        L = m_["L"]
        zz = ((z_ + 2.4 * L - m_["v"] * L * t) % (4.0 * L)) - 2.4 * L      # slow sink
        m_["o"].location = (x_ + 0.06 * L * math.sin(0.5 * t + m_["ph"]), y_ + 0.05 * L * math.cos(0.4 * t + m_["ph"]),
                            zz)
        m_["o"].scale = (m_["r"],) * 3
        m_["o"].color = (0.70, 0.85, 1.0, 1.4 * (0.45 + 0.55 * (0.5 + 0.5 * math.sin(1.1 * t + m_["ph"]))))
    # bubbles from the aperture top on each landing (world space)
    import mathutils
    bursts = [tl for tl in TL.T_LAND if 0 <= t - tl < 1.6]
    bpy.context.view_layer.update()
    ap_w = S["ani"].matrix_world @ mathutils.Vector((0.15, 0.0, 0.25))
    for k, bb in enumerate(S["bubbles"]):
        bi = k // 6
        if bi < len(bursts[-3:]):
            tl = bursts[-3:][bi]
            j_ = TL.T_LAND.index(tl)
            u = t - tl - bb["d"]
            if u < 0:
                bb["o"].hide_render = True
                continue
            rs = TL.R_AP[j_ + 1]
            o = bb["o"]
            o.hide_render = False
            o.location = (ap_w.x + bb["dx"] * rs + 0.06 * rs * math.sin(6 * u + bb["ph"]),
                          ap_w.y + bb["dy"] * rs, ap_w.z + bb["v"] * rs * (0.6 * u + 0.5 * u * u))
            s_ = bb["r"] * rs * min(1.0, u / 0.15)
            o.scale = (s_, s_, s_ * (1 + 0.08 * math.sin(10 * u)))
            o.color = (1, 1, 1, 1 - ease((u - 1.0) / 0.5))
        else:
            bb["o"].hide_render = True


# ------------------------------------------------------------------ render setup
def setup(mode, device):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    cy = sc.cycles
    if device == "GPU":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "OPTIX"
        prefs.get_devices()
        if not any(d.type == "OPTIX" for d in prefs.devices):
            prefs.compute_device_type = "CUDA"
            prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type != "CPU"
        print("devices:", [(d.name, d.type, d.use) for d in prefs.devices], flush=True)
        cy.device = "GPU"
        cy.denoiser = "OPTIX" if prefs.compute_device_type == "OPTIX" else "OPENIMAGEDENOISE"
    else:
        cy.device = "CPU"
        cy.denoiser = "OPENIMAGEDENOISE"
    cy.use_denoising = True
    if mode == "final":
        sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
        cy.samples = 128
    else:
        sc.render.resolution_x, sc.render.resolution_y = 640, 360
        cy.samples = 16
    sc.render.resolution_percentage = 100
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.02
    cy.max_bounces = 8
    cy.diffuse_bounces = 3
    cy.glossy_bounces = 4
    cy.transmission_bounces = 4
    cy.transparent_max_bounces = 16
    cy.caustics_reflective = False
    cy.caustics_refractive = False
    cy.sample_clamp_indirect = 6.0
    sc.render.use_persistent_data = True
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_depth = "8"
    vs = sc.view_settings
    try:
        vs.view_transform = "AgX"
        vs.look = "AgX - Punchy"
    except TypeError:
        pass
    vs.exposure = 0.2
    sc.render.fps = TL.FPS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="preview")
    ap.add_argument("--times", default="")
    ap.add_argument("--frames", default="")
    ap.add_argument("--out", default=os.path.join(HERE, "scratch"))
    ap.add_argument("--device", default="CPU")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--res", default="")
    ap.add_argument("--samples", type=int, default=0)
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
    os.makedirs(a.out, exist_ok=True)
    setup(a.mode, a.device)
    if a.res:
        bpy.context.scene.render.resolution_x, bpy.context.scene.render.resolution_y = map(int, a.res.split("x"))
    if os.environ.get("BTHREADS"):
        bpy.context.scene.render.threads_mode = "FIXED"
        bpy.context.scene.render.threads = int(os.environ["BTHREADS"])
    if a.samples:
        bpy.context.scene.cycles.samples = a.samples
    S = build()
    sc = bpy.context.scene
    jobs = []
    if a.times:
        jobs = [(float(x), os.path.join(a.out, f"still_{a.mode}_{float(x):05.2f}.png")) for x in a.times.split(",")]
    elif a.frames:
        f0, f1 = map(int, a.frames.split(":"))
        jobs = [(f / TL.FPS, os.path.join(a.out, f"f_{f:04d}.png")) for f in range(f0, f1, a.stride)]
    import time
    for t, path in jobs:
        if os.path.exists(path) and a.frames:
            continue
        t0 = time.time()
        apply(S, t)
        sc.render.filepath = path + ".tmp.png"
        bpy.ops.render.render(write_still=True)
        os.replace(path + ".tmp.png", path)
        print(f"wrote {path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
