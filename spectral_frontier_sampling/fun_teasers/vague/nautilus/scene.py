"""Nautilus teaser: Blender (bpy 4.5) scene + per-frame animation + render. No text on screen.

Run with the bpy venv:
  BTHREADS=16 LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib /home/bchao/bulk/envs/bpy45/bin/python scene.py \
      --mode preview|final --times 0,6.2,12 | --frames 0:1230 [--stride N] [--out DIR] [--device CPU|GPU]
Frames go to DIR/f_0000.png (stills: DIR/still_<mode>_<t>.png).

Shell: a log-spiral tube r = exp(B theta) with an elliptic cross-section, cut at the coiling plane into a near half
(dissolves in part C) and a far half (the cut-away). All shell geometry is numpy, rebuilt in place every frame
(fixed topology), so the aperture can move along the spiral as the shell grows.
"""
import argparse
import math
import os
import random
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import timeline as TL  # noqa: E402

B, W, K, KZ, TAU = TL.B, TL.W, TL.K, TL.KZ, TL.TAU
LENS = 70.0
TANV = 18.0 * 9 / 16 / LENS
TANH = 18.0 / LENS
NT, NP = 1100, 56                      # samples along the spiral and around a half cross-section


# ------------------------------------------------------------------ helpers
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def ease_out(x):
    x = clamp(x)
    return 1 - (1 - x) ** 3


def ease_io(x):
    x = clamp(x)
    return 0.5 - 0.5 * math.cos(math.pi * x)


def lerp(a, b, x):
    return a + (b - a) * x


def Rof(th):
    return np.exp(B * np.asarray(th, float))


# ------------------------------------------------------------------ spiral geometry (units of R)
def _intersect(kr, kz):
    """phi in (0, pi) where the ellipse (1 + kr cos, kz sin) enters the previous whorl's outer ellipse; returns
    (phi, phi' on the previous ellipse)."""
    def g(p):
        r, z = 1 + kr * math.cos(p), kz * math.sin(p)
        return ((r - 1 / W) / (K / W)) ** 2 + (z / (KZ / W)) ** 2 - 1
    lo, hi = 0.0, math.pi
    for _ in range(60):
        m = 0.5 * (lo + hi)
        if g(m) > 0:
            lo = m
        else:
            hi = m
    p = 0.5 * (lo + hi)
    r, z = 1 + kr * math.cos(p), kz * math.sin(p)
    pp = math.atan2(z / (KZ / W), (r - 1 / W) / (K / W))
    return p, pp


PHC_O, _ = _intersect(K, KZ)
PHC_I, PHP_I = _intersect(K - TAU, KZ - TAU)


def phi_lim(th, phc):
    """arc half-width: closed tube in the first whorl (no previous whorl), the intersection angle after it."""
    x = np.clip((np.asarray(th) - (TL.THS + 2 * math.pi)) / 0.5, 0, 1)
    x = x * x * (3 - 2 * x)
    return math.pi + (phc - math.pi) * x


def tube_pts(th, ph, kr, kz):
    """points of the tube surface for arrays th, ph (same shape)."""
    R = Rof(th)
    rho = R * (1 + kr * np.cos(ph))
    return np.stack([rho * np.cos(th), rho * np.sin(th), R * kz * np.sin(ph)], -1)


class HalfShell:
    """one half (sgn +1 near / -1 far) of the shell: outer + inner surface, cut rim (phi = 0), aperture lip, start cap.
    Topology is fixed; update(theta_end) moves the vertices."""

    def __init__(self, name, sgn):
        self.sgn = sgn
        nt, npp = NT, NP + 1
        nv_grid = nt * npp
        self.o_outer, self.o_inner = 0, nv_grid
        self.o_rim = 2 * nv_grid                    # 2 x nt
        self.o_lip = self.o_rim + 2 * nt            # 2 x npp
        self.o_cap = self.o_lip + 2 * npp           # npp + 1
        self.nv = self.o_cap + npp + 1
        faces, mats, smooth = [], [], []

        def grid(o, flip, mat):
            for i in range(nt - 1):
                for j in range(NP):
                    a, b, c, d = o + i * npp + j, o + (i + 1) * npp + j, o + (i + 1) * npp + j + 1, o + i * npp + j + 1
                    f = (a, b, c, d)
                    faces.append(f[::-1] if flip else f)
                    mats.append(mat)
                    smooth.append(True)
        flip_o = sgn < 0
        grid(self.o_outer, flip_o, 0)
        grid(self.o_inner, not flip_o, 1)
        for i in range(nt - 1):                     # cut rim strip in z = 0
            a, b = self.o_rim + 2 * i, self.o_rim + 2 * (i + 1)
            f = (a, b, b + 1, a + 1)
            faces.append(f if sgn < 0 else f[::-1])
            mats.append(2)
            smooth.append(False)
        for j in range(NP):                         # aperture lip
            a, b = self.o_lip + 2 * j, self.o_lip + 2 * (j + 1)
            faces.append((a, b, b + 1, a + 1))
            mats.append(1)
            smooth.append(True)
        c = self.o_cap + npp
        for j in range(NP):                         # start cap (fan)
            faces.append((c, self.o_cap + j + 1, self.o_cap + j))
            mats.append(0)
            smooth.append(True)
        me = bpy.data.meshes.new(name)
        me.from_pydata(np.zeros((self.nv, 3)).tolist(), [], faces)
        me.uv_layers.new(name="UVMap")
        me.polygons.foreach_set("material_index", mats)
        me.polygons.foreach_set("use_smooth", smooth)
        lv = np.zeros(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", lv)
        self.loopv = lv
        self.me = me

    def update(self, th_end):
        nt, npp = NT, NP + 1
        th = np.linspace(TL.THS, th_end, nt)
        u = np.linspace(0, 1, npp)
        T = np.repeat(th[:, None], npp, 1)
        Po = self.sgn * phi_lim(th, PHC_O)[:, None] * u[None]
        Pi = self.sgn * phi_lim(th, PHC_I)[:, None] * u[None]
        V = np.zeros((self.nv, 3))
        UV = np.zeros((self.nv, 2))
        vo = tube_pts(T, Po, K, KZ).reshape(-1, 3)
        vi = tube_pts(T, Pi, K - TAU, KZ - TAU).reshape(-1, 3)
        V[self.o_outer:self.o_outer + nt * npp] = vo
        V[self.o_inner:self.o_inner + nt * npp] = vi
        UV[self.o_outer:self.o_outer + nt * npp] = np.stack([T.ravel(), (Po / math.pi).ravel()], 1)
        UV[self.o_inner:self.o_inner + nt * npp] = np.stack([T.ravel(), (Pi / math.pi).ravel()], 1)
        vo3, vi3 = vo.reshape(nt, npp, 3), vi.reshape(nt, npp, 3)
        V[self.o_rim:self.o_rim + 2 * nt:2] = vo3[:, 0]
        V[self.o_rim + 1:self.o_rim + 2 * nt:2] = vi3[:, 0]
        UV[self.o_rim:self.o_rim + 2 * nt, 0] = np.repeat(th, 2)
        V[self.o_lip:self.o_lip + 2 * npp:2] = vo3[-1]
        V[self.o_lip + 1:self.o_lip + 2 * npp:2] = vi3[-1]
        UV[self.o_lip:self.o_lip + 2 * npp, 0] = th_end
        V[self.o_cap:self.o_cap + npp] = vo3[0]
        V[self.o_cap + npp] = vo3[0].mean(0)
        UV[self.o_cap:self.o_cap + npp + 1, 0] = TL.THS
        self.me.vertices.foreach_set("co", V.ravel())
        self.me.uv_layers["UVMap"].data.foreach_set("uv", UV[self.loopv].ravel())
        self.me.update()


def septum_mesh(name, th_s, depth=0.10, thick=0.022, ns=28, nv=14):
    """far half of one septum: a dished crescent from the current inner wall to the previous whorl's outer wall,
    two layers + the cut rim at z = 0."""
    R = float(Rof(th_s))
    s = np.linspace(0, 1, ns + 1)
    v = np.linspace(0, 1, nv + 1)
    po = -PHC_I * s
    O = np.stack([1 + (K - TAU) * np.cos(po), (KZ - TAU) * np.sin(po)], -1)          # (rho, z) / R
    pp = -PHP_I * s
    I = np.stack([1 / W + K / W * np.cos(pp), KZ / W * np.sin(pp)], -1)
    P = O[:, None] * (1 - v[None, :, None]) + I[:, None] * v[None, :, None]          # (ns+1, nv+1, 2)
    d = depth * np.sin(np.pi * v)[None] ** 0.8 * np.cos(np.pi * s / 2)[:, None] ** 0.6
    verts, faces = [], []
    for layer, off in ((0, 0.0), (1, thick)):
        rho = P[..., 0]
        ang = th_s - (d + off) / rho
        xyz = np.stack([R * rho * np.cos(ang), R * rho * np.sin(ang), R * P[..., 1]], -1)
        base = len(verts)
        verts += xyz.reshape(-1, 3).tolist()
        for i in range(ns):
            for j in range(nv):
                a = base + i * (nv + 1) + j
                f = (a, a + nv + 1, a + nv + 2, a + 1)
                faces.append(f if layer else f[::-1])
    n1 = (ns + 1) * (nv + 1)
    for j in range(nv):                                 # rim at s = 0 (in the cut plane)
        a, b = j, j + 1
        faces.append((a, b, n1 + b, n1 + a))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    for p in me.polygons:
        p.use_smooth = True
    me.polygons[-1].use_smooth = False
    for k in range(nv):
        me.polygons[-1 - k].use_smooth = False
        me.polygons[-1 - k].material_index = 1
    return me


# ------------------------------------------------------------------ materials
def node(nt, kind, **kw):
    n = nt.nodes.new(kind)
    for k, v in kw.items():
        setattr(n, k, v)
    return n


class NB:
    """tiny node-graph helper."""

    def __init__(self, mat):
        self.nt = mat.node_tree
        self.vals = {}

    def val(self, name, v):
        n = node(self.nt, "ShaderNodeValue")
        n.name = name
        n.outputs[0].default_value = v
        return n.outputs[0]

    def math(self, op, a, b=None, c=None):
        n = node(self.nt, "ShaderNodeMath", operation=op)
        for k, x in enumerate((a, b, c)):
            if x is None:
                continue
            if isinstance(x, (int, float)):
                n.inputs[k].default_value = x
            else:
                self.nt.links.new(x, n.inputs[k])
        return n.outputs[0]

    def mr(self, x, a, b, c=0.0, d=1.0, smooth=True):
        n = node(self.nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP" if smooth else "LINEAR")
        self.nt.links.new(x, n.inputs["Value"])
        n.inputs["From Min"].default_value = a
        n.inputs["From Max"].default_value = b
        n.inputs["To Min"].default_value = c
        n.inputs["To Max"].default_value = d
        n.clamp = True
        return n.outputs["Result"]

    def link(self, a, b):
        self.nt.links.new(a, b)

    def mixrgb(self, fac, c1, c2):
        n = node(self.nt, "ShaderNodeMix", data_type="RGBA")
        self.link(fac, n.inputs["Factor"])
        n.inputs[6].default_value = (*c1, 1) if isinstance(c1, tuple) else (0, 0, 0, 1)
        n.inputs[7].default_value = (*c2, 1) if isinstance(c2, tuple) else (0, 0, 0, 1)
        if not isinstance(c1, tuple):
            self.link(c1, n.inputs[6])
        if not isinstance(c2, tuple):
            self.link(c2, n.inputs[7])
        return n.outputs[2]

    def uv(self):
        u = node(self.nt, "ShaderNodeUVMap")
        u.uv_map = "UVMap"
        s = node(self.nt, "ShaderNodeSeparateXYZ")
        self.link(u.outputs["UV"], s.inputs[0])
        return s.outputs["X"], s.outputs["Y"]

    def vec(self, x, y, z=None):
        c = node(self.nt, "ShaderNodeCombineXYZ")
        for k, a in enumerate((x, y, z)):
            if a is None:
                continue
            if isinstance(a, (int, float)):
                c.inputs[k].default_value = a
            else:
                self.link(a, c.inputs[k])
        return c.outputs[0]

    def noise(self, vec, scale, detail=2.0, rough=0.5, dist=0.0, dims="3D"):
        n = node(self.nt, "ShaderNodeTexNoise")
        n.noise_dimensions = dims
        self.link(vec, n.inputs["Vector"])
        if isinstance(scale, (int, float)):
            n.inputs["Scale"].default_value = scale
        else:
            self.link(scale, n.inputs["Scale"])
        n.inputs["Detail"].default_value = detail
        n.inputs["Roughness"].default_value = rough
        n.inputs["Distortion"].default_value = dist
        return n.outputs["Fac"]


def principled(m):
    return m.node_tree.nodes["Principled BSDF"]


def add_dissolve(m, nb, shader_out):
    """near-half dissolve: visible where (radial order + noise) < threshold front; gold glow on the edge."""
    nt = m.node_tree
    tc = node(nt, "ShaderNodeTexCoord")
    sep = node(nt, "ShaderNodeSeparateXYZ")
    nb.link(tc.outputs["Object"], sep.inputs[0])
    xy = nb.vec(sep.outputs["X"], sep.outputs["Y"], 0.0)
    ln = node(nt, "ShaderNodeVectorMath", operation="LENGTH")
    nb.link(xy, ln.inputs[0])
    rn = nb.math("MULTIPLY", ln.outputs["Value"], nb.val("rinv", 1.0))           # 0 centre .. 1 outer rim
    sc = node(nt, "ShaderNodeVectorMath", operation="SCALE")
    nb.link(tc.outputs["Object"], sc.inputs[0])
    nb.link(nb.math("MULTIPLY", nb.val("rinv2", 1.0), 5.0), sc.inputs["Scale"])
    nz = nb.noise(sc.outputs[0], 1.0, detail=3.0, rough=0.55)
    order = nb.math("ADD", nb.math("MULTIPLY", rn, 0.72), nb.math("MULTIPLY", nz, 0.40))   # big first
    d = nb.math("SUBTRACT", nb.val("front", 2.0), order)                          # > 0: still there
    keep = nb.mr(d, 0.0, 0.015)
    edge = nb.math("MULTIPLY", nb.mr(d, 0.07, 0.0), keep)
    tr = node(nt, "ShaderNodeBsdfTransparent")
    mix = node(nt, "ShaderNodeMixShader")
    nb.link(keep, mix.inputs[0])
    nb.link(tr.outputs[0], mix.inputs[1])
    nb.link(shader_out, mix.inputs[2])
    em = node(nt, "ShaderNodeEmission")
    em.inputs["Color"].default_value = (1.0, 0.62, 0.25, 1)
    nb.link(nb.math("MULTIPLY", edge, nb.val("edgek", 0.0)), em.inputs["Strength"])
    add = node(nt, "ShaderNodeAddShader")
    nb.link(mix.outputs[0], add.inputs[0])
    nb.link(em.outputs[0], add.inputs[1])
    nb.link(add.outputs[0], nt.nodes["Material Output"].inputs["Surface"])


def mat_shell(name, near):
    """exterior: cream with brown flame bands (soft first, crisp later), growth ridges that come in octave by
    octave (detail level), a faint pearly thin film whose mottling gets finer, a warm glow."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nb = NB(m)
    p = principled(m)
    th, ph = nb.uv()
    aph = nb.math("ABSOLUTE", ph)
    # flame bands: lines of constant (theta * f + bend), wavy
    bend = nb.math("MULTIPLY", nb.math("POWER", aph, 1.6), 1.3)
    wob = nb.noise(nb.vec(nb.math("MULTIPLY", th, 1.0), nb.math("MULTIPLY", ph, 2.0), 0.0), 1.5, detail=2.0)
    sarg = nb.math("ADD", nb.math("ADD", nb.math("MULTIPLY", th, 1.75), bend), nb.math("MULTIPLY", wob, 0.9))
    sw = nb.math("SINE", nb.math("MULTIPLY", sarg, 2 * math.pi))
    e = nb.val("edge", 0.6)
    stripe = nb.mr(sw, nb.math("SUBTRACT", 0.25, e), 0.35) if False else None
    n = node(m.node_tree, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    nb.link(sw, n.inputs["Value"])
    nb.link(nb.math("SUBTRACT", 0.15, e), n.inputs["From Min"])
    nb.link(nb.math("ADD", 0.15, e), n.inputs["From Max"])
    stripe = n.outputs["Result"]
    near_ap = nb.mr(nb.math("SUBTRACT", nb.val("th_end", 0.0), th), 0.5, 1.8)        # plain near the aperture
    flank = nb.mr(aph, 0.05, 0.55, 0.45, 1.0)
    amt = nb.math("MULTIPLY", nb.math("MULTIPLY", stripe, near_ap), nb.math("MULTIPLY", flank, 0.92))
    col = nb.mixrgb(amt, (0.80, 0.74, 0.64), (0.36, 0.13, 0.05))
    nb.link(col, p.inputs["Base Color"])
    # growth ridges: 5 octaves, f = 2 * 2^k per radian, gain g_k set per frame
    tw = nb.math("ADD", th, nb.math("MULTIPLY", nb.math("COSINE", nb.math("MULTIPLY", ph, math.pi)), 0.05))
    h = None
    for k in range(5):
        f = 2.0 * 2 ** k
        wv = node(m.node_tree, "ShaderNodeTexWave")
        wv.wave_type = "BANDS"
        wv.bands_direction = "X"
        wv.wave_profile = "SIN"
        nb.link(nb.vec(tw, ph, 0.0), wv.inputs["Vector"])
        wv.inputs["Scale"].default_value = f * 2 * math.pi / 20.0
        wv.inputs["Distortion"].default_value = 0.6
        wv.inputs["Detail Scale"].default_value = 1.5
        wv.inputs["Phase Offset"].default_value = 1.3 * k
        term = nb.math("MULTIPLY", wv.outputs["Fac"], nb.math("MULTIPLY", nb.val(f"g{k}", 0.0), 0.62 ** k))
        h = term if h is None else nb.math("ADD", h, term)
    bump = node(m.node_tree, "ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.55
    bump.inputs["Distance"].default_value = 0.02
    nb.link(h, bump.inputs["Height"])
    nb.link(bump.outputs["Normal"], p.inputs["Normal"])
    # darker in the ridge valleys (reads as finer texture)
    # pearly film
    fn = nb.noise(nb.vec(th, nb.math("MULTIPLY", ph, 2.0), 0.0), nb.val("film_scale", 2.0), detail=3.0)
    nb.link(nb.math("ADD", 260.0, nb.math("MULTIPLY", fn, 420.0)), p.inputs["Thin Film Thickness"])
    p.inputs["Thin Film IOR"].default_value = 1.45
    p.inputs["Roughness"].default_value = 0.30
    p.inputs["Coat Weight"].default_value = 0.55
    p.inputs["Coat Roughness"].default_value = 0.10
    p.inputs["Subsurface Weight"].default_value = 0.18
    p.inputs["Subsurface Radius"].default_value = (1.0, 0.6, 0.35)
    p.inputs["Subsurface Scale"].default_value = 0.05
    nb.link(col, p.inputs["Emission Color"])
    nb.link(nb.val("glow", 0.1), p.inputs["Emission Strength"])
    if near:
        add_dissolve(m, nb, p.outputs[0])
    return m


def mat_nacre(name, near, rim=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nb = NB(m)
    p = principled(m)
    tc = node(m.node_tree, "ShaderNodeTexCoord")
    fn = nb.noise(tc.outputs["Object"], nb.val("nacre_scale", 3.0), detail=4.0, rough=0.6, dist=0.4)
    p.inputs["Base Color"].default_value = (0.86, 0.84, 0.86, 1) if rim else (0.80, 0.80, 0.84, 1)
    p.inputs["Metallic"].default_value = 0.0 if rim else 0.45
    p.inputs["Roughness"].default_value = 0.35 if rim else 0.14
    nb.link(nb.math("ADD", 300.0, nb.math("MULTIPLY", fn, 500.0)), p.inputs["Thin Film Thickness"])
    p.inputs["Thin Film IOR"].default_value = 1.55
    p.inputs["Emission Color"].default_value = (1.0, 0.80, 0.55, 1)
    nb.link(nb.val("glow", 0.0), p.inputs["Emission Strength"])
    if rim:
        p.inputs["Subsurface Weight"].default_value = 0.4
        p.inputs["Subsurface Radius"].default_value = (1.0, 0.7, 0.5)
        p.inputs["Subsurface Scale"].default_value = 0.03
    if near:
        add_dissolve(m, nb, p.outputs[0])
    return m


def mat_soft(name, c1, c2, scale, rough=0.45, sss=0.5, coat=0.2):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nb = NB(m)
    p = principled(m)
    tc = node(m.node_tree, "ShaderNodeTexCoord")
    nz = nb.noise(tc.outputs["Object"], scale, detail=3.0, rough=0.6)
    col = nb.mixrgb(nb.mr(nz, 0.42, 0.62), c1, c2)
    nb.link(col, p.inputs["Base Color"])
    nb.link(col, p.inputs["Subsurface Radius"]) if False else None
    p.inputs["Roughness"].default_value = rough
    p.inputs["Subsurface Weight"].default_value = sss
    p.inputs["Subsurface Radius"].default_value = (1.0, 0.5, 0.3)
    p.inputs["Subsurface Scale"].default_value = 0.08
    p.inputs["Coat Weight"].default_value = coat
    p.inputs["Emission Color"].default_value = (*c1, 1)
    nb.link(nb.val("glow", 0.05), p.inputs["Emission Strength"])
    return m


def mat_plain(name, rgb, rough, coat=0.0, emit=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = principled(m)
    p.inputs["Base Color"].default_value = (*rgb, 1)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Coat Weight"].default_value = coat
    p.inputs["Coat Roughness"].default_value = 0.03
    p.inputs["Emission Color"].default_value = (*rgb, 1)
    p.inputs["Emission Strength"].default_value = emit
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
    mr = node(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    mr.inputs["From Min"].default_value = edge0
    mr.inputs["From Max"].default_value = edge1
    mr.inputs["To Min"].default_value = 1.0
    mr.inputs["To Max"].default_value = 0.0
    nt.links.new(ln.outputs["Value"], mr.inputs["Value"])
    fall = mr.outputs["Result"]
    if gauss:
        pw = node(nt, "ShaderNodeMath", operation="POWER")
        pw.inputs[1].default_value = 2.2
        nt.links.new(fall, pw.inputs[0])
        fall = pw.outputs[0]
    oi = node(nt, "ShaderNodeObjectInfo")
    mul = node(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(oi.outputs["Alpha"], mul.inputs[0])
    nt.links.new(fall, mul.inputs[1])
    em = node(nt, "ShaderNodeEmission")
    nt.links.new(oi.outputs["Color"], em.inputs["Color"])
    nt.links.new(mul.outputs[0], em.inputs["Strength"])
    tr = node(nt, "ShaderNodeBsdfTransparent")
    add = node(nt, "ShaderNodeAddShader")
    nt.links.new(tr.outputs[0], add.inputs[0])
    nt.links.new(em.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], out.inputs["Surface"])
    return m


# ------------------------------------------------------------------ the animal (in the aperture frame, units of R)
NTENT = 22


def tentacle_bases():
    rnd = random.Random(5)
    out = []
    for k in range(NTENT):
        a = (k + 0.5) / NTENT
        y = 0.40 * math.cos(math.pi * a) * (1 if k % 2 else 0.85)
        z = -0.48 + 0.34 * math.sin(math.pi * a) + rnd.uniform(-0.04, 0.04)
        out.append({"b": (0.30 + rnd.uniform(0, 0.05), y, z), "L": rnd.uniform(0.55, 0.95),
                    "dy": y * 0.9 + rnd.uniform(-0.08, 0.08), "dz": rnd.uniform(-0.55, -0.15),
                    "ph": rnd.uniform(0, 6.28), "w": rnd.uniform(0.7, 1.2), "r": rnd.uniform(0.020, 0.030)})
    return out


TB = tentacle_bases()
NTP = 12


def tentacle_points(tb, t):
    pts = []
    for q in range(NTP):
        u = q / (NTP - 1)
        L = tb["L"]
        x = tb["b"][0] + L * u * 0.95
        y = tb["b"][1] + tb["dy"] * L * u
        z = tb["b"][2] + tb["dz"] * L * u - 0.30 * (L * u) ** 2
        wv = math.sin(2 * math.pi * (0.45 * tb["w"] * t - 0.9 * u) + tb["ph"])
        y += 0.07 * u * wv
        z += 0.06 * u * math.cos(2 * math.pi * (0.38 * tb["w"] * t - 0.8 * u) + tb["ph"] * 1.3)
        pts.append((x, y, z, 1.0 - 0.7 * u))
    return pts


# ------------------------------------------------------------------ scene
def build():
    sc = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    col = sc.collection

    def obj(name, data, parent=None):
        o = bpy.data.objects.new(name, data)
        col.objects.link(o)
        if parent is not None:
            o.parent = parent
        return o

    swim = obj("swim", None)                       # world placement of the nautilus
    shell = obj("shell", None, swim)               # coil frame (coil centre at origin, axis = local z)
    m_ext = [mat_shell("ext_far", False), mat_shell("ext_near", True)]
    m_nac = [mat_nacre("nac_far", False), mat_nacre("nac_near", True)]
    m_rim = [mat_nacre("rim_far", False, True), mat_nacre("rim_near", True, True)]
    halves = []
    for k, sgn in enumerate((-1, 1)):
        hs = HalfShell(f"half{k}", sgn)
        for mm in (m_ext[k], m_nac[k], m_rim[k]):
            hs.me.materials.append(mm)
        o = obj(f"half{k}", hs.me, shell)
        halves.append((hs, o))
    septa = []
    for i, ths in enumerate(TL.SEPTA):
        me = septum_mesh(f"sep{i}", ths)
        me.materials.append(m_nac[0])
        me.materials.append(m_rim[0])
        septa.append(obj(f"sep{i}", me, shell))
    # chamber lights (far half, inside each chamber)
    chl = []
    for i, (a, b) in enumerate(TL.CHAMBERS):
        tm = 0.5 * (a + b) if i else b - 0.6
        R = float(Rof(tm))
        rho = R * 0.5 * ((1 + K - TAU) + (1 + K) / W)
        ld = bpy.data.lights.new(f"ch{i}", "POINT")
        ld.color = (1.0, 0.70, 0.40)
        ld.shadow_soft_size = 0.18 * R
        ld.energy = 0.0
        o = obj(f"ch{i}", ld, shell)
        o.location = (rho * math.cos(tm), rho * math.sin(tm), -0.30 * KZ * R)
        o.visible_camera = False
        o.visible_glossy = True
        chl.append({"o": o, "R": R})
    # the animal
    ani = obj("animal", None, shell)
    m_hood = mat_soft("hood", (0.55, 0.30, 0.20), (0.86, 0.76, 0.66), 9.0, rough=0.5, sss=0.3, coat=0.3)
    m_body = mat_soft("body", (0.92, 0.70, 0.58), (0.80, 0.55, 0.45), 6.0, rough=0.42, sss=0.6, coat=0.25)
    m_eye = mat_plain("eye", (0.01, 0.012, 0.02), 0.08, coat=1.0)

    def ell(name, loc, scl, mat, rot=(0, 0, 0), seg=48):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=1, segments=seg, ring_count=seg // 2)
        o = bpy.context.object
        o.name = name
        for p in o.data.polygons:
            p.use_smooth = True
        o.data.materials.append(mat)
        o.parent = ani
        o.location, o.scale, o.rotation_euler = loc, scl, rot
        return o
    ell("body", (0.06, 0.0, -0.10), (0.36, 0.44, 0.44), m_body)
    ell("hood", (0.16, 0.0, 0.14), (0.36, 0.46, 0.24), m_hood, rot=(0, math.radians(-18), 0))
    for s_ in (-1, 1):
        ell(f"eye{s_}", (0.18, 0.41 * s_, -0.06), (0.075, 0.05, 0.075), m_eye, seg=24)
    tents = []
    for k, tb in enumerate(TB):
        cu = bpy.data.curves.new(f"tent{k}", "CURVE")
        cu.dimensions = "3D"
        cu.bevel_depth = tb["r"]
        cu.bevel_resolution = 3
        cu.use_fill_caps = True
        sp = cu.splines.new("NURBS")
        sp.points.add(NTP - 1)
        sp.order_u = 4
        sp.use_endpoint_u = True
        cu.materials.append(m_body)
        o = obj(f"tent{k}", cu, ani)
        tents.append((sp, tb))

    # backdrop glows, light shafts, bokeh, marine snow (camera-facing additive discs)
    rig = obj("rig", None)
    bpy.ops.mesh.primitive_plane_add(size=2)
    disc = bpy.context.object.data
    bpy.data.objects.remove(bpy.context.object, do_unlink=True)
    disc_b, disc_d, disc_h = disc.copy(), disc.copy(), disc.copy()
    disc_b.materials.append(mat_glow("bokeh", 0.70, 1.0))
    disc_d.materials.append(mat_glow("dust", 0.0, 1.0, gauss=True))
    disc_h.materials.append(mat_glow("halo", 0.0, 1.0, gauss=True))

    def flat(name, me, parent=rig):
        o = obj(name, me, parent)
        o.visible_shadow = False
        o.visible_diffuse = False
        o.visible_glossy = False
        return o
    halos = []
    for name, loc, scl, c in (("halo", (0.0, 7.0, 1.5), (16, 11, 1), (0.03, 0.12, 0.30, 0.9)),
                              ("halo2", (0.3, 6.0, 0.2), (4.2, 3.6, 1), (0.30, 0.42, 0.55, 0.30)),
                              ("sky", (-2.0, 9.0, 9.0), (14, 6, 1), (0.10, 0.32, 0.55, 0.55))):
        o = flat(name, disc_h)
        o.location, o.scale, o.rotation_euler = loc, scl, (math.radians(90), 0, 0)
        o.color = c
        halos.append((o, c[3]))
    rays = []
    rnd = random.Random(11)
    for k in range(5):
        o = flat(f"ray{k}", disc_h)
        x0 = rnd.uniform(-6, 6)
        rays.append({"o": o, "x": x0, "y": rnd.uniform(7.5, 10.5), "w": rnd.uniform(0.25, 0.6), "ph": rnd.uniform(0, 6.3),
                     "tilt": rnd.uniform(-0.35, -0.15), "k": rnd.uniform(0.10, 0.22)})
    bokeh = []
    for k in range(34):
        o = flat(f"bokeh{k}", disc_b)
        bokeh.append({"o": o, "p": (rnd.uniform(-8, 8), rnd.uniform(5.0, 12.0), rnd.uniform(-4.0, 5.0)),
                      "r": rnd.uniform(0.10, 0.36), "ph": rnd.uniform(0, 6.28), "w": rnd.uniform(0.3, 1.0),
                      "c": rnd.choice([(0.35, 0.75, 1.0), (0.25, 0.60, 0.95), (0.45, 0.90, 0.95), (1.0, 0.70, 0.40)]),
                      "k": rnd.uniform(0.3, 1.0)})
    snow = []
    for k in range(210):
        L = (1.6, 3.6, 7.5)[k % 3]                 # world-fixed clouds at three scales
        o = obj(f"snow{k}", disc_d)
        o.visible_shadow = False
        o.visible_diffuse = False
        o.visible_glossy = False
        snow.append({"o": o, "L": L, "p": (rnd.uniform(-2.6, 2.6) * L, rnd.uniform(-1.4, 3.0) * L, rnd.uniform(-1.6, 1.6) * L),
                     "r": rnd.uniform(0.008, 0.020) * L ** 0.85, "ph": rnd.uniform(0, 6.28), "v": rnd.uniform(0.02, 0.06),
                     "k": rnd.uniform(0.4, 1.0)})

    # lights that follow the size (rig)
    def area(name, loc, rot, size, color, energy):
        ld = bpy.data.lights.new(name, "AREA")
        ld.size, ld.color, ld.energy, ld.shape = size, color, energy, "DISK"
        o = obj(name, ld, rig)
        o.location, o.rotation_euler = loc, rot
        return o
    lights = {
        "key": (area("key", (-2.4, -3.0, 3.4), (math.radians(48), 0, math.radians(-38)), 2.4, (1.0, 0.86, 0.70), 210), 210),
        "top": (area("top", (0.6, 0.4, 4.5), (0, 0, 0), 3.0, (0.55, 0.80, 1.0), 120), 120),
        "rim": (area("rim", (2.8, 2.8, 1.2), (math.radians(-70), 0, math.radians(-135)), 1.4, (0.40, 0.75, 1.0), 380), 380),
        "rim2": (area("rim2", (-2.6, 2.6, 0.4), (math.radians(-80), 0, math.radians(135)), 1.2, (0.55, 0.65, 1.0), 160), 160),
        "fill": (area("fill", (2.4, -2.6, -1.8), (math.radians(120), 0, math.radians(42)), 3.0, (0.20, 0.35, 0.70), 50), 50),
    }
    cd = bpy.data.cameras.new("cam")
    cd.lens = LENS
    cd.sensor_width = 36
    cd.sensor_fit = "HORIZONTAL"
    cd.dof.use_dof = True
    cd.clip_start = 0.05
    cam = obj("cam", cd)
    sc.camera = cam
    aim = obj("aim", None)
    c = cam.constraints.new("TRACK_TO")
    c.target = aim
    c.track_axis = "TRACK_NEGATIVE_Z"
    c.up_axis = "UP_Y"
    for b in bokeh + snow + [{"o": r["o"]} for r in rays]:
        cr = b["o"].constraints.new("COPY_ROTATION")
        cr.target = cam
    for o, _ in halos:
        o.constraints.new("COPY_ROTATION").target = cam
    w = sc.world or bpy.data.worlds.new("world")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.0015, 0.006, 0.016, 1)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
    return {"swim": swim, "shell": shell, "halves": halves, "septa": septa, "chl": chl, "ani": ani, "tents": tents,
            "rig": rig, "halos": halos, "rays": rays, "bokeh": bokeh, "snow": snow, "lights": lights, "cam": cam,
            "aim": aim, "mats": {"ext": m_ext, "nac": m_nac, "rim": m_rim, "soft": [m_hood, m_body]}}


# ------------------------------------------------------------------ animation state
def th_end(t):
    """aperture angle at time t (moves along the spiral during each growth)."""
    th = TL.TH[0]
    for j in range(8):
        p = (t - TL.T_GROW[j]) / TL.G_DUR
        if p <= 0:
            break
        th = lerp(TL.TH[j], TL.TH[j + 1], ease_out(p) if p < 1 else 1.0)
    return th


CAM_TAU = 0.45


def r_display(t):
    """aperture radius the camera frames: follows each growth with a lag."""
    r = 1.0
    for j in range(8):
        if t > TL.T_LAND[j]:
            r += (TL.SIZES[j + 1] - TL.SIZES[j]) / 64.0 * (1 - math.exp(-(t - TL.T_LAND[j]) / CAM_TAU))
    return r


TH_DOWN = -math.pi / 2 + 0.25                 # world angle of the aperture direction (slightly forward of down)
C_AP, C_PERP = 0.34, 0.24                    # visual centre offset from the coil centre (units of R)


def shell_matrix(t, the):
    """world matrix of the coil frame: the aperture stays at a fixed angle (the shell rolls back as it grows), and
    the visual centre of the shell stays near the origin."""
    R = float(Rof(the))
    spin = TH_DOWN - the
    a_ap = TH_DOWN
    cx = -R * (C_AP * math.cos(a_ap) + C_PERP * math.cos(a_ap - math.pi / 2))
    cy = -R * (C_AP * math.sin(a_ap) + C_PERP * math.sin(a_ap - math.pi / 2))
    # coil plane = world XZ, axis -> world -Y: rot X +90 deg
    M = Matrix.Rotation(math.radians(90), 4, "X") @ Matrix.Translation((cx, cy, 0)) @ Matrix.Rotation(spin, 4, "Z")
    return M


def swim_matrix(t):
    s = r_display(t)
    bob = 0.06 * s * math.sin(2 * math.pi * t / 4.0)
    turn = ease_io((t - TL.T_TURN0) / (TL.T_TURN1 - TL.T_TURN0))
    yaw = math.radians(lerp(-24, 0, turn)) + math.radians(3.0) * math.sin(2 * math.pi * t / 7.0) * (1 - turn)
    pitch = math.radians(2.5) * math.sin(2 * math.pi * t / 5.0 + 0.6) * (1 - 0.8 * turn)
    return Matrix.Translation((0, 0, bob)) @ Matrix.Rotation(yaw, 4, "Z") @ Matrix.Rotation(pitch, 4, "Y")


def camera_pose(t):
    """(target, distance, azimuth deg, elevation deg, fstop scale, size)."""
    s = r_display(t)
    vis = 2.56 * s                                     # visual height of the shell
    if t < TL.T_A1 + 0.5:
        x = ease_io(t / (TL.T_A1 + 0.5))
        frac, az, el = lerp(0.30, 0.46, x), lerp(-14, -6, x), lerp(12, 8, x)
    elif t < TL.T_TURN0:
        x = (t - TL.T_A1 - 0.5) / (TL.T_TURN0 - TL.T_A1 - 0.5)
        frac, az, el = lerp(0.46, 0.50, x), lerp(-6, 4, ease_io(x)), 8
    else:
        x = ease_io((t - TL.T_TURN0) / (TL.T_TURN1 - TL.T_TURN0))
        frac, az, el = lerp(0.50, 0.62, x), lerp(4, 2, x), lerp(8, 3, x)
        y = ease_io((t - TL.T_TURN1) / (TL.T_FADE1 - TL.T_TURN1))
        frac = lerp(frac, 0.67, y)
    d = vis / (frac * 2 * TANV)
    tgt = (0.12 * s, 0.0, 0.0)
    return tgt, d, az, el, s


def apply(S, t):
    the = th_end(t)
    R = float(Rof(the))
    S["swim"].matrix_basis = swim_matrix(t)
    S["shell"].matrix_basis = shell_matrix(t, the)
    for hs, o in S["halves"]:
        hs.update(the)
    D = TL.detail(t)
    lit = ease(t / 1.4)
    dis = clamp((t - TL.T_DIS0) / (TL.T_DIS1 - TL.T_DIS0))
    near = S["halves"][1][1]
    near.hide_render = dis >= 1.0
    for k in range(2):
        mt = S["mats"]["ext"][k].node_tree.nodes
        for i in range(5):
            mt[f"g{i}"].outputs[0].default_value = ease(D - (2.0 + i))
        mt["edge"].outputs[0].default_value = lerp(0.75, 0.10, ease(D / 5.0))
        mt["film_scale"].outputs[0].default_value = 1.0 * 2 ** (D * 0.55)
        mt["th_end"].outputs[0].default_value = the
        mt["glow"].outputs[0].default_value = 0.10 * lit
        for name in ("nac", "rim"):
            nn = S["mats"][name][k].node_tree.nodes
            nn["nacre_scale"].outputs[0].default_value = 2.0 * 2 ** (D * 0.45) / R
    for name in ("ext", "nac", "rim"):
        nn = S["mats"][name][1].node_tree.nodes
        nn["rinv"].outputs[0].default_value = 1.0 / (R * (1 + K))
        nn["rinv2"].outputs[0].default_value = 1.0 / R
        nn["front"].outputs[0].default_value = lerp(1.45, -0.25, ease_io(dis)) if dis > 0 else 2.0
        nn["edgek"].outputs[0].default_value = 14.0 * (dis > 0) * (1 - ease((dis - 0.85) / 0.15))
    # septa: laid when the aperture moves past them
    for i, o in enumerate(S["septa"]):
        o.hide_render = TL.SEPTA[i] > the - 0.05
    # chamber lights
    for i, c in enumerate(S["chl"]):
        u = (t - TL.T_LIT[i]) / 0.35
        e = ease(u)
        pulse = 1 + 0.6 * math.exp(-max(0.0, t - TL.T_LIT[i]) / 0.25) * (u > 0)
        swell = 1 + 0.45 * ease((t - TL.T_RES) / 0.4) * (1 - 0.4 * ease((t - TL.T_RES - 0.5) / 1.5))
        c["o"].data.energy = 64.0 * c["R"] ** 2 * e * pulse * swell
    rimg = 0.05 * ease((t - TL.T_LIT[0]) / 2.0)
    for name in ("nac", "rim"):
        S["mats"][name][0].node_tree.nodes["glow"].outputs[0].default_value = rimg * (2.0 if name == "rim" else 0.6)
    # the animal at the aperture
    c = R * np.array([math.cos(the), math.sin(the), 0.0])
    T = np.array([B * math.cos(the) - math.sin(the), B * math.sin(the) + math.cos(the), 0.0])
    T /= np.linalg.norm(T)
    N = np.array([T[1], -T[0], 0.0])                     # outward (venter)
    Za = -N
    Ya = np.cross(Za, T)
    Mf = Matrix(((T[0], Ya[0], Za[0], c[0]), (T[1], Ya[1], Za[1], c[1]), (T[2], Ya[2], Za[2], c[2]), (0, 0, 0, 1)))
    S["ani"].matrix_basis = Mf @ Matrix.Scale(R, 4)
    for sp, tb in S["tents"]:
        for q, (x, y, z, w_) in enumerate(tentacle_points(tb, t)):
            sp.points[q].co = (x, y, z, 1.0)
            sp.points[q].radius = w_
    for m in S["mats"]["soft"]:
        m.node_tree.nodes["glow"].outputs[0].default_value = 0.05 * lit
    # camera
    tgt, dist, az, el, s = camera_pose(t)
    a, e = math.radians(az), math.radians(el)
    cam, aim = S["cam"], S["aim"]
    aim.location = tgt
    cam.location = (tgt[0] + dist * math.sin(a) * math.cos(e), tgt[1] - dist * math.cos(a) * math.cos(e),
                    tgt[2] + dist * math.sin(e))
    cam.data.dof.focus_distance = dist - 0.2 * s
    cam.data.dof.aperture_fstop = 2.8 * s
    rig = S["rig"]
    rig.location = tgt
    rig.scale = (2.56 * s,) * 3
    key_k = 1.0 - 0.45 * ease((t - TL.T_DIS0) / 2.5)          # the inside light takes over in the cut-away
    for name, (o, e0) in S["lights"].items():
        o.data.energy = e0 * (2.56 * s) ** 2 * (0.25 + 0.75 * lit) * (key_k if name in ("key", "top", "fill") else 1.0)
    glow_in = ease((t - 0.1) / 2.4)
    for o, k in S["halos"]:
        o.color = (*o.color[:3], k * (0.25 + 0.75 * glow_in))
    for r in S["rays"]:
        o = r["o"]
        o.location = (r["x"] + 0.3 * math.sin(0.2 * t + r["ph"]), r["y"], 4.0)
        o.scale = (r["w"], 7.0, 1)
        o.rotation_mode = "XYZ"
        o.color = (0.45, 0.75, 1.0, r["k"] * (0.6 + 0.4 * math.sin(0.5 * t + r["ph"])) * glow_in)
    for b in S["bokeh"]:
        x, y, z = b["p"]
        b["o"].location = (x + 0.15 * math.sin(0.3 * t + b["ph"]), y, z + 0.12 * math.sin(0.25 * t + 2 * b["ph"]))
        b["o"].scale = (b["r"],) * 3
        tw = 0.75 + 0.25 * math.sin(b["w"] * t * 2.0 + b["ph"])
        b["o"].color = (*b["c"], 0.8 * b["k"] * tw * glow_in)
    for m_ in S["snow"]:
        x, y, z = m_["p"]
        L = m_["L"]
        zz = ((z + 1.6 * L - m_["v"] * L * t) % (3.2 * L)) - 1.6 * L          # sinks slowly
        m_["o"].location = (x + 0.06 * L * math.sin(0.4 * t + m_["ph"]), y + 0.04 * L * math.cos(0.3 * t + m_["ph"]), zz)
        m_["o"].scale = (m_["r"],) * 3
        m_["o"].color = (0.70, 0.86, 1.0, 1.6 * m_["k"] * (0.5 + 0.5 * math.sin(0.9 * t + m_["ph"])) ** 0.5 * glow_in)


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
        cy.samples = 160
    else:
        sc.render.resolution_x, sc.render.resolution_y = 640, 360
        cy.samples = 24
    sc.render.resolution_percentage = 100
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.02
    cy.max_bounces = 8
    cy.transparent_max_bounces = 24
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
    vs.exposure = 0.3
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
    sc = bpy.context.scene
    if a.res:
        sc.render.resolution_x, sc.render.resolution_y = map(int, a.res.split("x"))
    if os.environ.get("BTHREADS"):
        sc.render.threads_mode = "FIXED"
        sc.render.threads = int(os.environ["BTHREADS"])
    if a.samples:
        sc.cycles.samples = a.samples
    S = build()
    jobs = []
    if a.times:
        jobs = [(float(x), os.path.join(a.out, f"still_{a.mode}_{float(x):05.2f}.png")) for x in a.times.split(",")]
    elif a.frames:
        f0, f1 = map(int, a.frames.split(":"))
        jobs = [(f / TL.FPS, os.path.join(a.out, f"f_{f:04d}.png")) for f in range(f0, f1, a.stride)]
    for t, path in jobs:
        if os.path.exists(path) and a.frames:
            continue
        apply(S, t)
        sc.render.filepath = path + ".tmp.png"
        bpy.ops.render.render(write_still=True)
        os.replace(path + ".tmp.png", path)
        print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
