"""Sunflower teaser: Blender (bpy 4.5) scene + per-frame animation + render. No text on screen.

Run with the bpy venv (see CLAUDE.md):
  LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib /home/bchao/bulk/envs/bpy45/bin/python scene.py \
      --mode preview|final --times 0,6.2,12 | --frames 0:1230 [--stride N] [--out DIR] [--device CPU|GPU]
Frames go to DIR/f_0000.png (stills: DIR/still_<mode>_<t>.png).

Units: the first seed disc has radius 1 (latent side 64). The full head has radius 4 (side 256).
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

R = TL.R
R_END = R[-1]
LENS = 50.0
TANV = 18.0 * 9 / 16 / LENS
GOLD = math.pi * (3 - math.sqrt(5))          # 137.508 degrees
TILT, YAW = math.radians(55), math.radians(-25)
HC = Vector((0.0, 0.0, 36.0))                # hero head centre
PETAL_L, PETAL_W = 2.3, 0.62


# ------------------------------------------------------------------ helpers
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def ease_io(x):
    x = clamp(x)
    return 0.5 - 0.5 * math.cos(math.pi * x)


def ease_out(x):
    x = clamp(x)
    return 1 - (1 - x) ** 3


def back_out(x, s=1.5):
    x = clamp(x) - 1
    return 1 + (s + 1) * x ** 3 + s * x ** 2


def lerp(a, b, x):
    return a + (b - a) * x


def dome(r):
    return 0.30 * (1 - (np.asarray(r) / 4.4) ** 2)


def catmull(keys, t):
    """keys = [(t, (x, y, z)), ...] -> Catmull-Rom position at t (clamped)."""
    ts = [k[0] for k in keys]
    if t <= ts[0]:
        return Vector(keys[0][1])
    if t >= ts[-1]:
        return Vector(keys[-1][1])
    i = max(j for j in range(len(ts) - 1) if ts[j] <= t)
    p = [Vector(keys[max(0, min(len(keys) - 1, i + d))][1]) for d in (-1, 0, 1, 2)]
    u = (t - ts[i]) / (ts[i + 1] - ts[i])
    u2, u3 = u * u, u * u * u
    return 0.5 * ((2 * p[1]) + (-p[0] + p[2]) * u + (2 * p[0] - 5 * p[1] + 4 * p[2] - p[3]) * u2 +
                  (-p[0] + 3 * p[1] - 3 * p[2] + p[3]) * u3)


M_HEAD = Matrix.Translation(HC) @ Matrix.Rotation(YAW, 4, "Z") @ Matrix.Rotation(TILT, 4, "X")
NORMAL = (M_HEAD.to_3x3() @ Vector((0, 0, 1))).normalized()


def spin(t):
    """slow turn of the seed head about its normal (degrees); a little faster over the top-down view."""
    return math.radians(1.2 * t + 10.0 * ease_io((t - TL.T_TOP0 + 0.5) / 3.0))


def m_spin(t):
    return M_HEAD @ Matrix.Rotation(spin(t), 4, "Z")


# ------------------------------------------------------------------ seeds (phyllotaxis)
D0 = math.sqrt(math.pi / (0.866 * 89))       # seed spacing in the first disc (89 seeds)
K0 = 89
A_OUT = 2 * math.pi / (3 * 0.866 * D0 ** 2 * 1.0)


def seed_table():
    """per seed: r, theta, spacing d, stage j, birth time, pop duration. Spacing d0 inside radius 1,
    d0 / sqrt(r) outside, so the outer seeds are finer."""
    rs, ths, ds, js = [], [], [], []
    k = 0
    while True:
        if k < K0:
            r = math.sqrt((k + 0.5) * 0.866 * D0 ** 2 / math.pi)
        else:
            r = (1.0 + (k - K0) / A_OUT) ** (1 / 3)
        d = D0 * min(1.0, r ** -0.5)
        if r + 0.45 * d > R_END:
            break
        j = next(i for i in range(12) if r + 0.45 * d <= R[i] + 1e-9)
        rs.append(r), ths.append(k * GOLD), ds.append(d), js.append(j)
        k += 1
    rs, ths, ds, js = map(np.asarray, (rs, ths, ds, js))
    born = np.zeros(len(rs))
    dur = np.zeros(len(rs))
    m0 = js == 0
    n0 = m0.sum()
    born[m0] = TL.T_SEED0 + (TL.T_SEED1 - TL.T_SEED0) * (np.arange(n0) / n0) ** 0.9
    dur[m0] = 0.35
    for j in range(1, 12):
        m = js == j
        x = (rs[m] - R[j - 1]) / (R[j] - R[j - 1])
        born[m] = TL.T_LAND[j - 1] - TL.G_LEAD + 0.20 * np.clip(x, 0, 1)
        dur[m] = 0.20
    return rs, ths, ds, js, born, dur


SEED = seed_table()
NSEED = len(SEED[0])


def seed_template(nu=8):
    vs = [(0.0, 0.0, 1.0)]
    for ph in (38, 72, 98):
        p = math.radians(ph)
        for a in range(nu):
            al = 2 * math.pi * (a + 0.5 * (ph == 72)) / nu
            vs.append((math.sin(p) * math.cos(al), math.sin(p) * math.sin(al), math.cos(p)))
    fs = [(0, 1 + a, 1 + (a + 1) % nu) for a in range(nu)]
    for ring in range(2):
        b0, b1 = 1 + ring * nu, 1 + (ring + 1) * nu
        for a in range(nu):
            fs.append((b0 + a, b1 + a, b1 + (a + 1) % nu, b0 + (a + 1) % nu))
    return np.asarray(vs, float), fs


TPL_V, TPL_F = seed_template()
NV = len(TPL_V)


def seed_offsets():
    rs, ths, ds = SEED[0], SEED[1], SEED[2]
    sc = np.stack([0.54 * ds, 0.54 * ds, 0.40 * ds], 1)            # radial, tangential, height
    v = TPL_V[None] * sc[:, None]                                  # (N, NV, 3)
    c, s = np.cos(ths), np.sin(ths)
    off = np.empty_like(v)
    off[..., 0] = v[..., 0] * c[:, None] - v[..., 1] * s[:, None]
    off[..., 1] = v[..., 0] * s[:, None] + v[..., 1] * c[:, None]
    off[..., 2] = v[..., 2]
    ctr = np.stack([rs * c, rs * s, dome(rs) - 0.10 * ds], 1)
    return off, ctr


OFF, CTR = seed_offsets()
RNG = np.random.default_rng(5)
VAR = RNG.uniform(0.75, 1.25, NSEED)


def mature_color(r):
    """olive-green centre, dark brown middle, near-black purple-brown outside."""
    a = np.clip(r / 0.9, 0, 1)[:, None]
    b = np.clip((r - 1.0) / 2.5, 0, 1)[:, None]
    olive, brown, dark = np.array([0.26, 0.24, 0.05]), np.array([0.10, 0.05, 0.022]), np.array([0.055, 0.025, 0.02])
    return (olive * (1 - a) + brown * a) * (1 - b) + dark * b


MATURE = mature_color(SEED[0]) * VAR[:, None]
FRESH = np.array([1.0, 0.66, 0.10])


def seed_state(t):
    """per seed scale g (0 = not born) and colour."""
    born, dur = SEED[4], SEED[5]
    u = np.clip((t - born) / dur, 0, 1)
    x = u - 1
    g = np.where(u > 0, 1 + 2.2 * x ** 3 + 1.2 * x ** 2, 0.0)       # back-out pop
    age = np.clip((t - born - dur) / 1.6, 0, 1)
    fw = (1 - age) ** 1.4 * (u > 0)
    jl = TL.landed(t)                                             # the newest ring keeps a little pollen gold
    fw = np.maximum(fw, 0.42 * (SEED[3] == jl) * (u > 0) * (jl > 0))
    col = MATURE * (1 - fw[:, None]) + FRESH * fw[:, None] * (0.85 + 0.3 * VAR[:, None] - 0.15)
    return g, col


def base_radius(t):
    """receptacle radius: steps out with each ring, slightly ahead of its seeds."""
    r = R[0] * ease_out((t - TL.T_SEED0 + 0.2) / 2.6) ** 0.5 if t < TL.T_SEED1 else R[0]
    for j, tl in enumerate(TL.T_LAND):
        r += (R[j + 1] - R[j]) * ease_out((t - tl + TL.G_LEAD + 0.04) / 0.28)
    return max(r, 0.12)


# ------------------------------------------------------------------ materials
def node(nt, kind, **kw):
    n = nt.nodes.new(kind)
    for k, v in kw.items():
        setattr(n, k, v)
    return n


def principled(name, rgb, rough=0.5, sss=0.0, sheen=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*rgb, 1)
    p.inputs["Roughness"].default_value = rough
    if sss:
        p.inputs["Subsurface Weight"].default_value = sss
        p.inputs["Subsurface Radius"].default_value = (0.3, 0.15, 0.05)
        p.inputs["Subsurface Scale"].default_value = 0.2
    if sheen:
        p.inputs["Sheen Weight"].default_value = sheen
    return m


def add_haze(m, dist, color=(1.0, 0.72, 0.45), strength=1.0):
    """mix the surface toward a warm haze with camera distance (cheap aerial perspective)."""
    nt = m.node_tree
    out = nt.nodes["Material Output"]
    src = out.inputs["Surface"].links[0].from_socket
    cd = node(nt, "ShaderNodeCameraData")
    dv = node(nt, "ShaderNodeMath", operation="DIVIDE")
    dv.inputs[1].default_value = dist
    nt.links.new(cd.outputs["View Distance"], dv.inputs[0])
    ex = node(nt, "ShaderNodeMath", operation="EXPONENT")
    ng = node(nt, "ShaderNodeMath", operation="MULTIPLY")
    ng.inputs[1].default_value = -1.0
    nt.links.new(dv.outputs[0], ng.inputs[0])
    nt.links.new(ng.outputs[0], ex.inputs[0])
    inv = node(nt, "ShaderNodeMath", operation="SUBTRACT")
    inv.inputs[0].default_value = 1.0
    nt.links.new(ex.outputs[0], inv.inputs[1])
    em = node(nt, "ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1)
    em.inputs["Strength"].default_value = strength
    mx = node(nt, "ShaderNodeMixShader")
    nt.links.new(inv.outputs[0], mx.inputs[0])
    nt.links.new(src, mx.inputs[1])
    nt.links.new(em.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], out.inputs["Surface"])
    return m


def mat_seed():
    m = principled("seed", (0.1, 0.05, 0.02), rough=0.48, sheen=0.35)
    nt = m.node_tree
    a = node(nt, "ShaderNodeAttribute", attribute_name="col")
    nt.links.new(a.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
    return m


def mat_noise(name, c0, c1, scale, rough, sss=0.0, haze=0.0):
    m = principled(name, c0, rough, sss)
    nt = m.node_tree
    nz = node(nt, "ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = scale
    nz.inputs["Detail"].default_value = 6.0
    rp = node(nt, "ShaderNodeValToRGB")
    rp.color_ramp.elements[0].color = (*c0, 1)
    rp.color_ramp.elements[1].color = (*c1, 1)
    nt.links.new(nz.outputs["Fac"], rp.inputs["Fac"])
    nt.links.new(rp.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
    if haze:
        add_haze(m, haze)
    return m


def mat_petal(name, haze=0.0):
    """warm yellow petal with a soft translucent glow (lit from behind it shines)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    tc = node(nt, "ShaderNodeTexCoord")
    sep = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    rp = node(nt, "ShaderNodeValToRGB")
    rp.color_ramp.elements[0].color = (0.95, 0.38, 0.02, 1)
    rp.color_ramp.elements[1].color = (1.0, 0.80, 0.10, 1)
    rp.color_ramp.elements[0].position = 0.05
    rp.color_ramp.elements[1].position = 0.55
    nt.links.new(sep.outputs["X"], rp.inputs["Fac"])
    nt.links.new(rp.outputs["Color"], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.45
    p.inputs["Sheen Weight"].default_value = 0.4
    tl = node(nt, "ShaderNodeBsdfTranslucent")
    nt.links.new(rp.outputs["Color"], tl.inputs["Color"])
    mx = node(nt, "ShaderNodeMixShader")
    mx.inputs[0].default_value = 0.32
    out = nt.nodes["Material Output"]
    nt.links.new(p.outputs[0], mx.inputs[1])
    nt.links.new(tl.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], out.inputs["Surface"])
    if haze:
        add_haze(m, haze)
    return m


def mat_stripes():
    """bee body: yellow and black bands along local x, soft and fuzzy."""
    m = principled("bee_body", (1, 0.7, 0.1), rough=0.75, sheen=1.0)
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    tc = node(nt, "ShaderNodeTexCoord")
    sep = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs[0])
    mul = node(nt, "ShaderNodeMath", operation="MULTIPLY")
    mul.inputs[1].default_value = 38.0
    nt.links.new(sep.outputs["X"], mul.inputs[0])
    sn = node(nt, "ShaderNodeMath", operation="SINE")
    nt.links.new(mul.outputs[0], sn.inputs[0])
    mr = node(nt, "ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = -0.25
    mr.inputs["From Max"].default_value = 0.25
    nt.links.new(sn.outputs[0], mr.inputs["Value"])
    rp = node(nt, "ShaderNodeValToRGB")
    rp.color_ramp.elements[0].color = (0.02, 0.015, 0.01, 1)
    rp.color_ramp.elements[1].color = (1.0, 0.68, 0.06, 1)
    nt.links.new(mr.outputs["Result"], rp.inputs["Fac"])
    nt.links.new(rp.outputs["Color"], p.inputs["Base Color"])
    p.inputs["Sheen Tint"].default_value = (1.0, 0.85, 0.5, 1)
    return m


def mat_wing():
    m = bpy.data.materials.new("wing")
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (0.9, 0.95, 1.0, 1)
    p.inputs["Roughness"].default_value = 0.08
    p.inputs["Alpha"].default_value = 0.35
    p.inputs["Coat Weight"].default_value = 0.6
    p.inputs["Thin Film Thickness"].default_value = 420.0 if "Thin Film Thickness" in p.inputs else 0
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


# ------------------------------------------------------------------ meshes
def mesh_from(name, verts, faces, smooth=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces])
    me.update()
    if smooth:
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    return me


def link(name, me, parent=None, mat=None):
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    if mat is not None and me is not None and len(me.materials) == 0:
        me.materials.append(mat)
    if parent is not None:
        o.parent = parent
    return o


def polar_grid(nr, na, f):
    """disc of nr rings x na segments; f(u, a) -> (x, y, z) with u in 0..1 from the centre out."""
    vs = [f(0.0, 0.0)]
    for i in range(1, nr + 1):
        for a in range(na):
            vs.append(f(i / nr, 2 * math.pi * a / na))
    fs = [(0, 1 + a, 1 + (a + 1) % na) for a in range(na)]
    for i in range(nr - 1):
        b0, b1 = 1 + i * na, 1 + (i + 1) * na
        for a in range(na):
            fs.append((b0 + a, b1 + a, b1 + (a + 1) % na, b0 + (a + 1) % na))
    return vs, fs


def petal_mesh(name, L=PETAL_L, W=PETAL_W, nl=14, nw=5):
    """petal along +x from the hinge at the origin: pointed oval, cupped across, tip curls down a little."""
    vs, fs = [], []
    for i in range(nl + 1):
        u = i / nl
        half = W * 0.5 * (math.sin(math.pi * min(1.0, u * 1.08)) ** 0.75) * (1 - 0.25 * u) + 0.02
        for j in range(nw + 1):
            v = 2 * j / nw - 1
            x = L * u
            y = half * v
            z = 0.10 * W * (v * v) - 0.18 * L * u * u + 0.05 * math.sin(math.pi * u)
            vs.append((x, y, z))
    for i in range(nl):
        for j in range(nw):
            a = i * (nw + 1) + j
            fs.append((a, a + nw + 1, a + nw + 2, a + 1))
    return mesh_from(name, vs, fs)


def leaf_mesh(name, L=7.0, W=4.6, nl=12, nw=8):
    """heart-shaped leaf along +x, droops at the tip."""
    vs, fs = [], []
    for i in range(nl + 1):
        u = i / nl
        half = W * 0.5 * math.sin(math.pi * (u ** 0.8)) * (1 - 0.15 * u) + 0.01
        for j in range(nw + 1):
            v = 2 * j / nw - 1
            vs.append((L * u, half * v, 0.25 * W * v * v * (1 - u) * 0.4 - 0.45 * L * u * u + 0.6 * u))
    for i in range(nl):
        for j in range(nw):
            a = i * (nw + 1) + j
            fs.append((a, a + nw + 1, a + nw + 2, a + 1))
    return mesh_from(name, vs, fs)


def bowl_verts(rb, na=96, nr=10):
    """green back of the head: from the rim (radius rb) curving back to the stem."""
    zr = float(dome(rb)) - 0.06
    vs = []
    for i in range(nr + 1):
        u = i / nr
        r = lerp(rb * 1.01, 0.42, math.sin(0.5 * math.pi * u) ** 1.2)
        z = zr - (0.28 * rb + 0.35) * (1 - math.cos(0.5 * math.pi * u)) - 0.08 * math.sin(math.pi * u)
        for a in range(na):
            al = 2 * math.pi * a / na
            vs.append((r * math.cos(al), r * math.sin(al), z))
    return vs, na, nr


def stem_mesh(name, top, r0=0.62, r1=0.42, na=14, nseg=24):
    """slightly curved stem from the ground (0, 0, 0) to `top` (local)."""
    vs, fs = [], []
    top = Vector(top)
    for i in range(nseg + 1):
        u = i / nseg
        c = Vector((top.x * u ** 2, top.y * u ** 1.5 + 0.8 * math.sin(math.pi * u), top.z * u))
        r = lerp(r0, r1, u)
        for a in range(na):
            al = 2 * math.pi * a / na
            vs.append((c.x + r * math.cos(al), c.y + r * math.sin(al), c.z))
    for i in range(nseg):
        for a in range(na):
            b = i * na
            fs.append((b + a, b + (a + 1) % na, b + na + (a + 1) % na, b + na + a))
    return vs, fs


# ------------------------------------------------------------------ scene
def build(mode):
    sc = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)

    head = bpy.data.objects.new("head", None)
    sc.collection.objects.link(head)
    head.matrix_world = M_HEAD
    spn = bpy.data.objects.new("spin", None)
    sc.collection.objects.link(spn)
    spn.parent = head

    # seeds: one mesh, vertices rewritten every frame
    faces = []
    for s in range(NSEED):
        b = s * NV
        faces += [tuple(b + i for i in f) for f in TPL_F]
    verts = (CTR[:, None] + OFF).reshape(-1, 3)
    me = mesh_from("seeds", verts, faces)
    me.color_attributes.new("col", "FLOAT_COLOR", "POINT")
    seeds = link("seeds", me, spn, mat_seed())
    rec_m = mat_noise("receptacle", (0.035, 0.018, 0.010), (0.08, 0.04, 0.02), 30.0, 0.7)
    vs, fs = polar_grid(24, 96, lambda u, a: (u * math.cos(a), u * math.sin(a), 0.0))
    rec = link("receptacle", mesh_from("receptacle", vs, fs), spn, rec_m)
    bv, na, nr = bowl_verts(1.0)
    bf = []
    for i in range(nr):
        for a in range(na):
            b0, b1 = i * na, (i + 1) * na
            bf.append((b0 + a, b0 + (a + 1) % na, b1 + (a + 1) % na, b1 + a))
    green = mat_noise("bowl", (0.10, 0.22, 0.04), (0.20, 0.34, 0.07), 6.0, 0.55, sss=0.1)
    bowl = link("bowl", mesh_from("bowl", bv, bf), spn, green)

    # petals: 55 at the rim (golden-angle order), two rows
    pm = petal_mesh("petal")
    petal_mat = mat_petal("petal")
    pm.materials.append(petal_mat)
    petals = []
    for k in range(55):
        o = link(f"petal{k}", pm, spn)
        petals.append({"o": o, "a": k * GOLD, "row": k % 2, "g": (k * 8) // 55,
                       "len": 0.92 + 0.16 * ((k * 0.618) % 1), "tw": math.radians(((k * 37) % 11) - 5)})
    # bracts: small green pointed leaves under the petals
    bm_ = petal_mesh("bract", L=1.1, W=0.55)
    bm_.materials.append(green)
    bracts = []
    for k in range(21):
        o = link(f"bract{k}", bm_, spn)
        bracts.append({"o": o, "a": k * 2 * math.pi / 21 + 0.07})

    # stem and leaves of the hero (world)
    stem_m = mat_noise("stem", (0.14, 0.26, 0.05), (0.22, 0.36, 0.08), 3.0, 0.6, sss=0.05, haze=260)
    back = HC - NORMAL * 0.9
    vs, fs = stem_mesh("stem", (back.x, back.y, back.z))
    stem = link("stem", mesh_from("stem", vs, fs), None, stem_m)
    leaf_m = mat_noise("leaf", (0.08, 0.20, 0.03), (0.16, 0.32, 0.06), 4.0, 0.5, sss=0.15, haze=260)
    lm = leaf_mesh("leaf")
    lm.materials.append(leaf_m)
    for k, (h, az) in enumerate(((0.42, 30), (0.58, 200), (0.72, 110), (0.84, 290))):
        o = link(f"leaf{k}", lm, None)
        o.location = (back.x * h * h, back.y * h ** 1.5 + 0.8 * math.sin(math.pi * h), back.z * h)
        o.rotation_euler = (math.radians(-8), math.radians(-12), math.radians(az))
        o.scale = (1.0 - 0.3 * h,) * 3

    # field: simplified sunflowers (shared meshes), all facing the same way
    field_head = build_field_head(petal_mat)
    fstem_v, fstem_f = stem_mesh("fstem", (0.0, 1.2, 33.0))
    fstem = mesh_from("fstem", fstem_v, fstem_f)
    fstem.materials.append(stem_m)
    rnd = random.Random(11)
    field = []
    for row in range(26):
        y = -12 + row * 13.0 + rnd.uniform(-2, 2)
        for col in range(-14, 15):
            x = col * 11.5 + (row % 2) * 5.7 + rnd.uniform(-2.5, 2.5)
            if abs(x) < 13 and -16 < y < 12:
                continue                                          # room for the hero
            if y < -2 and x < 25:
                continue                                          # keep the camera side open
            hz = rnd.uniform(29, 41)
            s = rnd.uniform(0.75, 1.05)
            yaw = YAW + math.radians(rnd.uniform(-14, 14))
            tilt = TILT + math.radians(rnd.uniform(-12, 10))
            Mh = Matrix.Translation((x, y, hz)) @ Matrix.Rotation(yaw, 4, "Z") @ Matrix.Rotation(tilt, 4, "X") \
                @ Matrix.Scale(s, 4)
            o = link(f"fh{row}_{col}", field_head)
            o.matrix_world = Mh
            n = (Mh.to_3x3().normalized() @ Vector((0, 0, 1))).normalized()
            b = Vector((x, y, hz)) - n * 0.9 * s
            st = link(f"fs{row}_{col}", fstem)
            st.location = (b.x, b.y - 1.2 * s, 0)
            st.scale = (s, s, b.z / 33.0)
            if rnd.random() < 0.5:
                lf = link(f"fl{row}_{col}", lm)
                lf.location = (b.x, b.y - 0.6, b.z * rnd.uniform(0.45, 0.75))
                lf.rotation_euler = (math.radians(-8), math.radians(-12), rnd.uniform(0, 6.28))
                lf.scale = (s * 0.8,) * 3
            field.append(o)

    # ground
    bpy.ops.mesh.primitive_plane_add(size=6000, location=(0, 0, 0))
    ground = bpy.context.object
    ground.data.materials.append(mat_noise("ground", (0.05, 0.08, 0.02), (0.13, 0.12, 0.04), 0.08, 0.9, haze=300))

    # bee
    bee = build_bee()

    # lights: low warm sun from the front left, a soft blue-violet sky fill
    sund = bpy.data.lights.new("sun", "SUN")
    sund.energy = 4.2
    sund.color = (1.0, 0.70, 0.42)
    sund.angle = math.radians(2.5)
    sun = link("sun", sund)
    sdir = Vector((-0.80, -0.50, 0.17)).normalized()             # direction toward the sun
    sun.rotation_euler = sdir.to_track_quat("Z", "Y").to_euler()
    rimd = bpy.data.lights.new("rim", "SUN")
    rimd.energy = 1.6
    rimd.color = (1.0, 0.62, 0.32)
    rimd.angle = math.radians(6)
    rim = link("rim", rimd)
    rim.rotation_euler = Vector((0.55, 0.75, 0.30)).normalized().to_track_quat("Z", "Y").to_euler()

    # world: custom golden-hour sky (warm horizon, sun glow, soft blue top)
    w = sc.world or bpy.data.worlds.new("world")
    sc.world = w
    w.use_nodes = True
    nt = w.node_tree
    bg = nt.nodes["Background"]
    tc = node(nt, "ShaderNodeTexCoord")
    sep = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    rp = node(nt, "ShaderNodeValToRGB")
    els = rp.color_ramp.elements
    els[0].position, els[0].color = 0.0, (0.30, 0.20, 0.12, 1)
    els[1].position, els[1].color = 0.62, (0.22, 0.30, 0.55, 1)
    e2 = els.new(0.08)
    e2.color = (1.0, 0.58, 0.28, 1)
    e3 = els.new(0.22)
    e3.color = (0.85, 0.55, 0.45, 1)
    mr = node(nt, "ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = -0.15
    mr.inputs["From Max"].default_value = 1.0
    nt.links.new(sep.outputs["Z"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], rp.inputs["Fac"])
    gl = node(nt, "ShaderNodeVectorMath", operation="DOT_PRODUCT")
    gl.inputs[1].default_value = tuple(Vector((-0.55, 0.83, 0.06)).normalized())   # visible sun glow, upper left
    nt.links.new(tc.outputs["Generated"], gl.inputs[0])
    mx0 = node(nt, "ShaderNodeMath", operation="MAXIMUM")
    mx0.inputs[1].default_value = 0.0
    nt.links.new(gl.outputs["Value"], mx0.inputs[0])
    pw = node(nt, "ShaderNodeMath", operation="POWER")
    pw.inputs[1].default_value = 18.0
    nt.links.new(mx0.outputs[0], pw.inputs[0])
    pw2 = node(nt, "ShaderNodeMath", operation="POWER")
    pw2.inputs[1].default_value = 400.0
    nt.links.new(mx0.outputs[0], pw2.inputs[0])
    gsum = node(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
    gsum.inputs[1].default_value = 1.6
    nt.links.new(pw.outputs[0], gsum.inputs[0])
    mul2 = node(nt, "ShaderNodeMath", operation="MULTIPLY")
    mul2.inputs[1].default_value = 6.0
    nt.links.new(pw2.outputs[0], mul2.inputs[0])
    nt.links.new(mul2.outputs[0], gsum.inputs[2])
    glc = node(nt, "ShaderNodeMix", data_type="RGBA", blend_type="ADD")
    glc.inputs["Factor"].default_value = 1.0
    sc_ = node(nt, "ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
    sc_.inputs["Factor"].default_value = 1.0
    sc_.inputs[7].default_value = (1.0, 0.62, 0.30, 1)
    nt.links.new(gsum.outputs[0], sc_.inputs[6])
    nt.links.new(rp.outputs["Color"], glc.inputs[6])
    nt.links.new(sc_.outputs[2], glc.inputs[7])
    nt.links.new(glc.outputs[2], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 1.0

    # bokeh discs (camera-facing, additive) and pollen motes fixed in the world
    bpy.ops.mesh.primitive_plane_add(size=2)
    disc = bpy.context.object.data
    bpy.data.objects.remove(bpy.context.object, do_unlink=True)
    disc_b = disc.copy()
    disc_b.materials.append(mat_glow("bokeh", 0.74, 1.0))
    disc_d = disc.copy()
    disc_d.materials.append(mat_glow("dust", 0.0, 1.0, gauss=True))
    rnd = random.Random(7)
    bokeh, dust = [], []
    for k in range(34):
        o = link(f"bokeh{k}", disc_b)
        o.visible_shadow = o.visible_diffuse = o.visible_glossy = False
        bokeh.append({"o": o, "p": Vector((rnd.uniform(-16, 16), rnd.uniform(2, 22), rnd.uniform(-14, -5))),
                      "r": rnd.uniform(0.35, 1.0), "ph": rnd.uniform(0, 6.28), "w": rnd.uniform(0.3, 1.0),
                      "c": rnd.choice([(1.0, 0.62, 0.22), (1.0, 0.75, 0.35), (1.0, 0.52, 0.18), (0.95, 0.80, 0.45)]),
                      "k": rnd.uniform(0.4, 1.0)})
    for k in range(160):
        L = (1.0, 2.0, 4.0)[k % 3]
        o = link(f"dust{k}", disc_d)
        o.visible_shadow = o.visible_diffuse = o.visible_glossy = False
        dust.append({"o": o, "L": L, "p": (rnd.uniform(-2.2, 2.2) * L, rnd.uniform(-2.2, 2.2) * L, rnd.uniform(0.2, 2.5) * L),
                     "r": rnd.uniform(0.008, 0.016) * L ** 0.8, "ph": rnd.uniform(0, 6.28), "v": rnd.uniform(0.04, 0.09)})

    # camera
    cd = bpy.data.cameras.new("cam")
    cd.lens = LENS
    cd.sensor_width = 36
    cd.sensor_fit = "HORIZONTAL"
    cd.dof.use_dof = True
    cd.dof.aperture_blades = 7
    cd.clip_start = 0.02
    cd.clip_end = 5000
    cam = link("cam", cd)
    sc.camera = cam
    aim = bpy.data.objects.new("aim", None)
    sc.collection.objects.link(aim)
    c = cam.constraints.new("TRACK_TO")
    c.target = aim
    c.track_axis = "TRACK_NEGATIVE_Z"
    c.up_axis = "UP_Y"
    for b in bokeh + dust:
        cr = b["o"].constraints.new("COPY_ROTATION")
        cr.target = cam
    return {"seeds": seeds, "rec": rec, "bowl": bowl, "spin": spn, "petals": petals, "bracts": bracts, "bee": bee,
            "bokeh": bokeh, "dust": dust, "cam": cam, "aim": aim, "sun": sun, "rim": rim, "field": field}


def build_field_head(petal_mat):
    """low-detail sunflower head at hero scale (radius 4): domed seed disc, petals, green back. One mesh."""
    vs, fs = polar_grid(16, 72, lambda u, a: (4 * u * math.cos(a), 4 * u * math.sin(a), float(dome(4 * u)) + 0.02 *
                                             math.sin(40 * u + 9 * a)))
    disc_m = mat_noise("fdisc", (0.03, 0.015, 0.01), (0.12, 0.06, 0.02), 9.0, 0.7, haze=260)
    me = mesh_from("fhead", vs, fs)
    me.materials.append(disc_m)
    # petals as one more mesh joined through bmesh
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(me)
    pm = petal_mesh("fpetal_tmp", nl=6, nw=2)
    for k in range(34):
        a = k * GOLD
        M = Matrix.Rotation(a, 4, "Z") @ Matrix.Translation((3.85 + 0.12 * (k % 2), 0, float(dome(4.0)) - 0.05)) \
            @ Matrix.Rotation(math.radians(6 - 10 * (k % 2)), 4, "Y")
        tmp = pm.copy()
        tmp.transform(M)
        n0 = len(bm.faces)
        bm.from_mesh(tmp)
        for f in list(bm.faces)[n0:]:
            f.material_index = 1
        bpy.data.meshes.remove(tmp)
    bv, na, nr = bowl_verts(4.0, na=48, nr=5)
    vb = [bm.verts.new(v) for v in bv]
    for i in range(nr):
        for a in range(na):
            b0, b1 = i * na, (i + 1) * na
            f = bm.faces.new((vb[b0 + a], vb[b0 + (a + 1) % na], vb[b1 + (a + 1) % na], vb[b1 + a]))
            f.material_index = 2
    bm.to_mesh(me)
    bm.free()
    bpy.data.meshes.remove(pm)
    fpet = petal_mat.copy()
    add_haze(fpet, 260)
    me.materials.append(fpet)
    me.materials.append(mat_noise("fbowl", (0.10, 0.22, 0.04), (0.20, 0.34, 0.07), 6.0, 0.55, haze=260))
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    return me


def build_bee():
    """cute round bee about 0.45 long: striped body, black head, big glossy eyes, two wings, antennae."""
    sc = bpy.context.scene
    root = bpy.data.objects.new("bee", None)
    sc.collection.objects.link(root)

    def sphere(name, r, loc, scale, mat, seg=24):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=r, segments=seg, ring_count=seg // 2, location=loc)
        o = bpy.context.object
        o.name = name
        o.scale = scale
        bpy.ops.object.shade_smooth()
        o.data.materials.append(mat)
        o.parent = root
        return o
    sphere("bee_body", 0.12, (-0.03, 0, 0), (1.55, 1.0, 1.0), mat_stripes())
    black = principled("bee_black", (0.015, 0.012, 0.01), rough=0.6, sheen=0.8)
    sphere("bee_head", 0.085, (0.17, 0, 0.02), (1, 1, 1), black)
    eye = principled("bee_eye", (0.01, 0.01, 0.015), rough=0.05)
    eye.node_tree.nodes["Principled BSDF"].inputs["Coat Weight"].default_value = 1.0
    sphere("bee_eye_l", 0.034, (0.225, 0.05, 0.045), (1, 1, 1.1), eye, 16)
    sphere("bee_eye_r", 0.034, (0.225, -0.05, 0.045), (1, 1, 1.1), eye, 16)
    white = principled("bee_shine", (1, 1, 1), rough=0.2)
    sphere("bee_glint_l", 0.009, (0.252, 0.062, 0.062), (1, 1, 1), white, 8)
    sphere("bee_glint_r", 0.009, (0.252, -0.038, 0.062), (1, 1, 1), white, 8)
    sphere("bee_sting", 0.03, (-0.215, 0, -0.005), (1.4, 0.8, 0.8), black, 12)
    for s, nm in ((1, "l"), (-1, "r")):
        bpy.ops.mesh.primitive_cylinder_add(radius=0.006, depth=0.12, location=(0.22, 0.03 * s, 0.13))
        a = bpy.context.object
        a.name = f"bee_ant_{nm}"
        a.rotation_euler = (math.radians(-25 * s), math.radians(30), 0)
        a.data.materials.append(black)
        a.parent = root
        sphere(f"bee_antip_{nm}", 0.014, (0.25, 0.055 * s, 0.185), (1, 1, 1), black, 8)
    wm = mat_wing()
    vs, fs = polar_grid(4, 20, lambda u, a: (0.07 * u * math.cos(a), 0.13 + 0.13 * u * math.sin(a), 0.0))
    wme = mesh_from("wing", vs, fs, smooth=False)
    wme.materials.append(wm)
    wings = []
    for s, nm in ((1, "l"), (-1, "r")):
        hinge = bpy.data.objects.new(f"bee_hinge_{nm}", None)
        sc.collection.objects.link(hinge)
        hinge.parent = root
        hinge.location = (0.0, 0.035 * s, 0.10)
        w = link(f"bee_wing_{nm}", wme, hinge)
        w.scale = (1, s, 1)
        wings.append((hinge, s))
    return {"root": root, "wings": wings}


# ------------------------------------------------------------------ animation
CAM_TAU = 0.45


def r_display(t):
    """head radius the camera frames: it follows each growth with a lag, so every ring first looks bigger."""
    r = R[0]
    for j, tl in enumerate(TL.T_LAND):
        if t > tl - 0.15:
            r += (R[j + 1] - R[j]) * (1 - math.exp(-(t - tl + 0.15) / CAM_TAU))
    return r


def local_cam(t):
    """camera in the head frame: (distance, azimuth deg, elevation deg above the head plane, frame radius)."""
    if t < TL.T_LAND[0]:
        x = ease_io(t / TL.T_LAND[0])
        fr = lerp(0.95, 1.30, x)
        return fr, lerp(-28, -12, x), lerp(32, 38, x), fr
    if t < TL.T_C0:
        x = (t - TL.T_LAND[0]) / (TL.T_C0 - TL.T_LAND[0])
        fr = 1.30 * r_display(t)
        return fr, lerp(-12, 10, ease_io(x)), lerp(38, 46, ease_io(x)), fr
    fr_c = 1.30 * r_display(TL.T_C0)
    fr_top = (R_END + PETAL_L) * 1.06
    x = ease_io((t - TL.T_C0) / (TL.T_TOP0 + 0.3 - TL.T_C0))
    el = lerp(46, 89.0, x)
    fr = lerp(fr_c, fr_top, ease_io((t - TL.T_C0) / (TL.T_TOP0 - TL.T_C0)))
    fr *= 1 - 0.04 * ease_io((t - TL.T_TOP0) / (TL.T_E0 - TL.T_TOP0))
    return fr, lerp(10, 18, x), el, fr


FINAL_CAM = Vector((-14.0, -84.0, 38.0))
FINAL_AIM = Vector((20.0, 10.0, 30.0))


def camera_pose(t):
    """world camera position, aim point, focus distance, f-stop."""
    fr, az, el, _ = local_cam(min(t, TL.T_E0))
    d = fr / TANV
    a, e = math.radians(az), math.radians(el)
    p_loc = Vector((d * math.sin(a) * math.cos(e), -d * math.cos(a) * math.cos(e), d * math.sin(e)))
    p = M_HEAD @ p_loc
    tgt = M_HEAD @ Vector((0.0, 0.0, 0.12))
    fs = 0.20 * fr
    focus = (p - tgt).length - 0.1 * fr
    if t <= TL.T_E0:
        return p, tgt, focus, fs
    x = ease_io((t - TL.T_E0) / (TL.T_E1 - TL.T_E0))
    xa = ease_io((t - TL.T_E0) / (TL.T_E1 - TL.T_E0 - 0.4))
    push = 1 - 0.035 * ease_io((t - TL.T_E1) / (TL.T_FADE1 - TL.T_E1))
    fp = FINAL_AIM + (FINAL_CAM - FINAL_AIM) * push
    # rise along an arc: blend in spherical-ish way around the head so the move pulls back, not through
    mid = HC + (p - HC) * 3.0 + Vector((0, 0, 10))
    q = (1 - x) ** 2 * p + 2 * (1 - x) * x * mid + x * x * fp
    tg = tgt.lerp(FINAL_AIM, xa)
    focus_f = (fp - HC).length - 2.0
    return q, tg, lerp(focus, focus_f, x), lerp(fs, 2.2, x ** 1.5)


def bee_matrix(t):
    """world matrix of the bee (or None when hidden)."""
    land_loc = Vector((0.40, -0.22, float(dome(0.45)) + 0.115))
    if t < 0.7 or t > 14.2:
        if t < TL.T_E0 + 0.3:
            return None
        return bee_field(t)
    if t < TL.T_BEE_LAND:
        keys = [(0.7, (-3.4, -1.6, 2.2)), (1.5, (-1.6, -0.9, 1.6)), (2.2, (0.0, -1.3, 1.25)),
                (2.8, (0.95, -0.4, 0.95)), (3.2, (0.55, -0.15, 0.55)), (TL.T_BEE_LAND, tuple(land_loc))]
        p = catmull(keys, t)
        v = catmull(keys, t + 0.04) - catmull(keys, t - 0.04)
        p.z += 0.04 * math.sin(2 * math.pi * 3.0 * t) * clamp((TL.T_BEE_LAND - t) / 0.3)
        air = 1 - ease((t - (TL.T_BEE_LAND - 0.35)) / 0.35)
        fwd_l = Vector((v.x, v.y, 0)) if v.length > 1e-4 else Vector((1, 0, 0))
        fwd_l = fwd_l.lerp(Vector((0.3, 1.0, 0)), 1 - air)
    elif t < TL.T_BEE_OFF:
        p = land_loc.copy()
        air = 0.0
        wig = 0.12 * math.sin(2 * math.pi * t / 2.0)
        fwd_l = Vector((0.3 + wig, 1.0, 0))
        for tl in TL.T_LAND:                                       # a little hop of joy on each growth
            u = (t - tl) / 0.3
            if 0 <= u < 1:
                p.z += 0.05 * math.sin(math.pi * u)
    else:
        keys = [(TL.T_BEE_OFF, tuple(land_loc)), (12.85, (0.6, -0.5, 0.9)), (13.3, (1.4, -1.8, 2.4)),
                (13.8, (3.5, -4.5, 5.0)), (14.2, (6.5, -8.0, 8.0))]
        p = catmull(keys, t)
        v = catmull(keys, t + 0.04) - catmull(keys, t - 0.04)
        air = ease((t - TL.T_BEE_OFF) / 0.25)
        fwd_l = Vector((0.3, 1.0, 0)).lerp(Vector((v.x, v.y, 0)) if v.length > 1e-4 else Vector((1, 0, 0)), air)
    Ms = m_spin(t)
    pw = Ms @ p
    up = (Ms.to_3x3() @ Vector((0, 0, 1))).normalized().lerp(Vector((0, 0, 1)), air).normalized()
    fw = (Ms.to_3x3() @ fwd_l).normalized()
    fw = (fw - up * fw.dot(up)).normalized()
    side = up.cross(fw)
    rot = Matrix((fw, side, up)).transposed()
    return Matrix.Translation(pw) @ rot.to_4x4(), air


def bee_field(t):
    """the bee in the last shot: a lazy loop in front of the hero flower."""
    u = t - TL.T_E0
    c = HC + Vector((5.5, -6.0, 2.5))
    p = c + Vector((2.2 * math.sin(0.9 * u), 1.0 * math.cos(0.9 * u), 0.8 * math.sin(1.8 * u) + 0.1 * math.sin(18 * u)))
    v = Vector((2.2 * 0.9 * math.cos(0.9 * u), -0.9 * math.sin(0.9 * u), 0))
    fw = v.normalized()
    up = Vector((0, 0, 1))
    side = up.cross(fw)
    rot = Matrix((fw, side, up)).transposed()
    return Matrix.Translation(p) @ rot.to_4x4() @ Matrix.Scale(1.6, 4), 1.0


def apply(S, t):
    Ms = m_spin(t)
    S["spin"].matrix_world = Ms
    # seeds
    g, col = seed_state(t)
    ctr = CTR.copy()
    ctr[:, 2] -= (1 - np.clip(g, 0, 1)) * 0.25 * SEED[2]
    v = ctr[:, None] + g[:, None, None] * OFF
    me = S["seeds"].data
    me.vertices.foreach_set("co", v.reshape(-1).astype(np.float32))
    c4 = np.concatenate([col, np.ones((NSEED, 1))], 1)
    me.color_attributes["col"].data.foreach_set("color", np.repeat(c4, NV, 0).reshape(-1).astype(np.float32))
    me.update()
    rb = base_radius(t)
    rme = S["rec"].data
    rv = np.asarray([vv.co[:] for vv in rme.vertices]) if "rec0" not in S else S["rec0"]
    S["rec0"] = rv
    rr = np.hypot(rv[:, 0], rv[:, 1]) * rb
    nv = np.stack([rv[:, 0] * rb, rv[:, 1] * rb, dome(rr) - 0.05], 1)
    rme.vertices.foreach_set("co", nv.reshape(-1).astype(np.float32))
    rme.update()
    bv, _, _ = bowl_verts(rb)
    S["bowl"].data.vertices.foreach_set("co", np.asarray(bv, np.float32).reshape(-1))
    S["bowl"].data.update()
    # petals and bracts
    for p in S["petals"]:
        t0 = TL.T_PETAL[p["g"]]
        u = (t - t0) / TL.PETAL_DUR
        o = p["o"]
        if u <= 0:
            o.hide_render = True
            continue
        o.hide_render = False
        e = back_out(u, 1.2)
        ang = lerp(-84, 6 + 7 * p["row"] * -1 + 4, e)
        sc_ = lerp(0.35, 1.0, ease_out(u)) * p["len"] * (0.93 if p["row"] else 1.0)
        rr = R_END * (0.975 - 0.03 * p["row"])
        o.location = (rr * math.cos(p["a"]), rr * math.sin(p["a"]), float(dome(R_END)) - 0.05 - 0.04 * (1 - p["row"]))
        o.rotation_euler = (p["tw"] * e, math.radians(ang), p["a"])
        o.scale = (sc_, sc_ * lerp(0.7, 1.0, ease_out(u)), sc_)
    for k, b in enumerate(S["bracts"]):
        u = (t - TL.T_PETAL[0] + 0.1) / 0.9
        o = b["o"]
        o.hide_render = u <= 0
        if u <= 0:
            continue
        e = ease_out(u)
        rr = rb * 1.0
        o.location = (rr * math.cos(b["a"]), rr * math.sin(b["a"]), float(dome(rb)) - 0.22)
        o.rotation_euler = (0, math.radians(lerp(-60, 22, e)), b["a"])
        o.scale = (lerp(0.4, 1.0, e),) * 3
    # bee
    bm = bee_matrix(t)
    root = S["bee"]["root"]
    hidden = bm is None
    for o in [root] + list(root.children_recursive):
        o.hide_render = hidden
    if not hidden:
        M, air = bm
        root.matrix_world = M
        flap = air
        for tl in TL.T_LAND:
            if 0 <= t - tl < 0.3:
                flap = max(flap, 0.8)
        for hinge, s in S["bee"]["wings"]:
            if flap > 0.05:
                a = math.radians(10 + 45 * math.sin(2 * math.pi * 7.5 * t)) * flap + math.radians(-30) * (1 - flap)
            else:
                a = math.radians(-30)
            hinge.rotation_euler = (s * (-a), math.radians(-18 * (1 - flap) - 8), s * math.radians(-28 * (1 - flap)))
    # camera
    p, tgt, focus, fs = camera_pose(t)
    cam, aim = S["cam"], S["aim"]
    aim.location = tgt
    cam.location = p
    cam.data.dof.focus_distance = max(0.05, focus)
    cam.data.dof.aperture_fstop = fs
    # bokeh and pollen: in the head frame (not spun); they fade as the camera pulls back
    near = 1 - ease((t - TL.T_E0) / 1.4)
    light_in = ease(t / 1.2)
    for b in S["bokeh"]:
        q = M_HEAD @ (b["p"] + Vector((0.4 * math.sin(0.3 * t + b["ph"]), 0.3 * math.sin(0.25 * t + 2 * b["ph"]), 0)))
        b["o"].location = q
        b["o"].scale = (b["r"],) * 3
        tw = 0.75 + 0.25 * math.sin(b["w"] * t * 2.0 + b["ph"])
        b["o"].color = (*b["c"], 1.0 * b["k"] * tw * light_in * near)
        b["o"].hide_render = near <= 0
    for m_ in S["dust"]:
        x, y, z = m_["p"]
        L = m_["L"]
        zz = ((z + m_["v"] * L * t) % (2.6 * L)) + 0.15 * L
        q = M_HEAD @ Vector((x + 0.08 * L * math.sin(0.7 * t + m_["ph"]), y + 0.05 * L * math.cos(0.5 * t + m_["ph"]), zz))
        m_["o"].location = q
        m_["o"].scale = (m_["r"],) * 3
        m_["o"].color = (1.0, 0.82, 0.50, 2.0 * (0.35 + 0.65 * (0.5 + 0.5 * math.sin(1.3 * t + m_["ph"]))) * light_in * near)
        m_["o"].hide_render = near <= 0
    S["sun"].data.energy = 4.2 * (0.45 + 0.55 * light_in)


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
    cy.max_bounces = 6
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
    vs.exposure = 0.0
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
    S = build(a.mode)
    print("seeds", NSEED, flush=True)
    sc = bpy.context.scene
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
