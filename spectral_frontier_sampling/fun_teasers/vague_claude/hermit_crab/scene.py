"""Hermit crab teaser: Blender (bpy 4.5) scene, per-frame animation and render. No text on screen.

A cute crab moves to a slightly bigger shell on every beat. The 10 shell heights follow the real schedule OURS[99].
Run with the bpy venv:
  LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib /home/bchao/bulk/envs/bpy45/bin/python scene.py \
      --mode preview|final --times 0,6.2,12 | --frames 0:1230 [--stride N] [--out DIR] [--device CPU|GPU]
Frames go to DIR/f_0000.png (stills: DIR/still_<mode>_<t>.png).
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

H = TL.H
NS = len(H)
LENS = 70.0
TANH = 18.0 / LENS
TANV = TANH * 9 / 16


# ------------------------------------------------------------------ helpers
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def ease_out(x):
    x = clamp(x)
    return 1 - (1 - x) ** 3


def lerp(a, b, x):
    return a + (b - a) * x


def bump(t, t0, dur):
    """0 -> 1 -> 0 over [t0, t0 + dur] (sine)."""
    u = (t - t0) / dur
    return math.sin(math.pi * u) if 0 <= u <= 1 else 0.0


def spring(t, t0, dur=0.35, cyc=1.5):
    """damped wobble after t0 (starts at 0, rings down)."""
    u = (t - t0) / dur
    if u < 0 or u > 1:
        return 0.0
    return math.sin(2 * math.pi * cyc * u) * (1 - u) ** 2


def node(nt, kind, **kw):
    n = nt.nodes.new(kind)
    for k, v in kw.items():
        setattr(n, k, v)
    return n


def link(nt, a, b):
    nt.links.new(a, b)


def math_node(nt, op, a=None, b=None, clamp_=False):
    n = node(nt, "ShaderNodeMath", operation=op)
    n.use_clamp = clamp_
    for i, v in enumerate((a, b)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            n.inputs[i].default_value = v
        else:
            link(nt, v, n.inputs[i])
    return n.outputs[0]


def maprange(nt, v, f0, f1, t0=0.0, t1=1.0, smooth=True):
    n = node(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP" if smooth else "LINEAR")
    n.inputs["From Min"].default_value = f0
    n.inputs["From Max"].default_value = f1
    n.inputs["To Min"].default_value = t0
    n.inputs["To Max"].default_value = t1
    link(nt, v, n.inputs["Value"])
    return n.outputs["Result"]


def mix_rgb(nt, fac, a, b):
    n = node(nt, "ShaderNodeMix", data_type="RGBA")
    if isinstance(fac, (int, float)):
        n.inputs["Factor"].default_value = fac
    else:
        link(nt, fac, n.inputs["Factor"])
    for sock, v in ((n.inputs[6], a), (n.inputs[7], b)):
        if isinstance(v, tuple):
            sock.default_value = (*v, 1.0)
        else:
            link(nt, v, sock)
    return n.outputs[2]


# ------------------------------------------------------------------ geometry
def mesh_from(name, verts, faces, uvs=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(int(i) for i in f) for f in faces])
    if uvs is not None:
        lay = me.uv_layers.new(name="UVMap")
        for poly in me.polygons:
            for li, vi in zip(poly.loop_indices, poly.vertices):
                lay.data[li].uv = tuple(map(float, uvs[vi]))
    me.update()
    for p in me.polygons:
        p.use_smooth = True
    return me


def grid_faces(nu, nv, wrap_v=True):
    f = []
    for i in range(nu - 1):
        for j in range(nv if wrap_v else nv - 1):
            j2 = (j + 1) % nv
            f.append((i * nv + j, (i + 1) * nv + j, (i + 1) * nv + j2, i * nv + j2))
    return f


TURNS = 4.6
W_PER_TURN = 1.85
A_R, B_Z = 1.00, 2.05                    # tube centre: radius a*r from the axis, height -b*r
TILT = math.radians(-24)                  # spire leans back, the aperture looks forward and a little up


def shell_geometry():
    """turban shell: a log-spiral tube (Raup model), oriented with the aperture toward -y, height 1, base z = 0.
    Returns verts, faces, uvs, aperture centre, aperture normal (outward), aperture radius."""
    th_max = 2 * math.pi * TURNS
    k = math.log(W_PER_TURN) / (2 * math.pi)
    NT, NP = int(TURNS * 72), 48
    th = np.linspace(0.0, th_max, NT)
    ph = np.linspace(0.0, 2 * math.pi, NP, endpoint=False)
    r = np.exp(k * (th - th_max))
    lip = 1.0 + 0.10 * np.clip((th - (th_max - 0.5)) / 0.5, 0, 1) ** 2
    T, P = np.meshgrid(th, ph, indexing="ij")
    R = np.exp(k * (T - th_max)) * lip[:, None]
    rc = A_R * np.exp(k * (T - th_max))
    zc = -B_Z * np.exp(k * (T - th_max))
    rad = rc + R * np.cos(P) * 1.0
    z = zc + R * np.sin(P) * 1.05
    x, y = rad * np.cos(T), rad * np.sin(T)
    V = np.stack([x, y, z], -1).reshape(-1, 3)
    uvs = np.stack([(T / th_max), P / (2 * math.pi)], -1).reshape(-1, 2)
    # aperture centre and tangent (outward) at th_max
    c_end = np.array([A_R * math.cos(th_max), A_R * math.sin(th_max), -B_Z])
    eps = 1e-3
    c_prev = np.exp(-k * eps) * np.array([A_R * math.cos(th_max - eps), A_R * math.sin(th_max - eps), -B_Z])
    n = c_end - c_prev
    n /= np.linalg.norm(n)
    # rotate about z so the aperture looks toward -y, then tilt about x
    yaw = math.atan2(n[1], n[0])
    a = -math.pi / 2 - yaw
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    ca, sa = math.cos(TILT), math.sin(TILT)
    Rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    M = Rx @ Rz
    V = V @ M.T
    c_end, n = M @ c_end, M @ n
    lo, hi = V.min(0), V.max(0)
    off = np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), lo[2]])
    s = 1.0 / (hi[2] - lo[2])
    V = (V - off) * s
    c_end = (c_end - off) * s
    faces = grid_faces(NT, NP)
    return V, faces, uvs, c_end, n, 1.0 * lip[-1] * s, (hi - lo) * s


def sphere_mesh(name, seg=40, rings=20):
    vs, fs = [], []
    for i in range(rings + 1):
        th = math.pi * i / rings
        for j in range(seg):
            ph = 2 * math.pi * j / seg
            vs.append((math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)))
    fs = grid_faces(rings + 1, seg)
    return mesh_from(name, vs, fs)


def capsule_mesh(name, r, L, seg=32, cap=10):
    """capsule along +z from z = 0 to z = L (rounded ends inside that range), radius r."""
    rows = []
    for i in range(cap + 1):                 # bottom cap
        a = -math.pi / 2 + (math.pi / 2) * i / cap
        rows.append((r * math.cos(a), r + r * math.sin(a)))
    for i in range(cap + 1):                 # top cap
        a = (math.pi / 2) * i / cap
        rows.append((r * math.cos(a), L - r + r * math.sin(a)))
    vs = []
    for rr, zz in rows:
        for j in range(seg):
            ph = 2 * math.pi * j / seg
            vs.append((max(rr, 1e-4) * math.cos(ph), max(rr, 1e-4) * math.sin(ph), zz))
    return mesh_from(name, vs, grid_faces(len(rows), seg))


SHELL_V, SHELL_F, SHELL_UV, AP_C, AP_N, AP_R, SHELL_DIM = shell_geometry()


# ------------------------------------------------------------------ layout
def slots():
    w = [SHELL_DIM[0] * h for h in H]
    X = [0.0] * NS
    for i in range(1, NS):
        X[i] = X[i - 1] + w[i - 1] / 2 + 0.30 * H[i - 1] + 0.10 + w[i] / 2
    left, right = X[0] - w[0] / 2, X[-1] + w[-1] / 2
    return X, 0.5 * (left + right), right - left


XS, XC, WROW = slots()
CRAB_S = 0.92 * AP_R                       # crab scale for a shell of height 1 (body radius in scene units)
SINK = 0.30                                # body centre sits this many body radii inside the aperture


def ap_world(i):
    return Vector((XS[i] + AP_C[0] * H[i], AP_C[1] * H[i], AP_C[2] * H[i]))


def crab_home(i):
    """crab root position and scale when it sits in shell i."""
    n = Vector(AP_N)
    p = ap_world(i) - n * (SINK * CRAB_S * H[i])
    return p, CRAB_S * H[i]


ZG = -crab_home(0)[0].z / crab_home(0)[1]        # ground height in crab units (same for every shell)


# ------------------------------------------------------------------ materials
def mat_principled(name, rgb, rough, coat=0.0, spec=0.5, sheen=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*rgb, 1)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Coat Weight"].default_value = coat
    p.inputs["Coat Roughness"].default_value = 0.06
    p.inputs["Specular IOR Level"].default_value = spec
    p.inputs["Sheen Weight"].default_value = sheen
    return m


def mat_shell(name, base, stripe, inner, n_stripes, duty):
    """porcelain-like shell: spiral bands (n_stripes around the tube, duty = band width), pearly pink inside."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    uv = node(nt, "ShaderNodeUVMap", uv_map="UVMap")
    sep = node(nt, "ShaderNodeSeparateXYZ")
    link(nt, uv.outputs["UV"], sep.inputs[0])
    u, v = sep.outputs["X"], sep.outputs["Y"]
    wob = math_node(nt, "MULTIPLY", math_node(nt, "SINE", math_node(nt, "MULTIPLY", u, 95.0)), 0.012)
    f = math_node(nt, "FRACT", math_node(nt, "ADD", math_node(nt, "MULTIPLY", v, float(n_stripes)), wob))
    d = math_node(nt, "ABSOLUTE", math_node(nt, "SUBTRACT", f, 0.5))
    e = 0.06
    band = maprange(nt, d, duty / 2 + e, duty / 2 - e)
    # fine growth lines across the tube (very faint) + a soft gradient toward the apex
    col = mix_rgb(nt, band, base, stripe)
    apex = maprange(nt, u, 0.0, 0.55)
    col = mix_rgb(nt, math_node(nt, "MULTIPLY", math_node(nt, "SUBTRACT", 1.0, apex), 0.35), col, (0.98, 0.93, 0.86))
    bf = node(nt, "ShaderNodeNewGeometry")
    deep = maprange(nt, u, 0.965, 1.0, 0.10, 1.0)
    inner_c = mix_rgb(nt, deep, (0.10, 0.04, 0.04), inner)
    col = mix_rgb(nt, bf.outputs["Backfacing"], col, inner_c)
    link(nt, col, p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.32
    p.inputs["Coat Weight"].default_value = 0.55
    p.inputs["Coat Roughness"].default_value = 0.08
    p.inputs["Specular IOR Level"].default_value = 0.5
    bmp = node(nt, "ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.12
    gl = math_node(nt, "SINE", math_node(nt, "MULTIPLY", u, 900.0))
    link(nt, gl, bmp.inputs["Height"])
    link(nt, bmp.outputs["Normal"], p.inputs["Normal"])
    sq = node(nt, "ShaderNodeValue")
    sq.name = "glint"
    return m


def mat_emit_objcolor(name, strength=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    oi = node(nt, "ShaderNodeObjectInfo")
    em = node(nt, "ShaderNodeEmission")
    link(nt, oi.outputs["Color"], em.inputs["Color"])
    link(nt, math_node(nt, "MULTIPLY", oi.outputs["Alpha"], strength), em.inputs["Strength"])
    link(nt, em.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    return m


def mat_glow(name, edge0, edge1, gauss=False):
    """additive soft disc on a 2x2 plane: emission = obj colour * obj alpha * falloff(radius), plus transparent."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    tc = node(nt, "ShaderNodeTexCoord")
    ln = node(nt, "ShaderNodeVectorMath", operation="LENGTH")
    link(nt, tc.outputs["Object"], ln.inputs[0])
    fall = maprange(nt, ln.outputs["Value"], edge0, edge1, 1.0, 0.0)
    if gauss:
        fall = math_node(nt, "POWER", fall, 2.2)
    oi = node(nt, "ShaderNodeObjectInfo")
    em = node(nt, "ShaderNodeEmission")
    link(nt, oi.outputs["Color"], em.inputs["Color"])
    link(nt, math_node(nt, "MULTIPLY", oi.outputs["Alpha"], fall), em.inputs["Strength"])
    add = node(nt, "ShaderNodeAddShader")
    link(nt, node(nt, "ShaderNodeBsdfTransparent").outputs[0], add.inputs[0])
    link(nt, em.outputs[0], add.inputs[1])
    link(nt, add.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    return m


def mat_sand():
    """wet sand: two warm tones, fine grain bump, darker and glossier toward the water (wet line moves with the
    foam: value node 'edge' = world y of the wash edge)."""
    m = bpy.data.materials.new("sand")
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    tc = node(nt, "ShaderNodeTexCoord")
    sep = node(nt, "ShaderNodeSeparateXYZ")
    link(nt, tc.outputs["Object"], sep.inputs[0])
    nz = node(nt, "ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 0.35
    nz.inputs["Detail"].default_value = 3.0
    link(nt, tc.outputs["Object"], nz.inputs["Vector"])
    grain = node(nt, "ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = 70.0
    grain.inputs["Detail"].default_value = 2.0
    link(nt, tc.outputs["Object"], grain.inputs["Vector"])
    edge = node(nt, "ShaderNodeValue")
    edge.name = "edge"
    edge.outputs[0].default_value = 45.0
    dy = math_node(nt, "SUBTRACT", sep.outputs["Y"], edge.outputs[0])
    wet = maprange(nt, dy, -14.0, -0.5)
    wet = math_node(nt, "MAXIMUM", wet, 0.40)          # golden-hour beach: the low tide sand is damp everywhere
    dry = mix_rgb(nt, nz.outputs["Fac"], (0.66, 0.46, 0.28), (0.80, 0.60, 0.38))
    dry = mix_rgb(nt, maprange(nt, grain.outputs["Fac"], 0.35, 0.75), dry, (0.82, 0.66, 0.48))
    col = mix_rgb(nt, math_node(nt, "MULTIPLY", wet, 0.55), dry, (0.36, 0.22, 0.13))
    link(nt, col, p.inputs["Base Color"])
    link(nt, maprange(nt, wet, 0.0, 1.0, 0.75, 0.20, smooth=False), p.inputs["Roughness"])
    p.inputs["Specular IOR Level"].default_value = 0.55
    rip = node(nt, "ShaderNodeTexWave")
    rip.inputs["Scale"].default_value = 0.09
    rip.inputs["Distortion"].default_value = 6.0
    rip.inputs["Detail"].default_value = 2.0
    link(nt, tc.outputs["Object"], rip.inputs["Vector"])
    hgt = math_node(nt, "ADD", math_node(nt, "MULTIPLY", rip.outputs["Fac"], 0.6), grain.outputs["Fac"])
    bmp = node(nt, "ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.22
    bmp.inputs["Distance"].default_value = 0.02
    link(nt, hgt, bmp.inputs["Height"])
    link(nt, bmp.outputs["Normal"], p.inputs["Normal"])
    return m


def mat_sea():
    m = bpy.data.materials.new("sea")
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (0.015, 0.05, 0.07, 1)
    p.inputs["Roughness"].default_value = 0.14
    p.inputs["Specular IOR Level"].default_value = 0.6
    tc = node(nt, "ShaderNodeTexCoord")
    mp = node(nt, "ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.08, 0.5, 1.0)
    link(nt, tc.outputs["Object"], mp.inputs["Vector"])
    nz = node(nt, "ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 1.6
    nz.inputs["Detail"].default_value = 4.0
    link(nt, mp.outputs[0], nz.inputs["Vector"])
    bmp = node(nt, "ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.35
    link(nt, nz.outputs["Fac"], bmp.inputs["Height"])
    link(nt, bmp.outputs["Normal"], p.inputs["Normal"])
    return m


def mat_wash():
    """thin sheet of water with a foam line at its edge (object y = 0) that fades into the sea."""
    m = bpy.data.materials.new("wash")
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    tc = node(nt, "ShaderNodeTexCoord")
    sep = node(nt, "ShaderNodeSeparateXYZ")
    link(nt, tc.outputs["Object"], sep.inputs[0])
    nz = node(nt, "ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 0.6
    nz.inputs["Detail"].default_value = 5.0
    link(nt, tc.outputs["Object"], nz.inputs["Vector"])
    nz2 = node(nt, "ShaderNodeTexNoise")
    nz2.inputs["Scale"].default_value = 3.5
    nz2.inputs["Detail"].default_value = 4.0
    link(nt, tc.outputs["Object"], nz2.inputs["Vector"])
    y = math_node(nt, "ADD", sep.outputs["Y"], math_node(nt, "MULTIPLY", math_node(nt, "SUBTRACT", nz.outputs["Fac"], 0.5), 3.0))
    foam = math_node(nt, "MULTIPLY", maprange(nt, y, 0.0, 0.5), maprange(nt, y, 3.5, 0.6))
    foam = math_node(nt, "MULTIPLY", foam, maprange(nt, nz2.outputs["Fac"], 0.35, 0.6))
    foam2 = math_node(nt, "MULTIPLY", maprange(nt, y, 2.0, 9.0), maprange(nt, y, 30.0, 9.0))
    foam2 = math_node(nt, "MULTIPLY", foam2, maprange(nt, nz2.outputs["Fac"], 0.55, 0.68))
    foam = math_node(nt, "MAXIMUM", foam, math_node(nt, "MULTIPLY", foam2, 0.6))
    alpha = math_node(nt, "MAXIMUM", foam, math_node(nt, "MULTIPLY", maprange(nt, y, 0.0, 6.0), 0.85))
    col = mix_rgb(nt, foam, (0.05, 0.09, 0.10), (0.95, 0.90, 0.84))
    link(nt, col, p.inputs["Base Color"])
    link(nt, maprange(nt, foam, 0.0, 1.0, 0.06, 0.6, smooth=False), p.inputs["Roughness"])
    fv = node(nt, "ShaderNodeValue")
    fv.name = "fade"
    fv.outputs[0].default_value = 1.0
    link(nt, math_node(nt, "MULTIPLY", alpha, fv.outputs[0]), p.inputs["Alpha"])
    return m


# ------------------------------------------------------------------ crab rig (all parts in crab units: body radius 1)
PAL = {
    "body": (1.0, 0.36, 0.10), "claw": (0.95, 0.26, 0.08), "tip": (1.0, 0.66, 0.42), "leg": (1.0, 0.42, 0.14),
    "belly": (1.0, 0.70, 0.52), "eye": (0.006, 0.006, 0.008), "cheek": (1.0, 0.45, 0.50), "stalk": (1.0, 0.55, 0.25),
}
SHELL_COL = [  # (base, stripe, inside) soft pastels
    ((0.95, 0.74, 0.70), (0.80, 0.40, 0.38), (1.0, 0.72, 0.70)),
    ((0.97, 0.82, 0.62), (0.85, 0.52, 0.30), (1.0, 0.78, 0.66)),
    ((0.92, 0.88, 0.62), (0.70, 0.62, 0.30), (1.0, 0.84, 0.70)),
    ((0.70, 0.88, 0.80), (0.30, 0.62, 0.55), (0.98, 0.80, 0.74)),
    ((0.72, 0.82, 0.95), (0.36, 0.50, 0.78), (0.98, 0.78, 0.78)),
    ((0.84, 0.76, 0.95), (0.52, 0.40, 0.75), (1.0, 0.76, 0.80)),
    ((0.97, 0.72, 0.80), (0.78, 0.34, 0.50), (1.0, 0.74, 0.74)),
    ((0.98, 0.80, 0.66), (0.80, 0.42, 0.30), (1.0, 0.78, 0.68)),
    ((0.74, 0.90, 0.88), (0.28, 0.58, 0.62), (0.98, 0.80, 0.76)),
    ((0.96, 0.84, 0.90), (0.66, 0.38, 0.62), (1.0, 0.76, 0.78)),
]


def stripe_spec(i):
    """coarse to fine: more and thinner bands on bigger shells."""
    n = int(round(3 * H[i] ** 1.55))
    duty = lerp(0.46, 0.30, (H[i] - 1) / (H[-1] - 1))
    return n, duty


def build_crab(sc):
    mats = {k: mat_principled("crab_" + k, v, 0.36 if k != "eye" else 0.04, coat=0.6 if k != "eye" else 1.0,
                              spec=0.5) for k, v in PAL.items()}
    mats["eye"].node_tree.nodes["Principled BSDF"].inputs["Coat Roughness"].default_value = 0.01
    emis = mat_emit_objcolor("emit")
    sph = sphere_mesh("sph")
    parts = {}

    def add(name, mesh, mat):
        o = bpy.data.objects.new(name, mesh)
        sc.collection.objects.link(o)
        o.data = mesh
        o.material_slots  # noqa
        if len(mesh.materials) == 0:
            mesh.materials.append(mat)
        o.material_slots[0].link = "OBJECT"
        o.material_slots[0].material = mat
        parts[name] = o
        return o

    add("body", sph, mats["body"])
    add("belly", sph, mats["belly"])
    for s in ("L", "R"):
        add("cheek" + s, sph, mats["cheek"])
        add("stalk" + s, capsule_mesh("stalk" + s, 0.13, 0.62), mats["stalk"])
        add("eye" + s, sph, mats["eye"])
        o = add("glint" + s, sph, emis)
        o.color = (1, 1, 1, 6.0)
        o.visible_shadow = False
        o2 = add("glintb" + s, sph, emis)
        o2.color = (1, 1, 1, 4.0)
        o2.visible_shadow = False
    # claws: R = big (viewer's right, +x), L = small
    for s, k in (("R", 1.0), ("L", 0.62)):
        add("arm" + s, sph, mats["claw"])
        add("palm" + s, sph, mats["claw"])
        add("fix" + s, sph, mats["claw"])
        add("dac" + s, sph, mats["claw"])
        add("fixt" + s, sph, mats["tip"])
        add("dact" + s, sph, mats["tip"])
    for s in ("L", "R"):
        for j in range(2):
            add(f"leg{s}{j}a", capsule_mesh(f"leg{s}{j}a", 0.17, 0.78), mats["leg"])
            add(f"leg{s}{j}b", capsule_mesh(f"leg{s}{j}b", 0.155, 0.80), mats["leg"])
            add(f"foot{s}{j}", sph, mats["tip"])
    for j in range(5):
        add(f"abd{j}", sph, mats["belly"])
    return parts


def M_ell(c, r, rot=None):
    """matrix of the unit sphere scaled to radii r at c (crab units), with an optional rotation matrix."""
    S = Matrix.Diagonal((r[0], r[1], r[2], 1.0))
    R = rot.to_4x4() if rot is not None else Matrix.Identity(4)
    return Matrix.Translation(Vector(c)) @ R @ S


def M_seg(a, b):
    """capsule mesh (along +z, from 0) placed from point a toward point b (length fixed by the mesh)."""
    a, b = Vector(a), Vector(b)
    d = (b - a).normalized()
    q = Vector((0, 0, 1)).rotation_difference(d)
    return Matrix.Translation(a) @ q.to_matrix().to_4x4()


def two_bone(hip, tip, l1, l2, bend):
    hip, tip, bend = Vector(hip), Vector(tip), Vector(bend)
    d = tip - hip
    dist = min(d.length, l1 + l2 - 1e-3)
    dist = max(dist, abs(l1 - l2) + 1e-3)
    u = d.normalized()
    a = (l1 * l1 - l2 * l2 + dist * dist) / (2 * dist)
    h = math.sqrt(max(0.0, l1 * l1 - a * a))
    perp = (bend - u * bend.dot(u))
    perp = perp.normalized() if perp.length > 1e-6 else Vector((0, 0, 1))
    knee = hip + u * a + perp * h
    return knee, hip + u * dist


def Rxyz(x=0.0, y=0.0, z=0.0):
    return (Matrix.Rotation(z, 3, "Z") @ Matrix.Rotation(y, 3, "Y") @ Matrix.Rotation(x, 3, "X"))


def pose_crab(parts, M_root, P):
    """P: pose dict. Sets every part's matrix_world = M_root @ local."""
    loc = {}
    sq = P.get("squash", 1.0)
    loc["body"] = M_ell((0, 0, 0), (1.0 * (2 - sq) ** 0.5, 0.86 * (2 - sq) ** 0.5, 0.80 * sq))
    loc["belly"] = M_ell((0, -0.20, -0.30 * sq), (0.78, 0.66, 0.50 * sq))
    for s, sx in (("L", -1), ("R", 1)):
        loc["cheek" + s] = M_ell((0.46 * sx, -0.74, 0.06 * sq), (0.21, 0.07, 0.14),
                                 Rxyz(x=math.radians(10), z=math.radians(-30 * sx)))
        # eye stalks: base on the top front of the body, look direction from P
        base = Vector((0.36 * sx, -0.42, 0.52 * sq))
        R = Rxyz(x=math.radians(-14 + P.get("eye_pitch", 0.0)), y=math.radians(10 * sx + P.get("eye_roll", 0.0)),
                 z=math.radians(P.get("eye_yaw", 0.0) + 6 * sx))
        rise = P.get("eye_rise", 1.0)
        top = base + R @ Vector((0, 0, 0.62 * rise))
        loc["stalk" + s] = Matrix.Translation(base) @ R.to_4x4() @ Matrix.Diagonal((1, 1, max(0.05, rise), 1))
        er = 0.34 * P.get("eye_big", 1.0)
        bl = P.get("blink", 0.0)
        ec = top + R @ Vector((0, 0, er * (0.75 - 0.55 * bl)))
        loc["eye" + s] = M_ell(ec, (er * (1 + 0.08 * bl), er, er * (1 - 0.80 * bl)), R)
        fw = R @ Vector((0, -1, 0))
        g = ec + (R @ Vector((-0.42, -0.62, 0.55))).normalized() * er * 0.93
        gr = er * 0.22 * (1 - bl)
        loc["glint" + s] = M_ell(g, (gr, gr, gr))
        g2 = ec + (R @ Vector((0.35, -0.80, -0.30))).normalized() * er * 0.95
        loc["glintb" + s] = M_ell(g2, (gr * 0.45,) * 3)
        _ = fw
    # claws: the palm sits in front of the body at rest, raised up for a wave
    for s, sx, k in (("L", -1, 0.62), ("R", 1, 1.0)):
        sh = Vector((0.52 * sx, -0.50, -0.22))
        lift = P.get("lift" + s, 0.0)
        swing = P.get("swing" + s, 0.0)
        rest = Vector(((0.80 if sx > 0 else 0.92) * sx, -1.12 if sx > 0 else -0.95, -0.30 if sx > 0 else -0.45))
        up = Vector((1.30 * sx, -0.70, 1.00))
        pc = rest.lerp(up, ease(lift)) + Vector((0.25 * sx, -0.2, 0.0)) * math.sin(math.pi * lift)
        d = Vector((-0.28 * sx, -1.0, 0.05)).lerp(Vector((0.10 * sx, -0.45, 1.0)), ease(lift)).normalized()
        if swing:
            Rs = Matrix.Rotation(math.radians(-24 * swing * sx), 3, "Y")
            pc = sh + Rs @ (pc - sh)
            d = Rs @ d
        hint = Vector((0, 0, 1)).lerp(Vector((0, 0.4, 0.0)), ease(lift))
        ly = -d
        lz = (hint - ly * hint.dot(ly)).normalized()
        lx = ly.cross(lz)
        Rc = Matrix((lx, ly, lz)).transposed()
        av = pc - sh
        ra = 0.24 * k ** 0.5
        q = Vector((0, 0, 1)).rotation_difference(av.normalized())
        loc["arm" + s] = Matrix.Translation(sh + av * 0.5) @ q.to_matrix().to_4x4() @ \
            Matrix.Diagonal((ra, ra, av.length * 0.5 + ra * 0.3, 1))
        loc["palm" + s] = M_ell(pc, (0.58 * k, 0.62 * k, 0.50 * k), Rc)
        op = P.get("open" + s, 0.15) + 0.25
        Rf = Rc @ Rxyz(x=math.radians(-6))
        fc = pc + Rc @ Vector((0.04 * sx * k, -0.62 * k, -0.16 * k))
        loc["fix" + s] = M_ell(fc, (0.30 * k, 0.40 * k, 0.24 * k), Rf)
        loc["fixt" + s] = M_ell(fc + Rf @ Vector((0, -0.24 * k, 0.0)), (0.20 * k, 0.20 * k, 0.17 * k), Rf)
        hinge = pc + Rc @ Vector((0.0, -0.36 * k, 0.22 * k))
        Rd = Rc @ Rxyz(x=math.radians(-2 - 42 * op))
        dc = hinge + Rd @ Vector((0, -0.30 * k, 0.0))
        loc["dac" + s] = M_ell(dc, (0.27 * k, 0.38 * k, 0.21 * k), Rd)
        loc["dact" + s] = M_ell(dc + Rd @ Vector((0, -0.22 * k, 0.0)), (0.18 * k, 0.19 * k, 0.15 * k), Rd)
    # legs: two per side, two capsules each (IK to the foot target)
    air = P.get("air", 0.0)
    tph = P.get("step", 0.0)
    for s, sx in (("L", -1), ("R", 1)):
        for j in range(2):
            hip = Vector((0.66 * sx, -0.10 + 0.34 * j, -0.42))
            foot_ground = Vector(((1.50 + 0.10 * j) * sx, -0.75 + 0.62 * j, ZG + 0.14))
            foot_ground.z += 0.10 * max(0.0, math.sin(tph + 1.7 * j + (0 if sx > 0 else math.pi)))
            foot_air = Vector(((1.15 + 0.15 * j) * sx, -0.45 + 0.55 * j + 0.12 * math.sin(14 * P.get("t", 0) + j + sx),
                               -0.85 + 0.10 * math.cos(14 * P.get("t", 0) + 2 * j)))
            foot = foot_ground.lerp(foot_air, air)
            knee, foot = two_bone(hip, foot, 0.78 - 0.17, 0.80 - 0.155, Vector((0.5 * sx, 0, 1.0)))
            loc[f"leg{s}{j}a"] = M_seg(hip, knee)
            loc[f"leg{s}{j}b"] = M_seg(knee, foot)
            loc[f"foot{s}{j}"] = M_ell(foot + (foot - knee).normalized() * 0.04, (0.16, 0.16, 0.14))
    # soft curled abdomen behind (hidden inside the shell, seen in the hop)
    curl = [((0.0, 0.62, -0.10), 0.70), ((0.10, 1.05, -0.32), 0.60), ((0.22, 1.30, -0.66), 0.48),
            ((0.24, 1.22, -0.98), 0.36), ((0.12, 0.98, -1.12), 0.26)]
    for j, (c, r) in enumerate(curl):
        loc[f"abd{j}"] = M_ell(c, (r, r * 1.05, r))
    for name, o in parts.items():
        o.matrix_world = M_root @ loc[name]


# ------------------------------------------------------------------ scene
def build():
    sc = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    S = {}
    # shells (one shared mesh, one material per shell)
    me = mesh_from("shell", SHELL_V, SHELL_F, SHELL_UV)
    S["shells"] = []
    for i in range(NS):
        n, duty = stripe_spec(i)
        b, st, inn = SHELL_COL[i]
        m = mat_shell(f"shell{i}", b, st, inn, n, duty)
        o = bpy.data.objects.new(f"shell{i}", me)
        sc.collection.objects.link(o)
        if len(me.materials) == 0:
            me.materials.append(m)
        o.material_slots[0].link = "OBJECT"
        o.material_slots[0].material = m
        S["shells"].append(o)
    S["crab"] = build_crab(sc)

    # sand, sea, wash
    sand = mesh_from("sand", [(-400, -200, 0), (400, -200, 0), (400, 85, 0), (-400, 85, 0)], [(0, 1, 2, 3)])
    o = bpy.data.objects.new("sand", sand)
    sc.collection.objects.link(o)
    sand.materials.append(mat_sand())
    S["sand"] = o
    sea = mesh_from("sea", [(-3000, 80, -0.02), (3000, 80, -0.02), (3000, 4000, -0.02), (-3000, 4000, -0.02)],
                    [(0, 1, 2, 3)])
    o = bpy.data.objects.new("sea", sea)
    sc.collection.objects.link(o)
    sea.materials.append(mat_sea())
    wash = mesh_from("wash", [(-600, 0, 0), (600, 0, 0), (600, 90, 0), (-600, 90, 0)], [(0, 1, 2, 3)])
    o = bpy.data.objects.new("wash", wash)
    sc.collection.objects.link(o)
    wash.materials.append(mat_wash())
    S["wash"] = o

    # lights: low warm sun from behind-left, a soft pink sky fill from the front, a warm kicker
    sd = bpy.data.lights.new("sun", "SUN")
    sd.energy = 4.5
    sd.angle = math.radians(3.0)
    sd.color = (1.0, 0.58, 0.28)
    sun = bpy.data.objects.new("sun", sd)
    sc.collection.objects.link(sun)
    # direction: light travels toward -y (from behind the subject) and a bit to +x, from 11 deg above the horizon
    el, az = math.radians(11), math.radians(-38)
    dvec = Vector((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)))   # toward the sun
    sun.rotation_euler = (-dvec).to_track_quat("-Z", "Y").to_euler()
    S["sun"] = sun
    rig = bpy.data.objects.new("rig", None)
    sc.collection.objects.link(rig)
    S["rig"] = rig

    def area(name, loc, size, color, energy):
        ld = bpy.data.lights.new(name, "AREA")
        ld.size = size
        ld.color = color
        ld.energy = energy
        ld.shape = "DISK"
        ob = bpy.data.objects.new(name, ld)
        sc.collection.objects.link(ob)
        ob.parent = rig
        ob.location = loc
        ob.rotation_euler = (Vector((0, 0, 0)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        return ob
    S["lights"] = {
        "fill": (area("fill", (-1.6, -4.0, 1.6), 3.0, (1.0, 0.72, 0.70), 120), 120),
        "kick": (area("kick", (2.8, 2.0, 1.2), 1.4, (1.0, 0.62, 0.30), 160), 160),
    }

    # world: dusk gradient (warm at the horizon, rose, then a dusky violet above)
    w = sc.world or bpy.data.worlds.new("world")
    sc.world = w
    w.use_nodes = True
    nt = w.node_tree
    bg = nt.nodes["Background"]
    tc = node(nt, "ShaderNodeTexCoord")
    sep = node(nt, "ShaderNodeSeparateXYZ")
    link(nt, tc.outputs["Generated"], sep.inputs[0])
    ramp = node(nt, "ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.elements[0].position = 0.0
    cr.elements[0].color = (1.0, 0.66, 0.30, 1)
    cr.elements[1].position = 0.50
    cr.elements[1].color = (0.34, 0.24, 0.36, 1)
    e = cr.elements.new(0.06)
    e.color = (1.0, 0.56, 0.24, 1)
    e = cr.elements.new(0.22)
    e.color = (0.86, 0.44, 0.32, 1)
    link(nt, maprange(nt, sep.outputs["Z"], -0.02, 0.6, 0.0, 1.0, smooth=False), ramp.inputs["Fac"])
    link(nt, ramp.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 1.0

    # glows and bokeh (camera-facing additive planes)
    disc = mesh_from("disc", [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [(0, 1, 2, 3)])
    disc_b = disc.copy()
    disc_b.materials.append(mat_glow("bokeh", 0.70, 1.0))
    disc_h = disc.copy()
    disc_h.materials.append(mat_glow("halo", 0.0, 1.0, gauss=True))
    cd = bpy.data.cameras.new("cam")
    cd.lens = LENS
    cd.sensor_width = 36
    cd.sensor_fit = "HORIZONTAL"
    cd.dof.use_dof = True
    cd.dof.aperture_blades = 0
    cam = bpy.data.objects.new("cam", cd)
    sc.collection.objects.link(cam)
    sc.camera = cam
    S["cam"] = cam

    def sprite(name, me_):
        ob = bpy.data.objects.new(name, me_)
        sc.collection.objects.link(ob)
        ob.visible_shadow = False
        ob.visible_diffuse = False
        cr_ = ob.constraints.new("COPY_ROTATION")
        cr_.target = cam
        return ob
    rnd = random.Random(5)
    S["halo"] = []
    for k, (x, z, sx, sz, col, a) in enumerate(((-60, 14, 260, 70, (1.0, 0.50, 0.20), 0.9),
                                                 (-75, 8, 90, 30, (1.0, 0.68, 0.36), 1.0))):
        ob = sprite(f"halo{k}", disc_h)
        ob.location = (x, 900, z)
        ob.scale = (sx, sz, 1)
        ob.color = (*col, a)
        ob.visible_glossy = True
        S["halo"].append((ob, a))
    S["bokeh"] = []
    for k in range(70):
        ob = sprite(f"bokeh{k}", disc_b)
        S["bokeh"].append({"o": ob, "p": (rnd.uniform(-45, 75), rnd.uniform(90, 190)), "px": rnd.uniform(9, 26),
                           "ph": rnd.uniform(0, 6.28), "w": rnd.uniform(0.6, 2.2), "k": rnd.uniform(0.35, 1.0),
                           "c": rnd.choice([(1.0, 0.78, 0.48), (1.0, 0.86, 0.62), (1.0, 0.66, 0.36), (1.0, 0.90, 0.80)])})
    # sparkle stars for the ladder glints (cross of two thin glows + a core)
    S["stars"] = []
    disc_s = disc.copy()
    disc_s.materials.append(mat_glow("spike", 0.0, 1.0, gauss=True))
    for k in range(3):
        S["stars"].append(tuple(sprite(f"star{k}{c}", disc_s) for c in "hvc"))
    # sand puffs: small lit grains
    smat = mat_principled("grain", (0.80, 0.64, 0.46), 0.8)
    sph = bpy.data.meshes.get("sph")
    S["grains"] = []
    for k in range(48):
        ob = bpy.data.objects.new(f"grain{k}", sph)
        sc.collection.objects.link(ob)
        ob.material_slots[0].link = "OBJECT"
        ob.material_slots[0].material = smat
        ob.visible_shadow = False
        S["grains"].append({"o": ob, "a": rnd.uniform(-1.2, 1.2) + (0 if k % 2 else math.pi),
                            "v": rnd.uniform(0.6, 1.4), "up": rnd.uniform(0.6, 1.3), "r": rnd.uniform(0.018, 0.04)})
    return S


# ------------------------------------------------------------------ animation
def shell_state(i, t):
    """(visible, x, z, roll angle about y, squash) for shell i at time t."""
    x, z, ang, sq, wob = XS[i], 0.0, 0.0, 1.0, 0.0
    if i >= 2:
        te = TL.T_ROLL_END[i]
        if t < te - TL.ROLL:
            return None
        u = clamp((t - (te - TL.ROLL)) / TL.ROLL)
        e = ease_out(u)
        D = 2 * math.pi * 0.42 * H[i] * 2          # two turns of a roll
        x = XS[i] + D * (1 - e)
        ang = 4 * math.pi * (1 - e)
        z = 0.10 * H[i] * abs(math.sin(4 * math.pi * (1 - e))) * (1 - e)
        wob += 0.10 * spring(t, te, 0.32, 1.5)
    # the squeeze ("too tight") on the eighth before the crab leaves shell i
    if i < TL.G:
        u = (t - (TL.T_SQ[i] - 0.06)) / 0.22
        if 0 <= u <= 1:
            sq = 1 - 0.09 * math.sin(math.pi * u) * math.cos(3 * math.pi * u)
            wob += 0.05 * math.sin(2 * math.pi * 2 * u) * (1 - u)
    # bounce when the crab lands in it
    if i >= 1:
        tl = TL.T_LAND[i - 1]
        sq -= 0.06 * spring(t, tl, 0.30, 1.0)
    # ladder: little hop on its glint, and the last hop on the strum
    hop = 0.12 * H[i] * bump(t, TL.T_GLINT[i] - 0.06, 0.24) * (0.4 + 0.6 * (i < TL.G))
    hop += 0.16 * H[i] * bump(t, TL.T_STRUM - 0.12 + 0.02 * i, 0.34)
    return {"x": x, "z": z + hop, "ang": ang, "sq": sq, "wob": wob}


def blink_amt(t):
    b = 0.0
    for tb in TL.T_BLINKS:
        b = max(b, bump(t, tb - 0.06, 0.16))
    return b


def crab_state(t):
    """returns (root position, scale, yaw, roll, pose dict)."""
    P = {"t": t, "eye_yaw": 0.0, "blink": blink_amt(t), "air": 0.0, "squash": 1.0, "liftR": 0.0, "liftL": 0.0,
         "swingR": 0.0, "openR": 0.15, "openL": 0.15, "eye_big": 1.0, "eye_rise": 1.0, "step": 0.0, "eye_pitch": 0.0}
    n = TL.landed(t)
    cur = n
    roll = 0.0
    hopping = None
    for j in range(TL.G):
        if TL.T_HOP[j] <= t < TL.T_LAND[j]:
            hopping = j
    if hopping is not None:
        j = hopping
        u = (t - TL.T_HOP[j]) / TL.HOP
        p0, s0 = crab_home(j)
        p1, s1 = crab_home(j + 1)
        e = ease(u)
        pos = p0.lerp(p1, e)
        pos.z += (0.75 * H[j + 1] + 0.25) * math.sin(math.pi * u) * (1 - 0.25 * u)
        pos.y -= 0.35 * H[j] * math.sin(math.pi * u)
        scl = lerp(s0, s1, ease(u))
        P["air"] = math.sin(math.pi * min(1.0, u * 1.4)) ** 0.6 if u < 0.85 else (1 - u) / 0.15 * 0.7
        roll = math.radians(-16) * math.sin(math.pi * u)
        P["eye_big"] = 1.12
        P["liftR"] = 0.35 * math.sin(math.pi * u)
        P["liftL"] = 0.35 * math.sin(math.pi * u)
        return pos, scl, 0.0, roll, P
    pos, scl = crab_home(cur)
    # follow the shell while it wobbles
    ss = shell_state(cur, t)
    if ss is not None:
        pos = pos.copy()
        pos.z += ss["z"] + (ss["sq"] - 1) * AP_C[2] * H[cur]
    # landing squash
    if cur >= 1:
        u = (t - TL.T_LAND[cur - 1]) / 0.26
        if 0 <= u < 1:
            P["squash"] = 1 - 0.16 * math.sin(math.pi * u) * (1 - u)
    # too tight: eyes pop wide, a little squish just before the hop
    if cur < TL.G:
        P["eye_big"] = 1 + 0.18 * bump(t, TL.T_SQ[cur] - 0.08, 0.26)
        P["squash"] *= 1 - 0.07 * bump(t, TL.T_SQ[cur] - 0.06, 0.20)
    # intro: rise out of the shell, look left, look right, snip
    if t < TL.T_RISE1 + 0.3:
        u = clamp((t - TL.T_RISE0) / (TL.T_RISE1 - TL.T_RISE0))
        e = ease_out(u)
        inward = Vector(AP_N) * (-(1 - e) * 1.05 * scl)
        pos = pos + inward + Vector((0, 0, -(1 - e) * 0.35 * scl))
        P["eye_rise"] = 0.55 + 0.45 * ease(u * 1.6)
        P["air"] = 0.8 * (1 - e)
        P["squash"] *= 1 - 0.12 * bump(t, TL.T_RISE1, 0.28)
    yaw = 0.0
    if t < 5.6:
        look = -32 * (ease((t - TL.T_LOOK_L[0]) / 0.3) - ease((t - TL.T_LOOK_R[0]) / 0.3)) + \
            36 * (ease((t - TL.T_LOOK_R[0]) / 0.3) - ease((t - 5.0) / 0.3))
        P["eye_yaw"] = look
        yaw = math.radians(0.25 * look)
        P["eye_pitch"] = 6 * bump(t, 1.2, 1.0)
    for ts in TL.T_SNIP:
        P["openR"] = max(P["openR"], 0.15 + 0.85 * bump(t, ts - 0.12, 0.22))
        P["openL"] = max(P["openL"], 0.15 + 0.65 * bump(t, ts - 0.10, 0.20))
    # in the big shell: wave the big claw at the camera
    if TL.T_WAVE0 - 0.25 <= t < TL.T_WAVE1 + 0.25:
        up = ease((t - (TL.T_WAVE0 - 0.25)) / 0.25) * (1 - ease((t - TL.T_WAVE1) / 0.25))
        P["liftR"] = up
        P["swingR"] = up * math.sin(2 * math.pi * (t - TL.T_WAVE0) / 0.5)
        P["openR"] = 0.15 + 0.5 * up
        yaw = math.radians(-4 * up)
    # ladder: look along the trail, then back at the camera; cheer with both claws, hop on the strum
    if t >= TL.T_PULL0:
        P["eye_yaw"] = -38 * ease((t - 14.4) / 0.3) * (1 - ease((t - 16.9) / 0.3))
        up = ease((t - (TL.T_CHEER - 0.2)) / 0.25)
        P["liftR"] = up
        P["liftL"] = up
        P["swingR"] = 0.4 * up * math.sin(2 * math.pi * (t - TL.T_CHEER) / 1.0)
        P["openR"] = P["openL"] = 0.15 + 0.6 * up * (0.5 + 0.5 * math.sin(2 * math.pi * (t - TL.T_CHEER) / 0.5))
        hop = bump(t, TL.T_STRUM - 0.12 + 0.02 * (NS - 1), 0.34)
        if hop > 0:
            P["air"] = 0.4 * hop
    P["step"] = 2 * math.pi * t / 1.0
    return pos, scl, yaw, roll, P


CAM_TAU = 0.40


def lagged(t, vals):
    """vals[0] before the first landing, vals[j+1] after landing j, followed with a lag."""
    v = vals[0]
    for j in range(TL.G):
        if t > TL.T_HOP[j]:
            v += (vals[j + 1] - vals[j]) * (1 - math.exp(-(t - TL.T_HOP[j]) / CAM_TAU))
    return v


def frame_center(i):
    """x the camera frames for shell i: between it and the next shell (so the next home shows on the right)."""
    if i + 1 < NS:
        return lerp(XS[i], XS[i + 1], 0.45)
    return XS[i]


def camera_pose(t):
    """(target, dist, az deg, el deg, fstop, size)."""
    xs = [frame_center(i) for i in range(NS)]
    hs = list(H)

    def pose_abc(tt):
        h = lagged(tt, hs)
        x = lagged(tt, xs)
        if tt < TL.T_LAND[0]:
            u = tt / TL.T_LAND[0]
            f, az, el = lerp(0.40, 0.33, ease((u - 0.55) / 0.45)), lerp(-12, -6, ease(u)), 5.0
        elif tt < TL.L + 0.3:
            f, az, el = 0.31, -6.0, 5.0
        else:
            u = ease((tt - TL.L - 0.3) / 1.6)
            f, az, el = lerp(0.31, 0.40, u), -6.0 + 2 * u, 5.0
            x = lerp(x, XS[-1] + 0.05 * H[-1], u)
        d = h / (f * 2 * TANV)
        zt = 0.52 * h
        return Vector((x, 0.0, zt)), d, az, el, h

    if t < TL.T_PULL0:
        tgt, d, az, el, h = pose_abc(t)
        return tgt, d, az, el, h
    tgt0, d0, az0, el0, h0 = pose_abc(TL.T_PULL0)
    d1 = WROW * 1.02 / (2 * TANH)
    tgt1 = Vector((XC + 0.03 * WROW, 0.0, 0.22 * H[-1]))
    u = ease((t - TL.T_PULL0) / (TL.T_PULL1 - TL.T_PULL0 + 0.4))
    drift = (t - TL.T_PULL1) / (TL.DUR - TL.T_PULL1) if t > TL.T_PULL1 else 0.0
    # pull back on a log scale so the move feels steady
    d = math.exp(lerp(math.log(d0), math.log(d1), u)) * (1 - 0.035 * drift)
    tgt = tgt0.lerp(tgt1, u)
    return tgt, d, lerp(az0, 10.0, u) + 2.5 * drift, lerp(el0, 7.5, u), lerp(h0, WROW * 0.22, u)


def apply(S, t):
    # shells
    for i, o in enumerate(S["shells"]):
        st = shell_state(i, t)
        o.hide_render = st is None
        if st is None:
            continue
        zc = 0.45 * H[i]
        M = (Matrix.Translation((st["x"], 0, st["z"] + zc)) @ Matrix.Rotation(st["ang"] + st["wob"], 4, "Y") @
             Matrix.Translation((0, 0, -zc)) @
             Matrix.Diagonal((H[i] * (2 - st["sq"]) ** 0.5, H[i] * (2 - st["sq"]) ** 0.5, H[i] * st["sq"], 1)))
        o.matrix_world = M
    # crab
    pos, scl, yaw, roll, P = crab_state(t)
    M_root = Matrix.Translation(pos) @ Matrix.Rotation(yaw, 4, "Z") @ Matrix.Rotation(roll, 4, "Y") @ \
        Matrix.Diagonal((scl, scl, scl, 1))
    pose_crab(S["crab"], M_root, P)
    # wash: far back, then it rolls in softly on the strum and slides back
    u = ease((t - TL.T_FOAM0) / (TL.T_FOAM1 - TL.T_FOAM0 + 0.6))
    back = ease((t - TL.T_STRUM - 0.4) / 2.0)
    edge = lerp(44.0 + 1.5 * math.sin(2 * math.pi * t / 7.0), 7.5, u * (1 - 0.35 * back))
    S["wash"].location = (0, edge, 0.004)
    S["sand"].active_material.node_tree.nodes["edge"].outputs[0].default_value = max(edge, 7.5)
    # camera
    tgt, dist, az, el, size = camera_pose(t)
    a, e = math.radians(az), math.radians(el)
    cam = S["cam"]
    cam.location = (tgt.x + dist * math.sin(a) * math.cos(e), tgt.y - dist * math.cos(a) * math.cos(e),
                    tgt.z + dist * math.sin(e))
    fwd = (tgt - Vector(cam.location)).normalized()
    cam.rotation_euler = fwd.to_track_quat("-Z", "Y").to_euler()
    focus_on = Vector(pos) if t < TL.T_PULL0 + 0.6 else tgt
    cam.data.dof.focus_distance = max(0.1, (focus_on - Vector(cam.location)).dot(fwd))
    cam.data.dof.aperture_fstop = 0.55 * dist / 8.0 if t < TL.T_PULL0 else lerp(0.55 * 8.6 / 8.0, 2.2, ease((t - TL.T_PULL0) / 2.0)) * dist / 8.6
    rig = S["rig"]
    rig.location = tgt
    rig.scale = (size, size, size)
    wake = 0.55 + 0.45 * ease(t / 1.6)
    for name, (o, e0) in S["lights"].items():
        o.data.energy = e0 * size * size * wake
    S["sun"].data.energy = 4.5 * wake
    for o, k in S["halo"]:
        o.color = (*o.color[:3], k * (0.6 + 0.4 * ease(t / 2.0)))
    # sea glints: discs on the far water, sized for a bokeh of a few tens of pixels
    cl = Vector(cam.location)
    for b in S["bokeh"]:
        x, y = b["p"]
        p = Vector((x + 0.6 * math.sin(0.2 * t + b["ph"]), y, 0.25))
        D = (p - cl).length
        r = D * TANH * b["px"] / 960.0
        b["o"].location = p
        b["o"].scale = (r, r, r)
        tw = max(0.0, math.sin(b["w"] * t + b["ph"])) ** 2
        b["o"].color = (*b["c"], 1.6 * b["k"] * (0.15 + 0.85 * tw) * wake)
    # glints on the ladder, one per shell, small to big
    act = [(k, tg) for k, tg in enumerate(TL.T_GLINT) if 0 <= t - tg < 0.5][-3:]
    for s_i, (root, sp, sp2) in enumerate(S["stars"]):
        if s_i >= len(act):
            for ob in (root, sp, sp2):
                ob.hide_render = True
            continue
        k, tg = act[s_i]
        u = (t - tg) / 0.5
        amp = math.sin(math.pi * min(1, u / 0.25)) if u < 0.25 else (1 - u) / 0.75
        amp = max(0.0, amp)
        st = shell_state(k, t)
        top = Vector((XS[k] + 0.05 * H[k], -0.55 * H[k], st["z"] + 0.78 * H[k]))
        L_ = 0.75 * H[k] ** 0.7 * (0.5 + 0.5 * amp)
        w_ = 0.06 * L_
        for ob, sc_, a_ in ((root, (L_, w_, 1), 6.0), (sp, (w_, L_ * 0.8, 1), 6.0), (sp2, (0.30 * L_, 0.30 * L_, 1), 3.0)):
            ob.location = top
            ob.scale = sc_
            ob.hide_render = amp <= 0.01
            ob.color = (1.0, 0.88, 0.66, a_ * amp)
    # sand puffs on each landing
    puffs = [(tl, j + 1) for j, tl in enumerate(TL.T_LAND) if 0 <= t - tl < 0.6]
    if TL.T_RISE1 <= t < TL.T_RISE1 + 0.6:
        puffs.append((TL.T_RISE1, 0))
    for k, g in enumerate(S["grains"]):
        bi = k // 24
        if bi >= len(puffs):
            g["o"].hide_render = True
            continue
        tl, i = puffs[bi]
        u = (t - tl) / 0.6
        h = H[i]
        base = Vector((XS[i] + AP_C[0] * h, AP_C[1] * h - 0.15 * h, 0.0))
        rr = 0.9 * h * g["v"] * ease_out(u)
        x = base.x + rr * math.cos(g["a"])
        y = base.y + 0.5 * rr * math.sin(g["a"])
        z = h * (0.55 * g["up"] * u - 0.9 * u * u)
        g["o"].hide_render = z < -0.01
        g["o"].location = (x, y, max(0.0, z) + 0.01 * h)
        s_ = g["r"] * h * (1 - 0.6 * u)
        g["o"].scale = (s_, s_, s_)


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
    ap.add_argument("--cam", default="", help="debug: camera x,y,z,tx,ty,tz[,lens]")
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
    for t, path in jobs:
        if os.path.exists(path) and a.frames:
            continue
        apply(S, t)
        if a.cam:
            v = [float(x) for x in a.cam.split(",")]
            cam = S["cam"]
            cam.location = v[:3]
            fwd = (Vector(v[3:6]) - Vector(v[:3]))
            cam.rotation_euler = fwd.normalized().to_track_quat("-Z", "Y").to_euler()
            cam.data.dof.focus_distance = fwd.length
            cam.data.dof.aperture_fstop = 8.0
            if len(v) > 6:
                cam.data.lens = v[6]
        sc.render.filepath = path + ".tmp.png"
        bpy.ops.render.render(write_still=True)
        os.replace(path + ".tmp.png", path)
        print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
