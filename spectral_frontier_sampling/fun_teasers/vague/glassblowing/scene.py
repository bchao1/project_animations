"""Glassblowing teaser: Blender (bpy 4.5) scene + per-frame animation + render. No text on screen.

A dark glass studio lit by the furnace. A hot gather on the end of a blowpipe grows into a bubble, one small breath per
beat (diameter proportional to the real latent side, OURS[35]). The cane pattern inside sharpens with the real
spectral frontier (textures from make_textures.py). The pipe swings down, gravity draws the bubble into a vase, it cools
from orange to clear glass, cracks off onto the steel table, and the 11 earlier sizes appear in a row beside it.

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
import bmesh
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import timeline as TL  # noqa: E402

TEX = os.path.join(HERE, "data", "tex")
S = TL.S
ZF = 6.5                      # height of the pipe end in A..C (table top at z = 0)
RN = 0.075                    # neck radius at the pipe (world units, does not grow)
RP = 0.05                     # pipe radius
LENS = 70.0
TANV = math.tan(math.atan(18.0 * 9 / 16 / LENS))
TANH = 18.0 / LENS
NSEG, NR = 160, 150


# ------------------------------------------------------------------ helpers
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def ease_out(x):
    x = clamp(x)
    return 1 - (1 - x) ** 3


def back_out(x, s=1.2):
    x = clamp(x) - 1
    return 1 + (s + 1) * x ** 3 + s * x ** 2


def lerp(a, b, x):
    return a + (b - a) * x


# ------------------------------------------------------------------ profiles (world units, z down from the pipe end)
YG = np.concatenate([np.arange(NR) / NR, [1.0]])      # NR rings + the tip pole


def _smooth(y, v, sig):
    k = np.exp(-0.5 * (np.arange(-60, 61) / (sig * 400)) ** 2)
    k /= k.sum()
    return np.convolve(np.pad(v, 60, mode="edge"), k, mode="valid")


_VY = np.linspace(0, 1, 401)
_VR = _smooth(_VY, np.interp(_VY, [0, 0.06, 0.18, 0.30, 0.45, 0.62, 0.78, 0.90, 0.955, 0.975, 0.99, 1.0],
                             [0.085, 0.075, 0.072, 0.13, 0.33, 0.46, 0.44, 0.34, 0.27, 0.24, 0.12, 0.0]), 0.02)
_VR[-12:] = np.linspace(_VR[-12], 0.0, 12) * 0 + np.interp(_VY[-12:], [_VY[-12], 1.0], [_VR[-12], 0.0])


def bubble_prof(D):
    R = D / 2
    Ln = 0.08 + 0.06 * D
    yn = 0.10
    ph0 = math.asin(min(0.95, 1.4 * RN / R))
    z = np.empty_like(YG)
    r = np.empty_like(YG)
    nk = YG < yn
    s = YG[nk] / yn
    z[nk] = -Ln * s
    r[nk] = RN * (1 + 0.4 * s ** 2)
    ph = ph0 + (math.pi - ph0) * (YG[~nk] - yn) / (1 - yn)
    z[~nk] = -Ln - 1.06 * R * (math.cos(ph0) - np.cos(ph))
    r[~nk] = R * np.sin(ph)
    return z, r


def vase_prof(D, a):
    """a = 1: still on the pipe (cone of glass to the pipe); a = 0: cracked off (a rolled lip)."""
    ym = 0.05
    Hv = 1.45 * D
    Lm = a * (0.10 + 0.05 * D) + (1 - a) * 0.025 * D
    rlip = D * _VR[0]
    z = np.empty_like(YG)
    r = np.empty_like(YG)
    m = YG < ym
    s = YG[m] / ym
    z[m] = -Lm * s
    r[m] = lerp(lerp(RN, rlip, s ** 0.7), rlip * (1 + 0.15 * (1 - s)), 1 - a)
    yy = (YG[~m] - ym) / (1 - ym)
    z[~m] = -Lm - Hv * np.minimum(yy, 0.975) / 0.975
    r[~m] = D * np.interp(yy, _VY, _VR)
    return z, r


def piece_prof(D, morph, a):
    zb, rb = bubble_prof(D)
    if morph <= 0:
        return zb, rb
    zv, rv = vase_prof(D, a)
    return lerp(zb, zv, morph), lerp(rb, rv, morph)


def vase_height(D):
    z, r = vase_prof(D, 0.0)
    return -z.min()


# ------------------------------------------------------------------ geometry
def piece_mesh(name):
    """rings of NSEG verts (NR rings) + a tip pole; UV u = angle, v = 1 - y. Vertex order = ring-major, pole last."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    rings = []
    for k in range(NR):
        rings.append([bm.verts.new((0, 0, -k)) for s in range(NSEG)])
    pole = bm.verts.new((0, 0, -NR))
    for k in range(NR - 1):
        ya, yb = YG[k], YG[k + 1]
        for s in range(NSEG):
            s2 = (s + 1) % NSEG
            f = bm.faces.new((rings[k][s], rings[k + 1][s], rings[k + 1][s2], rings[k][s2]))
            u0, u1 = s / NSEG, (s + 1) / NSEG
            for lp, (uu, vv) in zip(f.loops, ((u0, 1 - ya), (u0, 1 - yb), (u1, 1 - yb), (u1, 1 - ya))):
                lp[uv].uv = (uu, vv)
    ya = YG[NR - 1]
    for s in range(NSEG):
        s2 = (s + 1) % NSEG
        f = bm.faces.new((rings[NR - 1][s], pole, rings[NR - 1][s2]))
        for lp, (uu, vv) in zip(f.loops, ((s / NSEG, 1 - ya), ((s + 0.5) / NSEG, 0.0), ((s + 1) / NSEG, 1 - ya))):
            lp[uv].uv = (uu, vv)
    bm.verts.index_update()
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return me


_PH = -math.pi + 2 * math.pi * np.arange(NSEG) / NSEG


def set_shape(me, z, r):
    co = np.zeros((NR * NSEG + 1, 3))
    rr = r[:NR, None]
    co[:NR * NSEG, 0] = (rr * np.sin(_PH)[None]).ravel()
    co[:NR * NSEG, 1] = (-rr * np.cos(_PH)[None]).ravel()
    co[:NR * NSEG, 2] = np.repeat(z[:NR], NSEG)
    co[-1] = (0, 0, z[NR])
    me.vertices.foreach_set("co", co.ravel())
    me.update()


# ------------------------------------------------------------------ materials
def node(nt, kind, **kw):
    n = nt.nodes.new(kind)
    for k, v in kw.items():
        setattr(n, k, v)
    return n


def value(nt, name, v):
    n = node(nt, "ShaderNodeValue")
    n.name = name
    n.outputs[0].default_value = v
    return n


def math_(nt, op, a, b=None, c=None):
    n = node(nt, "ShaderNodeMath", operation=op)
    for i, x in enumerate((a, b, c)):
        if x is None:
            continue
        if isinstance(x, (int, float)):
            n.inputs[i].default_value = x
        else:
            nt.links.new(x, n.inputs[i])
    return n.outputs[0]


def mat_glass(name, img):
    """clear glass with cane threads (texture RGBA: colour + cover), hot glow (blackbody) and a fade-in alpha."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    t = node(nt, "ShaderNodeTexImage")
    t.image = img
    t.interpolation = "Cubic"
    t.name = "tex"
    heat = value(nt, "heat", 0.0)
    temp = value(nt, "temp", 1300.0)
    fade = value(nt, "fade", 1.0)
    al = t.outputs["Alpha"]
    mix = node(nt, "ShaderNodeMix", data_type="RGBA")
    mix.inputs["A"].default_value = (0.93, 0.96, 0.98, 1)
    nt.links.new(al, mix.inputs["Factor"])
    nt.links.new(t.outputs["Color"], mix.inputs["B"])
    nt.links.new(mix.outputs["Result"], p.inputs["Base Color"])
    nt.links.new(math_(nt, "MULTIPLY_ADD", al, -0.55, 1.0), p.inputs["Transmission Weight"])
    nt.links.new(math_(nt, "MULTIPLY_ADD", al, 0.22, 0.015), p.inputs["Roughness"])
    p.inputs["IOR"].default_value = 1.5
    bb = node(nt, "ShaderNodeBlackbody")
    nt.links.new(temp.outputs[0], bb.inputs["Temperature"])
    tint = node(nt, "ShaderNodeMix", data_type="RGBA")
    tint.inputs["Factor"].default_value = 0.4
    tint.inputs["A"].default_value = (1, 1, 1, 1)
    nt.links.new(t.outputs["Color"], tint.inputs["B"])
    mul = node(nt, "ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
    mul.inputs["Factor"].default_value = 1.0
    nt.links.new(bb.outputs[0], mul.inputs["A"])
    nt.links.new(tint.outputs["Result"], mul.inputs["B"])
    nt.links.new(mul.outputs["Result"], p.inputs["Emission Color"])
    es = math_(nt, "MULTIPLY", math_(nt, "MULTIPLY_ADD", al, -0.5, 1.0), heat.outputs[0])
    nt.links.new(es, p.inputs["Emission Strength"])
    nt.links.new(fade.outputs[0], p.inputs["Alpha"])
    return m


def mat_pipe(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (0.30, 0.29, 0.28, 1)
    p.inputs["Metallic"].default_value = 1.0
    p.inputs["Roughness"].default_value = 0.32
    heat = value(nt, "heat", 0.0)
    tc = node(nt, "ShaderNodeTexCoord")
    sep = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs[0])
    g = math_(nt, "EXPONENT", math_(nt, "MULTIPLY", sep.outputs["Z"], -3.0))
    nt.links.new(math_(nt, "MULTIPLY", g, heat.outputs[0]), p.inputs["Emission Strength"])
    bb = node(nt, "ShaderNodeBlackbody")
    bb.inputs["Temperature"].default_value = 1000.0
    nt.links.new(bb.outputs[0], p.inputs["Emission Color"])
    return m


def mat_emit_objcolor(name, strength):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    out = nt.nodes["Material Output"]
    oi = node(nt, "ShaderNodeObjectInfo")
    em = node(nt, "ShaderNodeEmission")
    nt.links.new(oi.outputs["Color"], em.inputs["Color"])
    nt.links.new(math_(nt, "MULTIPLY", oi.outputs["Alpha"], strength), em.inputs["Strength"])
    nt.links.new(em.outputs[0], out.inputs["Surface"])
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
        fall = math_(nt, "POWER", fall, 2.2)
    oi = node(nt, "ShaderNodeObjectInfo")
    em = node(nt, "ShaderNodeEmission")
    nt.links.new(oi.outputs["Color"], em.inputs["Color"])
    nt.links.new(math_(nt, "MULTIPLY", oi.outputs["Alpha"], fall), em.inputs["Strength"])
    tr = node(nt, "ShaderNodeBsdfTransparent")
    add = node(nt, "ShaderNodeAddShader")
    nt.links.new(tr.outputs[0], add.inputs[0])
    nt.links.new(em.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], out.inputs["Surface"])
    return m


def mat_shimmer(name):
    """heat haze: a camera-facing sheet that bends rays a little (refraction, IOR 1.03, moving noise normal),
    masked to a soft disc; strength = obj alpha. Elsewhere it is fully transparent."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    out = nt.nodes["Material Output"]
    tc = node(nt, "ShaderNodeTexCoord")
    mp = node(nt, "ShaderNodeMapping")
    mp.name = "map"
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nz = node(nt, "ShaderNodeTexNoise", noise_dimensions="4D")
    nz.name = "noise"
    nz.inputs["Scale"].default_value = 2.2
    nz.inputs["Detail"].default_value = 3.0
    nt.links.new(mp.outputs[0], nz.inputs["Vector"])
    bump = node(nt, "ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.4
    nt.links.new(nz.outputs["Fac"], bump.inputs["Height"])
    ln = node(nt, "ShaderNodeVectorMath", operation="LENGTH")
    nt.links.new(tc.outputs["Object"], ln.inputs[0])
    mr = node(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    mr.inputs["From Min"].default_value = 0.2
    mr.inputs["From Max"].default_value = 1.0
    mr.inputs["To Min"].default_value = 1.0
    mr.inputs["To Max"].default_value = 0.0
    nt.links.new(ln.outputs["Value"], mr.inputs["Value"])
    oi = node(nt, "ShaderNodeObjectInfo")
    nt.links.new(math_(nt, "MULTIPLY", oi.outputs["Alpha"], mr.outputs["Result"]), bump.inputs["Strength"])
    rf = node(nt, "ShaderNodeBsdfRefraction")
    rf.inputs["IOR"].default_value = 1.03
    rf.inputs["Roughness"].default_value = 0.0
    nt.links.new(bump.outputs["Normal"], rf.inputs["Normal"])
    nt.links.new(rf.outputs[0], out.inputs["Surface"])
    return m


def mat_floor():
    m = bpy.data.materials.new("floor")
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (0.05, 0.045, 0.042, 1)
    p.inputs["Metallic"].default_value = 0.85
    p.inputs["Roughness"].default_value = 0.16
    nz = node(nt, "ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 3.0
    rr = math_(nt, "MULTIPLY_ADD", nz.outputs["Fac"], 0.12, 0.10)
    nt.links.new(rr, p.inputs["Roughness"])
    tc = node(nt, "ShaderNodeTexCoord")
    sep = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs[0])
    cx = node(nt, "ShaderNodeCombineXYZ")
    nt.links.new(sep.outputs["X"], cx.inputs["X"])
    nt.links.new(sep.outputs["Y"], cx.inputs["Y"])
    ln = node(nt, "ShaderNodeVectorMath", operation="LENGTH")
    nt.links.new(cx.outputs[0], ln.inputs[0])
    mr = node(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    mr.inputs["From Min"].default_value = 12.0
    mr.inputs["From Max"].default_value = 34.0
    mr.inputs["To Min"].default_value = 1.0
    mr.inputs["To Max"].default_value = 0.0
    nt.links.new(ln.outputs["Value"], mr.inputs["Value"])
    fv = value(nt, "fade", 1.0)
    nt.links.new(math_(nt, "MULTIPLY", mr.outputs["Result"], fv.outputs[0]), p.inputs["Alpha"])
    return m


# ------------------------------------------------------------------ layout of the row (D)
def slots():
    w = [0.95 * s for s in S]
    X = [0.0] * 12
    for i in range(10, -1, -1):
        X[i] = X[i + 1] - (w[i + 1] / 2 + 0.16 + 0.07 * S[i] + w[i] / 2)
    left, right = X[0] - w[0] / 2, X[11] + w[11] / 2
    return X, 0.5 * (left + right), right - left


XS, XC, WROW = slots()
HV11 = vase_height(S[11])


# ------------------------------------------------------------------ scene
IMG = {}


def tex(step):
    name = "p_final.png" if step >= 49 else f"p_s{step:02d}.png"
    if name not in IMG:
        im = bpy.data.images.load(os.path.join(TEX, name), check_existing=True)
        im.alpha_mode = "CHANNEL_PACKED"
        IMG[name] = im
    return IMG[name]


def build():
    sc = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    rnd = random.Random(7)

    def link(o):
        sc.collection.objects.link(o)
        return o

    # the piece on the pipe (mesh rebuilt each frame) and the 11 earlier pieces on the table
    pieces = []
    for i in range(12):
        me = piece_mesh(f"piece{i}")
        m = mat_glass(f"glass{i}", tex(49 if i == 11 else TL.BORN[i]))
        me.materials.append(m)
        o = link(bpy.data.objects.new(f"piece{i}", me))
        o.rotation_mode = "ZYX"
        o.visible_shadow = False
        sol = o.modifiers.new("solid", "SOLIDIFY")
        sol.offset = -1
        sol.use_even_offset = True
        sol.use_rim = True
        if i < 11:
            z, r = vase_prof(S[i], 0.0)
            set_shape(me, z, r)
            sol.thickness = 0.05 / S[i] ** 0.5 * S[i] * 0.6
            o.location = (XS[i], 0.0, -z.min())
            o.rotation_euler = (0, 0, rnd.uniform(0, 6.28))
        pieces.append({"o": o, "mat": m, "sol": sol})

    # blowpipe (cylinder along local +z from the pipe end)
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=RP, depth=30, location=(0, 0, 15 - 0.05))
    tmp = bpy.context.object
    pipe_me = tmp.data
    pipe_me.transform(__import__("mathutils").Matrix.Translation((0, 0, 15 - 0.05)))
    bpy.data.objects.remove(tmp, do_unlink=True)
    for p in pipe_me.polygons:
        p.use_smooth = True
    pipe_me.materials.append(mat_pipe("pipe"))
    pipe = link(bpy.data.objects.new("pipe", pipe_me))
    pipe.rotation_mode = "ZYX"

    # steel table (appears in C)
    bpy.ops.mesh.primitive_plane_add(size=120, location=(XC, 6.0, 0.0))
    floor = bpy.context.object
    floor.data.materials.append(mat_floor())

    rig = link(bpy.data.objects.new("rig", None))

    def area(name, loc, rot, size, color, energy, shape="DISK", size_y=None, parent=rig):
        ld = bpy.data.lights.new(name, "AREA")
        ld.shape = shape
        ld.size = size
        if size_y:
            ld.size_y = size_y
        ld.color = color
        ld.energy = energy
        o = link(bpy.data.objects.new(name, ld))
        o.parent = parent
        o.location = loc
        o.rotation_euler = rot
        o.visible_camera = False
        return o

    def aim_at(o, target):
        d = Vector(target) - o.matrix_world.translation if o.parent is None else Vector(target) - Vector(o.location)
        o.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()

    lights = {}
    lights["key"] = (area("key", (-2.4, -3.0, 2.6), (0, 0, 0), 2.4, (1.0, 0.86, 0.70), 150), 150)
    lights["strip"] = (area("strip", (3.2, 1.8, 0.8), (0, 0, 0), 0.35, (0.70, 0.80, 1.0), 260, "RECTANGLE", 4.5), 260)
    lights["strip"][0].visible_transmission = False
    lights["top"] = (area("top", (0.4, -0.6, 4.0), (0, 0, 0), 3.0, (1.0, 0.92, 0.82), 90), 90)
    for nm in ("key", "strip", "top"):
        aim_at(lights[nm][0], (0, 0, 0))
    furn_c = Vector((-5.5, 20.0, ZF - 0.8))
    fl = area("furnace", tuple(furn_c), (0, 0, 0), 4.0, (1.0, 0.50, 0.17), 9000, parent=None)
    aim_at(fl, (0, 0, ZF - 1.0))
    pd = bpy.data.lights.new("core", "POINT")
    pd.shadow_soft_size = 0.3
    pd.color = (1.0, 0.45, 0.12)
    core = link(bpy.data.objects.new("core", pd))

    # furnace mouth glow (world-fixed), wall halo, bokeh (rig), embers (world)
    emis = mat_emit_objcolor("emit", 1.0)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1, segments=12, ring_count=6)
    sph = bpy.context.object.data
    bpy.data.objects.remove(bpy.context.object, do_unlink=True)
    sph.materials.append(emis)
    bpy.ops.mesh.primitive_plane_add(size=2)
    disc = bpy.context.object.data
    bpy.data.objects.remove(bpy.context.object, do_unlink=True)
    disc_b = disc.copy()
    disc_b.materials.append(mat_glow("bokeh", 0.72, 1.0))
    disc_g = disc.copy()
    disc_g.materials.append(mat_glow("soft", 0.0, 1.0, gauss=True))
    disc_m = disc.copy()
    disc_m.materials.append(mat_glow("mouth", 0.80, 1.0))
    disc_s = disc.copy()
    disc_s.materials.append(mat_shimmer("shimmer"))

    def flat(name, me, loc, scale, color, parent=None):
        o = link(bpy.data.objects.new(name, me))
        o.parent = parent
        o.visible_shadow = False
        o.visible_diffuse = False
        o.visible_glossy = name.startswith("mouth")
        o.location = loc
        o.rotation_euler = (math.radians(90), 0, 0)
        o.scale = scale
        o.color = color
        return o
    glows = [
        (flat("mouth", disc_m, furn_c + Vector((0, 0.5, 0)), (2.2, 2.2, 1), (1.0, 0.52, 0.16, 7.0)), 7.0),
        (flat("mouth_core", disc_g, furn_c + Vector((0, 0.3, 0.1)), (1.7, 1.7, 1), (1.0, 0.78, 0.42, 6.0)), 6.0),
        (flat("wallglow", disc_g, furn_c + Vector((0, 1.0, 0)), (9.0, 7.0, 1), (0.55, 0.16, 0.05, 0.9)), 0.9),
        (flat("wallglow2", disc_g, (6.0, 24.0, ZF + 2.0), (12.0, 8.0, 1), (0.25, 0.08, 0.04, 0.5)), 0.5),
    ]
    bokeh = []
    for k in range(26):
        o = flat(f"bokeh{k}", disc_b, (0, 0, 0), (1, 1, 1), (1, 1, 1, 0), parent=rig)
        bokeh.append({"o": o, "p": (rnd.uniform(-7.5, 7.5), rnd.uniform(6.0, 12.0), rnd.uniform(-3.0, 4.5)),
                      "r": rnd.uniform(0.12, 0.38), "ph": rnd.uniform(0, 6.28), "w": rnd.uniform(0.3, 1.0),
                      "c": rnd.choice([(1.0, 0.52, 0.16), (1.0, 0.64, 0.26), (0.95, 0.40, 0.12), (1.0, 0.75, 0.45)]),
                      "k": rnd.uniform(0.35, 1.0)})
    embers = []
    for k in range(140):
        L = (1.0, 2.4, 5.0)[k % 3]
        o = flat(f"ember{k}", disc_g, (0, 0, 0), (1, 1, 1), (1, 1, 1, 0))
        embers.append({"o": o, "L": L, "p": (rnd.uniform(-3.0, 3.0) * L + 1.0, rnd.uniform(-1.0, 3.5) * L,
                                              rnd.uniform(0, 3.2)),
                       "r": rnd.uniform(0.008, 0.02) * L ** 0.8, "ph": rnd.uniform(0, 6.28), "v": rnd.uniform(0.05, 0.12),
                       "c": rnd.choice([(1.0, 0.45, 0.10), (1.0, 0.60, 0.20), (1.0, 0.35, 0.08)])})
    sparks = []
    for k in range(24):
        o = link(bpy.data.objects.new(f"spark{k}", sph))
        o.visible_shadow = False
        o.visible_diffuse = False
        o.rotation_mode = "QUATERNION"
        sparks.append({"o": o, "a": rnd.uniform(0, 6.28), "e": rnd.uniform(-0.6, 0.6), "s": rnd.uniform(0.6, 1.3),
                       "r": rnd.uniform(0.006, 0.012)})
    glints = []
    for i in range(12):
        o = flat(f"glint{i}", disc_g, (0, 0, 0), (1, 1, 1), (1.0, 0.92, 0.75, 0))
        glints.append(o)
    shimmer = flat("shimmer", disc_s, (0, 0, 0), (1, 1, 1), (1, 1, 1, 0), parent=rig)
    shimmer.visible_glossy = False
    shimmer.visible_transmission = True

    # camera
    cd = bpy.data.cameras.new("cam")
    cd.lens = LENS
    cd.sensor_width = 36
    cd.sensor_fit = "HORIZONTAL"
    cd.dof.use_dof = True
    cd.dof.aperture_blades = 0
    cam = link(bpy.data.objects.new("cam", cd))
    sc.camera = cam
    aim = link(bpy.data.objects.new("aim", None))
    c = cam.constraints.new("TRACK_TO")
    c.target = aim
    c.track_axis = "TRACK_NEGATIVE_Z"
    c.up_axis = "UP_Y"
    for b in [x["o"] for x in bokeh + embers] + [g for g, _ in glows] + glints + [shimmer]:
        b.rotation_euler = (0, 0, 0)
        cr = b.constraints.new("COPY_ROTATION")
        cr.target = cam

    w = sc.world or bpy.data.worlds.new("world")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.010, 0.006, 0.005, 1)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
    return {"pieces": pieces, "pipe": pipe, "floor": floor, "rig": rig, "lights": lights, "furnace": fl, "core": core,
            "glows": glows, "bokeh": bokeh, "embers": embers, "sparks": sparks, "glints": glints, "shimmer": shimmer,
            "cam": cam, "aim": aim}


# ------------------------------------------------------------------ animation state
def diameter(t):
    """bubble diameter: S[0] in A, then each breath swells to the next size and lands on the beat."""
    j = TL.landed(t)
    D = S[j]
    if j < 11 and t >= TL.T_GROW[j]:
        p = (t - TL.T_GROW[j]) / TL.G_DUR
        D = lerp(S[j], S[j + 1], back_out(p, 1.6))
    # a soft settle after each landing (the glass relaxes)
    if j >= 1:
        u = (t - TL.T_LAND[j - 1]) / 0.35
        if 0 <= u < 1:
            D *= 1 - 0.015 * math.sin(math.pi * u)
    return D


def heat(t):
    """1 = glowing hot, 0 = cool clear glass. Cools a little with each breath, then fully over C."""
    if t < TL.T_LAND[0]:
        h = 1.0
    elif t < TL.T_C0:
        h = 1.0 - 0.55 * (TL.landed(t) / 11) ** 1.1
        if TL.landed(t) < 11 and t >= TL.T_GROW[TL.landed(t)]:
            h -= 0.55 * ((TL.landed(t) + 1) ** 1.1 - TL.landed(t) ** 1.1) / 11 ** 1.1 * ease((t - TL.T_GROW[TL.landed(t)]) / TL.G_DUR)
    else:
        h = 0.45 * (1 - ease((t - TL.T_C0) / (TL.T_COOL1 - TL.T_C0)))
    flick = 1 + 0.04 * math.sin(2 * math.pi * 3.1 * t) + 0.03 * math.sin(2 * math.pi * 7.3 * t + 1)
    return max(0.0, h * flick)


def swing(t):
    """pipe angle about y: -82 deg = piece points right and a bit down (A, B); 0 = hanging straight down (C)."""
    return math.radians(lerp(-82.0, 0.0, ease((t - TL.T_SW0) / (TL.T_SW1 - TL.T_SW0))))


def spin(t):
    """the pipe keeps turning (integral of a speed that eases to 0 before the crack-off)."""
    w0 = 2 * math.pi / 2.6
    t1, t2 = TL.T_LOW1 - 0.5, TL.T_LOW1          # speed falls to zero over [t1, t2]
    if t < t1:
        return w0 * t
    x = clamp((t - t1) / (t2 - t1))
    return w0 * t1 + w0 * (t2 - t1) * (x - x * x / 2) if x < 1 else w0 * t1 + w0 * (t2 - t1) / 2


def pipe_end(t):
    """world position of the pipe end."""
    z = ZF
    gap = 0.10
    zlow = HV11 + 0.025 * S[11] + gap
    z = lerp(ZF, zlow, ease((t - TL.T_LOW0) / (TL.T_LOW1 - TL.T_LOW0)))
    z += 22.0 * ease((t - TL.T_LIFT0) / (TL.T_LIFT1 - TL.T_LIFT0)) ** 1.6
    x = 0.0
    return Vector((x, 0.0, z))


def piece_state(t):
    """(location, swing, spin, D, morph, attached)."""
    D = diameter(t)
    morph = ease((t - TL.T_MO0) / (TL.T_MO1 - TL.T_MO0))
    if t < TL.T_CRACK:
        return pipe_end(t), swing(t), spin(t), D, morph, 1.0
    # cracked off: the lip rolls, the vase drops the gap onto the table
    a = 1 - ease((t - TL.T_CRACK) / 0.12)
    z_top_att = pipe_end(TL.T_CRACK).z
    z0 = HV11 + 0.025 * S[11]                     # lip height when standing
    p = clamp((t - TL.T_CRACK) / (TL.T_DROP - TL.T_CRACK))
    z = lerp(z_top_att - (0.10 + 0.05 * S[11]) + 0.025 * S[11], z0, p * p)
    u = (t - TL.T_DROP) / 0.25
    sq = 1 - 0.025 * math.sin(math.pi * u) if 0 <= u < 1 else 1.0
    return Vector((0.0, 0.0, z)), 0.0, spin(t), D, morph, a, sq


def piece_center(t):
    st = piece_state(t)
    loc, th, D, morph, a = st[0], st[1], st[3], st[4], st[5]
    z, r = piece_prof(D, morph, a)
    zc = 0.5 * (z.min() + z.max())
    # rotation about y by th maps local (0, 0, zc) to (zc sin th, 0, zc cos th)
    return loc + Vector((zc * math.sin(th), 0.0, zc * math.cos(th))), -z.min(), r.max()


CAM_TAU = 0.45


def d_display(t):
    """diameter the camera frames: follows each growth with a lag, so every breath first looks bigger."""
    h = S[0]
    for j in range(11):
        if t > TL.T_LAND[j]:
            h += (S[j + 1] - S[j]) * (1 - math.exp(-(t - TL.T_LAND[j]) / CAM_TAU))
    return h


def camera_pose(t):
    """(target, distance, azimuth deg, elevation deg, fstop, rig size)."""
    def pose_abc(tt):
        h = d_display(tt)
        c, length, rmax = piece_center(tt)
        if tt < TL.T_A1 + 0.4:
            x = ease(tt / (TL.T_A1 + 0.4))
            f, az, el = lerp(0.26, 0.40, x), lerp(-34, -14, x), lerp(9, 6, x)
            off = lerp(-0.25, -0.08, x)
        elif tt < TL.T_C0:
            x = (tt - TL.T_A1 - 0.4) / (TL.T_C0 - TL.T_A1 - 0.4)
            f, az, el, off = lerp(0.40, 0.46, x), lerp(-14, 6, ease(x)), 6.0, -0.08
        else:
            x = ease((tt - TL.T_C0) / (TL.T_D0 - TL.T_C0))
            hv = lerp(h, 1.45 * h * 1.0, ease((tt - TL.T_SW0) / (TL.T_MO1 - TL.T_SW0)))
            f, az, el, off = lerp(0.46, 0.60, x), lerp(6, 0, x), lerp(6, 8, x), lerp(-0.08, 0, x)
            h = max(h, hv)
        d = h / (f * 2 * TANV)
        tgt = (c.x + off * h, 0.0, c.z + 0.05 * h)
        return tgt, d, az, el, 2.2, d_display(tt)

    if t < TL.T_D0:
        return pose_abc(t)
    (tx0, ty0, tz0), d0, az0, el0, fs0, s0 = pose_abc(TL.T_D0 - 1e-3)
    d1 = WROW * 1.12 / (2 * TANH)
    zt1 = 0.55 * HV11
    x = ease((t - TL.T_D0) / 1.0)
    push = 1 - 0.05 * ease((t - TL.T_D0 - 1.0) / (TL.T_FADE1 - TL.T_D0 - 1.0))
    tgt = (lerp(tx0, XC, x), 0.0, lerp(tz0, zt1, x))
    return tgt, lerp(d0, d1 * push, x), lerp(az0, 0.0, x), lerp(el0, 7.0, x), lerp(fs0, 6.0, x), lerp(s0, 2.8, x)


# ------------------------------------------------------------------ per frame
def set_val(mat, name, v):
    mat.node_tree.nodes[name].outputs[0].default_value = v


def apply(S_, t):
    # the main piece
    st = piece_state(t)
    loc, th, sp, D, morph, a = st[:6]
    sq = st[6] if len(st) > 6 else 1.0
    P = S_["pieces"][11]
    z, r = piece_prof(D, morph, a)
    set_shape(P["o"].data, z * sq, r * (2 - sq) ** 0.5)
    P["sol"].thickness = 0.075 / D ** 0.5 * (1 - 0.3 * morph)
    P["o"].location = loc
    P["o"].rotation_euler = (0.0, th, sp)
    h = heat(t)
    m = P["mat"]
    set_val(m, "heat", 9.0 * h ** 1.6)
    set_val(m, "temp", 950 + 520 * h)
    im = tex(TL.pattern_step(t))
    tn = m.node_tree.nodes["tex"]
    if tn.image != im:
        tn.image = im
    # pipe
    pipe = S_["pipe"]
    pe = pipe_end(t) if t < TL.T_CRACK else pipe_end(t)
    pipe.location = pe
    pipe.rotation_euler = (0.0, swing(t), sp)
    pipe.hide_render = t > TL.T_LIFT1 + 0.05
    set_val(pipe.active_material, "heat", 4.0 * h ** 1.5)
    # core light inside the hot bubble
    c, length, rmax = piece_center(t)
    S_["core"].location = c
    S_["core"].data.energy = 260.0 * h ** 1.8 * D ** 1.2
    S_["core"].hide_render = h < 0.01

    # earlier pieces: appear one per eighth, smallest first
    for i in range(11):
        pc = S_["pieces"][i]
        f = ease((t - TL.T_SHOW[i]) / TL.SHOW_DUR)
        pc["o"].hide_render = f <= 0.0
        set_val(pc["mat"], "fade", f)
        set_val(pc["mat"], "heat", 0.0)
    # glints: on each appearance, on the final landing, and the closing wave small -> big
    for i, g in enumerate(S_["glints"]):
        xs = XS[i] if i < 11 else 0.0
        hv = vase_height(S[i])
        amp = 0.0
        for t0, k in (((TL.T_SHOW[i] if i < 11 else TL.T_DROP), 1.0), (TL.T_GLINT + 0.035 * i, 0.8)):
            u = (t - t0) / 0.45
            if 0 <= u < 1:
                amp = max(amp, k * math.sin(math.pi * min(1, u * 3)) * (1 - u) ** 1.5)
        g.hide_render = amp <= 0.001
        g.location = (xs + 0.30 * S[i], -0.5 * S[i], 0.72 * hv)
        g.scale = (0.12 * S[i],) * 3
        g.color = (1.0, 0.92, 0.75, 14.0 * amp)

    fa = ease((t - TL.T_LOW0) / 0.8)
    S_["floor"].hide_render = fa <= 0
    set_val(S_["floor"].active_material, "fade", fa)

    tgt, dist, az, el, fstop, size = camera_pose(t)
    aa, ee = math.radians(az), math.radians(el)
    cam, aim = S_["cam"], S_["aim"]
    aim.location = tgt
    cam.location = (tgt[0] + dist * math.sin(aa) * math.cos(ee), tgt[1] - dist * math.cos(aa) * math.cos(ee),
                    tgt[2] + dist * math.sin(ee))
    cam.data.dof.focus_distance = max(0.1, dist - 0.35 * size)
    cam.data.dof.aperture_fstop = fstop * size
    rig = S_["rig"]
    rig.location = tgt
    rig.scale = (size,) * 3
    light_in = 0.45 + 0.55 * ease(t / 1.6)
    glow_in = ease((t - 0.1) / 2.0)
    for name, (o, e0) in S_["lights"].items():
        k = 1.0
        if name == "top":
            k = 0.4 + 1.4 * ease((t - TL.T_D0) / 1.0)
        o.data.energy = e0 * size * size * light_in * k
    fk = 1 + 0.06 * math.sin(2 * math.pi * 1.7 * t) + 0.04 * math.sin(2 * math.pi * 4.1 * t + 2)
    S_["furnace"].data.energy = 9000 * fk * light_in
    for o, k in S_["glows"]:
        o.color = (*o.color[:3], k * fk * (0.35 + 0.65 * glow_in))
    for b in S_["bokeh"]:
        x, y, zz = b["p"]
        b["o"].location = (x + 0.15 * math.sin(0.3 * t + b["ph"]), y, zz + 0.12 * math.sin(0.25 * t + 2 * b["ph"]))
        b["o"].scale = (b["r"],) * 3
        tw = 0.75 + 0.25 * math.sin(b["w"] * t * 2.0 + b["ph"])
        b["o"].color = (*b["c"], 0.9 * b["k"] * tw * glow_in)
    # embers rise in the world (fixed, so growth reads against them)
    for e in S_["embers"]:
        x, y, z0 = e["p"]
        L = e["L"]
        zz = ((z0 + e["v"] * t * 3.2 / L ** 0.3) % 3.2) / 3.2           # 0..1 rise phase
        life = math.sin(math.pi * zz)
        base = ZF - 1.2 * L if t < TL.T_LOW0 else lerp(ZF - 1.2 * L, -0.4 * L, ease((t - TL.T_LOW0) / 1.5))
        e["o"].location = (x + 0.10 * L * math.sin(0.9 * t + e["ph"]), y, base + zz * 3.4 * L)
        e["o"].scale = (e["r"],) * 3
        tw = 0.6 + 0.4 * math.sin(5.0 * t + 3 * e["ph"])
        e["o"].color = (*e["c"], 5.0 * life * tw * glow_in)
    # sparks: a small burst off the hot glass on each early breath; glass chips on the crack-off
    bursts = []
    for j, tl in enumerate(TL.T_LAND[:8]):
        bursts.append((tl, S[j + 1], (1.0, 0.55, 0.18), 18.0 * (1 - j / 10)))
    bursts.append((TL.T_CRACK, 0.6, (1.0, 0.92, 0.80), 10.0))
    act = [b for b in bursts if 0 <= t - b[0] < 0.6]
    for k, s_ in enumerate(S_["sparks"]):
        o = s_["o"]
        if not act:
            o.hide_render = True
            continue
        tb, Db, col, strength = act[-1]
        u = (t - tb) / 0.6
        if tb == TL.T_CRACK:
            origin = Vector((0.0, 0.0, piece_state(tb)[0].z))
            R0 = 0.15
        else:
            origin = c
            R0 = 0.5 * Db
        dirv = Vector((math.cos(s_["a"]) * math.cos(s_["e"]), math.sin(s_["a"]) * math.cos(s_["e"]) * 0.6, math.sin(s_["e"])))
        vel = dirv * (1.6 * s_["s"] * Db) + Vector((0, 0, -2.0 * Db * u))
        pos = origin + dirv * R0 + dirv * (1.6 * s_["s"] * Db * u) + Vector((0, 0, -1.0 * Db * u * u))
        o.hide_render = False
        o.location = pos
        o.rotation_quaternion = vel.to_track_quat("Z", "Y")
        rr = s_["r"] * Db * (1 - u) ** 0.6
        o.scale = (rr, rr, rr * 6.0)
        o.color = (*col, strength * (1 - u) ** 1.4)
    # heat shimmer above the hot piece
    sh = S_["shimmer"]
    sh.location = ((c.x - tgt[0]) / size, (c.y - tgt[1] - 0.6 * D) / size, (c.z - tgt[2] + 0.75 * D) / size)
    sh.scale = (0.9 * D / size, 1.0 * D / size, 1)
    sh.color = (1, 1, 1, 0.55 * h)
    sh.hide_render = h < 0.02
    mp = sh.active_material.node_tree.nodes["map"]
    mp.inputs["Location"].default_value = (0.0, -0.9 * t, 0.0)
    sh.active_material.node_tree.nodes["noise"].inputs["W"].default_value = 0.8 * t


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
        cy.samples = 192
    else:
        sc.render.resolution_x, sc.render.resolution_y = 640, 360
        cy.samples = 32
    sc.render.resolution_percentage = 100
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.02
    cy.max_bounces = 12
    cy.diffuse_bounces = 3
    cy.glossy_bounces = 6
    cy.transmission_bounces = 12
    cy.transparent_max_bounces = 24
    cy.caustics_reflective = False
    cy.caustics_refractive = False
    cy.blur_glossy = 0.6
    cy.sample_clamp_indirect = 8.0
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
    Sc = build()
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
        apply(Sc, t)
        sc.render.filepath = path + ".tmp.png"
        bpy.ops.render.render(write_still=True)
        os.replace(path + ".tmp.png", path)
        print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
