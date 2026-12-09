"""Snowglobes teaser: Blender (bpy 4.5) scene + per-frame animation + render. No text on screen.

Run with the bpy venv (see CLAUDE.md):
  LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib /home/bchao/bulk/envs/bpy45/bin/python scene.py \
      --mode preview|final --times 0,6.2,12 | --frames 0:1230 [--stride 2] [--out DIR] [--device CPU|GPU]
Frames go to DIR/f_0000.png (stills: DIR/still_<mode>_<t>.png).

One globe (scale s = n / 64): a walnut base, a bell-jar glass dome, and inside a small "world": a snow mound, a
curved backdrop card with the real picture, a snowman, snow flakes. Built once at unit scale; each frame only moves,
scales and hides objects. Glass is a cheap thin-glass shader (transparent + fresnel gloss, no refraction).
"""
import argparse
import math
import os
import random
import sys

import bpy
import bmesh

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import timeline as TL  # noqa: E402

TEX = os.path.join(HERE, "data", "tex")
S = TL.S
NG = TL.NG
# unit globe (s = 1): total height 1.0
HB = 0.16          # base height
RB = 0.43          # base radius
RD = 0.37          # dome radius
WH = 0.47          # dome wall height above the base
LENS = 70.0
TANV = math.tan(math.atan(18.0 * 9 / 16 / LENS))
TANH = 18.0 / LENS
NFL = 34           # flakes per globe


# ------------------------------------------------------------------ helpers
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def ease_out(x):
    x = clamp(x)
    return 1 - (1 - x) ** 3


def back_out(x, s=1.4):
    x = clamp(x) - 1
    return 1 + (s + 1) * x ** 3 + s * x ** 2


def lerp(a, b, x):
    return a + (b - a) * x


def node(nt, kind, **kw):
    n = nt.nodes.new(kind)
    for k, v in kw.items():
        setattr(n, k, v)
    return n


# ------------------------------------------------------------------ meshes
def revolve(name, prof, nseg=128, mat_of_row=None, smooth=True):
    """surface of revolution of prof = [(r, z), ...]; r = 0 ends become poles. mat_of_row(k) -> material index."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    rings = []
    for r, z in prof:
        if r < 1e-6:
            rings.append([bm.verts.new((0, 0, z))])
        else:
            rings.append([bm.verts.new((r * math.cos(2 * math.pi * s / nseg), r * math.sin(2 * math.pi * s / nseg), z))
                          for s in range(nseg)])
    for k in range(len(rings) - 1):
        a, b = rings[k], rings[k + 1]
        for s in range(nseg):
            s2 = (s + 1) % nseg
            if len(a) == 1:
                f = bm.faces.new((a[0], b[s], b[s2]))
            elif len(b) == 1:
                f = bm.faces.new((a[s], b[0], a[s2]))
            else:
                f = bm.faces.new((a[s], b[s], b[s2], a[s2]))
            if mat_of_row:
                f.material_index = mat_of_row(k)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = smooth
    return me


def sphere_mesh(name, seg=32, ring=16):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=ring, radius=1.0)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return me


def cone_mesh(name, seg=24):
    """unit cone: base radius 1 at z = 0, tip at z = 1."""
    return revolve(name, [(0, 0), (1, 0), (0, 1)], seg)


def cyl_mesh(name, seg=16):
    return revolve(name, [(0, 0), (1, 0), (1, 1), (0, 1)], seg)


def torus_mesh(name, R=1.0, r=0.25, nu=48, nv=16):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    vs = [[bm.verts.new(((R + r * math.cos(2 * math.pi * j / nv)) * math.cos(2 * math.pi * i / nu),
                         (R + r * math.cos(2 * math.pi * j / nv)) * math.sin(2 * math.pi * i / nu),
                         r * math.sin(2 * math.pi * j / nv))) for j in range(nv)] for i in range(nu)]
    for i in range(nu):
        for j in range(nv):
            bm.faces.new((vs[i][j], vs[(i + 1) % nu][j], vs[(i + 1) % nu][(j + 1) % nv], vs[i][(j + 1) % nv]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return me


def arc_mesh(name, radius, ang, z0, z1, nu=64, nv=8):
    """cylinder section facing -y (the camera), centred on +y; UV 0..1 left to right, bottom to top."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    vs = []
    for i in range(nu + 1):
        a = -ang / 2 + ang * i / nu
        vs.append([bm.verts.new((radius * math.sin(a), radius * math.cos(a), z0 + (z1 - z0) * j / nv)) for j in range(nv + 1)])
    for i in range(nu):
        for j in range(nv):
            f = bm.faces.new((vs[i][j], vs[i + 1][j], vs[i + 1][j + 1], vs[i][j + 1]))
            for lp, (uu, vv) in zip(f.loops, ((i / nu, j / nv), ((i + 1) / nu, j / nv), ((i + 1) / nu, (j + 1) / nv),
                                               (i / nu, (j + 1) / nv))):
                lp[uv].uv = (uu, vv)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return me


# ------------------------------------------------------------------ materials
def mat_plain(name, rgb, rough, coat=0.0, emit=0.0, sheen=0.0, metal=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*rgb, 1)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    p.inputs["Coat Weight"].default_value = coat
    p.inputs["Coat Roughness"].default_value = 0.06
    p.inputs["Sheen Weight"].default_value = sheen
    if emit:
        p.inputs["Emission Color"].default_value = (*rgb, 1)
        p.inputs["Emission Strength"].default_value = emit
    return m


def mat_wood(name, c0, c1, scale, rough=0.35, coat=0.7, obj_coords=True, bands=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    tc = node(nt, "ShaderNodeTexCoord")
    mp = node(nt, "ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.0, 7.0, 1.0)          # long grain along x
    nt.links.new(tc.outputs["Object" if obj_coords else "Generated"], mp.inputs["Vector"])
    w = node(nt, "ShaderNodeTexWave")
    w.wave_type = "BANDS" if bands else "RINGS"
    if bands:
        w.bands_direction = "Y"
    w.inputs["Scale"].default_value = scale
    w.inputs["Distortion"].default_value = 14.0 if bands else 6.0
    w.inputs["Detail"].default_value = 3.0
    w.inputs["Detail Scale"].default_value = 1.5
    nt.links.new(mp.outputs[0], w.inputs["Vector"])
    ramp = node(nt, "ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*c0, 1)
    ramp.color_ramp.elements[1].color = (*c1, 1)
    nt.links.new(w.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = rough
    p.inputs["Coat Weight"].default_value = coat
    p.inputs["Coat Roughness"].default_value = 0.08
    return m


def mat_glass(name):
    """thin glass: transparent + fresnel gloss, no refraction, no shadow; fade via object alpha."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    out = nt.nodes["Material Output"]
    tr = node(nt, "ShaderNodeBsdfTransparent")
    tr.inputs["Color"].default_value = (0.97, 0.985, 1.0, 1)
    gl = node(nt, "ShaderNodeBsdfGlossy")
    gl.inputs["Roughness"].default_value = 0.025
    gl.inputs["Color"].default_value = (1, 1, 1, 1)
    lw = node(nt, "ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.22
    pw = node(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")    # 0.04 + 0.7 * fresnel
    pw.inputs[1].default_value = 0.7
    pw.inputs[2].default_value = 0.04
    nt.links.new(lw.outputs["Fresnel"], pw.inputs[0])
    mix = node(nt, "ShaderNodeMixShader")
    nt.links.new(pw.outputs[0], mix.inputs["Fac"])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(gl.outputs[0], mix.inputs[2])
    lp = node(nt, "ShaderNodeLightPath")
    oi = node(nt, "ShaderNodeObjectInfo")
    inv = node(nt, "ShaderNodeMath", operation="SUBTRACT")        # alpha * (1 - shadow ray)
    inv.inputs[0].default_value = 1.0
    nt.links.new(lp.outputs["Is Shadow Ray"], inv.inputs[1])
    mul = node(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(inv.outputs[0], mul.inputs[0])
    nt.links.new(oi.outputs["Alpha"], mul.inputs[1])
    tr2 = node(nt, "ShaderNodeBsdfTransparent")
    mix2 = node(nt, "ShaderNodeMixShader")
    nt.links.new(mul.outputs[0], mix2.inputs["Fac"])
    nt.links.new(tr2.outputs[0], mix2.inputs[1])
    nt.links.new(mix.outputs[0], mix2.inputs[2])
    nt.links.new(mix2.outputs[0], out.inputs["Surface"])
    return m


def mat_card(name, img):
    """backdrop card: picture as soft emission + a little diffuse, alpha from the texture."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    out = nt.nodes["Material Output"]
    t = node(nt, "ShaderNodeTexImage")
    t.image = img
    t.interpolation = "Cubic"
    t.extension = "CLIP"
    em = node(nt, "ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.15
    nt.links.new(t.outputs["Color"], em.inputs["Color"])
    df = node(nt, "ShaderNodeBsdfDiffuse")
    nt.links.new(t.outputs["Color"], df.inputs["Color"])
    add = node(nt, "ShaderNodeAddShader")
    nt.links.new(em.outputs[0], add.inputs[0])
    nt.links.new(df.outputs[0], add.inputs[1])
    tr = node(nt, "ShaderNodeBsdfTransparent")
    mix = node(nt, "ShaderNodeMixShader")
    nt.links.new(t.outputs["Alpha"], mix.inputs["Fac"])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(add.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return m


def mat_emit_objcolor(name, strength):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    out = nt.nodes["Material Output"]
    oi = node(nt, "ShaderNodeObjectInfo")
    em = node(nt, "ShaderNodeEmission")
    mul = node(nt, "ShaderNodeMath", operation="MULTIPLY")
    mul.inputs[1].default_value = strength
    nt.links.new(oi.outputs["Color"], em.inputs["Color"])
    nt.links.new(oi.outputs["Alpha"], mul.inputs[0])
    nt.links.new(mul.outputs[0], em.inputs["Strength"])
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


def mat_window(name, img):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    out = nt.nodes["Material Output"]
    t = node(nt, "ShaderNodeTexImage")
    t.image = img
    em = node(nt, "ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.0
    em.name = "em"
    nt.links.new(t.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    return m


# ------------------------------------------------------------------ scene
IMG = {}


def tex(name):
    if name not in IMG:
        IMG[name] = bpy.data.images.load(os.path.join(TEX, name), check_existing=True)
    return IMG[name]


def pic_name(k, step):
    return f"pic_k{k:02d}_s{step:02d}.png"


def link(o, parent=None):
    bpy.context.scene.collection.objects.link(o)
    if parent is not None:
        o.parent = parent
    return o


def obj(name, me, mat=None, parent=None, loc=(0, 0, 0), scale=(1, 1, 1), rot=(0, 0, 0)):
    o = bpy.data.objects.new(name, me)
    link(o, parent)
    if mat is not None:
        if len(o.data.materials) == 0:
            o.data.materials.append(mat)
        o.material_slots[0].link = "OBJECT"
        o.material_slots[0].material = mat
    o.location, o.scale, o.rotation_euler = loc, scale, rot
    return o


def build_world(k, parent, M, me):
    """contents of globe k at unit scale: snow mound, backdrop card, snowman (more detail for larger k), flakes."""
    w = bpy.data.objects.new(f"world{k}", None)
    link(w, parent)
    obj(f"mound{k}", me["sph"], M["snow"], w, (0, 0, HB), (0.35, 0.35, 0.042))
    first = pic_name(0, 0) if k == 0 else pic_name(k, TL.BORN[k])
    card_m = mat_card(f"card{k}", tex(first))
    obj(f"card{k}", me["card"], card_m, w)
    # snowman, facing -y, turned a bit toward the centre
    sm = bpy.data.objects.new(f"snowman{k}", None)
    link(sm, w)
    sm.location = (0.105, -0.12, HB + 0.02)
    sm.rotation_euler = (0, 0, math.radians(14))
    obj(f"body{k}", me["sph"], M["snow"], sm, (0, 0, 0.065), (0.088, 0.088, 0.082))
    head = bpy.data.objects.new(f"head{k}", None)
    link(head, sm)
    head.location = (0, 0, 0.19)
    obj(f"headb{k}", me["sph"], M["snow"], head, (0, 0, 0), (0.060, 0.060, 0.058))
    eyes = []
    for sx in (-1, 1):
        a, e = math.radians(27) * sx, math.radians(14)
        p = (0.058 * math.sin(a) * math.cos(e), -0.058 * math.cos(a) * math.cos(e), 0.058 * math.sin(e))
        eyes.append(obj(f"eye{k}{sx}", me["sph"], M["coal"], head, p, (0.0085, 0.006, 0.0095), (0, 0, a)))
        a2, e2 = math.radians(50) * sx, math.radians(-10)
        p2 = (0.056 * math.sin(a2) * math.cos(e2), -0.056 * math.cos(a2) * math.cos(e2), 0.056 * math.sin(e2))
        obj(f"blush{k}{sx}", me["sph"], M["blush"], head, p2, (0.012, 0.005, 0.008),
            (0, 0, a2))
    for i in range(5):                                       # smile
        a, e = math.radians(-22 + 11 * i), math.radians(-26 - 6 * math.cos(math.radians(-22 + 11 * i) * 3.2))
        p = (0.058 * math.sin(a) * math.cos(e), -0.058 * math.cos(a) * math.cos(e), 0.058 * math.sin(e))
        obj(f"smile{k}{i}", me["sph"], M["coal"], head, p, (0.0042,) * 3)
    obj(f"nose{k}", me["cone"], M["carrot"], head, (0, -0.052, -0.004), (0.010, 0.010, 0.050),
        (math.radians(96), 0, 0))
    parts = {"world": w, "snowman": sm, "head": head, "eyes": eyes, "card_m": card_m, "arm_r": None, "flakes": []}
    if k >= 2:                                               # twig arms
        for sx in (-1, 1):
            arm = bpy.data.objects.new(f"arm{k}{sx}", None)
            link(arm, sm)
            arm.location = (0.075 * sx, 0, 0.10)
            arm.rotation_euler = (0, math.radians(62 * sx), 0)
            obj(f"armc{k}{sx}", me["cyl"], M["twig"], arm, (0, 0, 0), (0.0042, 0.0042, 0.095))
            obj(f"twig{k}{sx}", me["cyl"], M["twig"], arm, (0, 0, 0.07), (0.003, 0.003, 0.03), (0, math.radians(40 * sx), 0))
            if sx == 1:
                parts["arm_r"] = arm
    if k >= 4:                                               # scarf
        obj(f"scarf{k}", me["torus"], M["scarf"], sm, (0, 0, 0.142), (0.046, 0.046, 0.05))
        obj(f"tail{k}", me["sph"], M["scarf"], sm, (-0.03, -0.05, 0.11), (0.013, 0.007, 0.034), (0.25, 0.3, 0))
    if k >= 7:                                               # buttons
        for i, (z, e) in enumerate(((0.10, 22), (0.068, 2), (0.036, -18))):
            ee = math.radians(e)
            obj(f"btn{k}{i}", me["sph"], M["coal"], sm, (0, -0.088 * math.cos(ee) * 0.98, 0.065 + 0.082 * math.sin(ee)),
                (0.0068,) * 3)
    if k >= 10:                                              # knit beanie with a pom-pom
        hat = bpy.data.objects.new(f"hat{k}", None)
        link(hat, head)
        hat.location = (0, 0.004, 0.020)
        hat.rotation_euler = (math.radians(-8), math.radians(-10), 0)
        obj(f"beanie{k}", me["dome"], M["hat"], hat, (0, 0, 0), (0.064, 0.064, 0.062))
        obj(f"brim{k}", me["torus"], M["hatb"], hat, (0, 0, 0.004), (0.062, 0.062, 0.05))
        obj(f"pom{k}", me["sph"], M["pom"], hat, (0, 0, 0.066), (0.019,) * 3)
    trees = []
    if k >= 12:
        trees.append((-0.255, -0.05, 0.17))
    if k >= 13:
        trees.append((0.262, 0.03, 0.13))
    for i, (x, y, h) in enumerate(trees):
        for j, (z0, r, hh) in enumerate(((0.0, 0.36, 0.55), (0.30, 0.28, 0.45), (0.55, 0.19, 0.42))):
            obj(f"tree{k}{i}{j}", me["cone"], M["pine"], w, (x, y, HB + 0.02 + z0 * h), (r * h, r * h, hh * h))
            obj(f"treesn{k}{i}{j}", me["cone"], M["snow"], w, (x, y, HB + 0.02 + (z0 + 0.62 * hh) * h),
                (0.4 * r * h, 0.4 * r * h, 0.4 * hh * h))
    rnd = random.Random(100 + k)
    for i in range(NFL):
        o = obj(f"flake{k}_{i}", me["sph"], M["flake"], w)
        o.visible_shadow = False
        parts["flakes"].append({"o": o, "r": 0.29 * math.sqrt(rnd.random()), "a": rnd.uniform(0, 6.28),
                                "h": rnd.uniform(0.25, 1.0), "v": rnd.uniform(0.12, 0.24),
                                "sz": rnd.uniform(0.0035, 0.0065), "sp": rnd.uniform(0.6, 1.4) * rnd.choice((-1, 1)),
                                "ph": rnd.uniform(0, 6.28)})
    return parts


def build():
    sc = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    M = {
        "snow": mat_plain("snow", (0.86, 0.89, 0.95), 0.55, sheen=0.4, emit=0.025),
        "coal": mat_plain("coal", (0.015, 0.014, 0.016), 0.22, coat=0.6),
        "carrot": mat_plain("carrot", (0.95, 0.36, 0.05), 0.45, coat=0.3),
        "blush": mat_plain("blush", (0.96, 0.42, 0.48), 0.6),
        "twig": mat_plain("twig", (0.22, 0.11, 0.05), 0.7),
        "scarf": mat_plain("scarf", (0.72, 0.05, 0.07), 0.8, sheen=0.8),
        "hat": mat_plain("hat", (0.05, 0.34, 0.40), 0.85, sheen=0.8),
        "hatb": mat_plain("hatb", (0.92, 0.88, 0.80), 0.9, sheen=0.8),
        "pom": mat_plain("pom", (0.95, 0.92, 0.86), 0.95, sheen=1.0),
        "pine": mat_plain("pine", (0.03, 0.15, 0.08), 0.7),
        "flake": mat_plain("flake", (0.95, 0.97, 1.0), 0.5, emit=0.6),
        "gold": mat_plain("gold", (0.95, 0.70, 0.32), 0.22, metal=1.0),
        "walnut": mat_wood("walnut", (0.10, 0.045, 0.022), (0.24, 0.12, 0.055), 3.0, rough=0.3, coat=0.9),
        "glass": mat_glass("glass"),
    }
    me = {
        "sph": sphere_mesh("sph"), "cone": cone_mesh("cone"), "cyl": cyl_mesh("cyl"),
        "torus": torus_mesh("torus", 1.0, 0.22),
        "dome": revolve("hemi", [(math.cos(math.radians(a)), math.sin(math.radians(a))) for a in range(0, 91, 6)]
                        [:-1] + [(0, 1)], 32),
        "card": arc_mesh("card", 0.268, 1.86, HB + 0.015, HB + 0.515),
    }
    # base: walnut with a gold band; dome: bell jar
    bp = [(0, 0), (RB - 0.01, 0), (RB, 0.01), (RB, 0.028), (RB - 0.018, 0.05), (RB - 0.024, 0.10), (RB - 0.016, 0.112),
          (RB - 0.012, 0.118), (RB - 0.012, 0.13), (RB - 0.02, 0.142), (RB - 0.032, HB - 0.004), (RB - 0.05, HB),
          (0, HB)]
    me["base"] = revolve("base", bp, 128, mat_of_row=lambda k: 1 if k in (6, 7) else 0)
    dp = [(RD, HB - 0.01), (RD, HB + WH)] + [(RD * math.cos(math.radians(a)), HB + WH + RD * math.sin(math.radians(a)))
                                             for a in range(6, 90, 6)] + [(0, HB + WH + RD)]
    me["glass"] = revolve("glass", dp, 128)
    me["rim"] = torus_mesh("rim", 1.0, 0.03)
    me["base"].materials.append(M["walnut"])
    me["base"].materials.append(M["gold"])
    globes = []
    for k in range(NG):
        g = bpy.data.objects.new(f"g{k}", None)
        link(g)
        base = bpy.data.objects.new(f"base{k}", me["base"])
        link(base, g)
        dome = bpy.data.objects.new(f"dome{k}", None)
        link(dome, g)
        gl = obj(f"glass{k}", me["glass"], M["glass"], dome)
        rim = obj(f"rim{k}", me["rim"], M["gold"], dome, (0, 0, HB + 0.004), (RD + 0.008, RD + 0.008, RD + 0.008))
        W = build_world(k, g, M, me)
        W.update({"g": g, "base": base, "dome": dome, "glass": gl, "rim": rim})
        globes.append(W)

    # windowsill: honey wood, world-fixed grain (the growth reads against it), fades into the window with depth
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 0, 0))
    sill = bpy.context.object
    sill.scale = (400, 400, 1)
    sm = mat_wood("sill", (0.36, 0.19, 0.085), (0.52, 0.31, 0.15), 1.6, rough=0.32, coat=0.55, bands=True)
    nt = sm.node_tree
    tc = [n for n in nt.nodes if n.type == "TEX_COORD"][0]
    sep = node(nt, "ShaderNodeSeparateXYZ")
    gtc = node(nt, "ShaderNodeTexCoord")
    nt.links.new(gtc.outputs["Object"], sep.inputs[0])
    # object coords of a 400 x scaled plane are in -0.5..0.5: convert y to world units
    yw = node(nt, "ShaderNodeMath", operation="MULTIPLY")
    yw.inputs[1].default_value = 400.0
    nt.links.new(sep.outputs["Y"], yw.inputs[0])
    mr = node(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    mr.name = "depthfade"
    mr.inputs["From Min"].default_value = 2.0
    mr.inputs["From Max"].default_value = 6.0
    mr.inputs["To Min"].default_value = 1.0
    mr.inputs["To Max"].default_value = 0.0
    nt.links.new(yw.outputs[0], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], nt.nodes["Principled BSDF"].inputs["Alpha"])
    # grain coordinates in world units (object coords * 400)
    mp = [n for n in nt.nodes if n.type == "MAPPING"][0]
    mp.inputs["Scale"].default_value = (400.0 * 0.12, 400.0, 400.0)
    sill.data.materials.append(sm)

    rig = bpy.data.objects.new("rig", None)
    link(rig)

    def area(name, loc, rot, size, color, energy, shape="DISK", size_y=None):
        ld = bpy.data.lights.new(name, "AREA")
        ld.size = size
        if size_y:
            ld.size_y = size_y
        ld.color = color
        ld.energy = energy
        ld.shape = shape
        o = bpy.data.objects.new(name, ld)
        link(o, rig)
        o.location = loc
        o.rotation_euler = rot
        return o
    lights = {
        "key": (area("key", (-3.1, -1.5, 2.4), (math.radians(55), 0, math.radians(-64)), 1.8, (1.0, 0.70, 0.42), 240,
                     "RECTANGLE", 0.7), 240),
        "win": (area("win", (0.6, 2.6, 1.5), (math.radians(-65), 0, math.radians(-170)), 2.2, (0.50, 0.66, 1.0), 260), 260),
        "win2": (area("win2", (-1.6, 2.2, 0.9), (math.radians(-70), 0, math.radians(150)), 1.4, (0.55, 0.70, 1.0), 120), 120),
        "fill": (area("fill", (2.4, -2.2, 0.3), (math.radians(88), 0, math.radians(48)), 2.6, (0.70, 0.55, 0.62), 30), 30),
    }
    # a broad warm "room" panel behind the camera, seen only in glossy reflections (glass, lacquer)
    bpy.ops.mesh.primitive_plane_add(size=2)
    refl = bpy.context.object
    refl.parent = rig
    refl.location = (-1.0, -4.5, 1.2)
    refl.rotation_euler = (math.radians(90), 0, math.radians(-12))
    refl.scale = (2.2, 1.0, 1)
    refl.data.materials.append(mat_plain("roomglow", (1.0, 0.72, 0.45), 1.0, emit=1.6))
    refl.visible_camera = False
    refl.visible_diffuse = False
    refl.visible_shadow = False
    refl.visible_transmission = False

    # window behind (painted, pre-blurred), glows, bokeh
    bpy.ops.mesh.primitive_plane_add(size=2)
    win = bpy.context.object
    win.parent = rig
    win.location = (0.0, 9.0, 0.6)
    win.rotation_euler = (math.radians(90), 0, 0)
    win.scale = (5.2, 2.925, 1)
    win.data.materials.append(mat_window("window", tex("window.png")))
    win.visible_diffuse = False
    win.visible_shadow = False
    win.visible_glossy = True

    bpy.ops.mesh.primitive_plane_add(size=2)
    disc = bpy.context.object.data
    bpy.data.objects.remove(bpy.context.object, do_unlink=True)
    disc_b = disc.copy()
    disc_b.materials.append(mat_glow("bokeh", 0.70, 1.0))
    disc_h = disc.copy()
    disc_h.materials.append(mat_glow("halo", 0.0, 1.0, gauss=True))
    disc_d = disc.copy()
    disc_d.materials.append(mat_glow("dust", 0.0, 1.0, gauss=True))

    def orb(name, me_, parent=rig):
        o = bpy.data.objects.new(name, me_)
        link(o, parent)
        o.visible_shadow = False
        o.visible_diffuse = False
        o.visible_glossy = False
        return o
    halos = []
    for nm, loc, scl, col in (("h_win", (0.3, 7.5, 0.7), (6.0, 3.6, 1), (0.16, 0.26, 0.55, 0.55)),
                              ("h_lamp", (-3.6, 6.5, 0.7), (3.0, 2.6, 1), (0.95, 0.50, 0.20, 0.75)),
                              ("h_warm", (3.6, 6.8, 1.9), (2.2, 1.8, 1), (0.85, 0.45, 0.25, 0.18))):
        o = orb(nm, disc_h)
        o.location, o.scale = loc, scl
        o.rotation_euler = (math.radians(90), 0, 0)
        o.color = col
        halos.append((o, col[3]))
    rnd = random.Random(7)
    bokeh = []
    for k in range(16):                                      # fairy lights strung along the top of the window
        x = -4.6 + 9.2 * (k + 0.5) / 16
        z = 1.00 - 0.26 * (1 - (x / 4.6) ** 2) + rnd.uniform(-0.03, 0.03)
        bokeh.append({"o": orb(f"fairy{k}", disc_b), "p": (x, rnd.uniform(6.6, 7.4), z), "r": rnd.uniform(0.15, 0.22),
                      "ph": rnd.uniform(0, 6.28), "w": rnd.uniform(0.4, 1.0), "fall": 0.0,
                      "c": rnd.choice([(1.0, 0.58, 0.22), (1.0, 0.66, 0.30), (1.0, 0.50, 0.18)]), "k": rnd.uniform(0.7, 1.1)})
    for k in range(7):                                       # far warm windows
        bokeh.append({"o": orb(f"far{k}", disc_b), "p": (rnd.uniform(-7, 7), rnd.uniform(8.0, 8.6), rnd.uniform(-1.4, -0.3)),
                      "r": rnd.uniform(0.16, 0.28), "ph": rnd.uniform(0, 6.28), "w": 0.2, "fall": 0.0,
                      "c": (1.0, 0.58, 0.26), "k": rnd.uniform(0.25, 0.45)})
    for k in range(46):                                      # snow falling outside
        bokeh.append({"o": orb(f"snowb{k}", disc_b), "p": (rnd.uniform(-8, 8), rnd.uniform(6.0, 8.5), rnd.uniform(-2.6, 3.8)),
                      "r": rnd.uniform(0.07, 0.20), "ph": rnd.uniform(0, 6.28), "w": rnd.uniform(0.5, 1.0),
                      "fall": rnd.uniform(0.22, 0.45),
                      "c": rnd.choice([(0.75, 0.85, 1.0), (0.85, 0.92, 1.0), (0.95, 0.97, 1.0)]), "k": rnd.uniform(0.25, 0.55)})
    dust = []
    for k in range(150):                                     # warm room dust, fixed in the world
        L = (1.0, 2.2, 4.6)[k % 3]
        o = orb(f"dust{k}", disc_d, None)
        dust.append({"o": o, "L": L, "p": (rnd.uniform(-2.8, 2.8) * L + (0.55 * XC if L > 4 else 0.0), rnd.uniform(-1.6, 1.8) * L, rnd.uniform(0.0, 2.6) * L),
                     "r": rnd.uniform(0.006, 0.013) * L ** 0.8, "ph": rnd.uniform(0, 6.28), "v": rnd.uniform(0.03, 0.08)})
    emis = mat_emit_objcolor("emit", 1.0)
    sph2 = sphere_mesh("sph_s", 12, 6)
    sph2.materials.append(emis)
    spark = []
    for k in range(48):
        o = bpy.data.objects.new(f"spark{k}", sph2)
        link(o)
        o.visible_shadow = False
        spark.append({"o": o, "a": rnd.uniform(0, 6.28), "s": rnd.uniform(0.7, 1.35), "z": rnd.uniform(-0.05, 0.05),
                      "r": rnd.uniform(0.010, 0.02)})

    cd = bpy.data.cameras.new("cam")
    cd.lens = LENS
    cd.sensor_width = 36
    cd.sensor_fit = "HORIZONTAL"
    cd.dof.use_dof = True
    cd.dof.aperture_blades = 0
    cam = bpy.data.objects.new("cam", cd)
    link(cam)
    sc.camera = cam
    aim = bpy.data.objects.new("aim", None)
    link(aim)
    c = cam.constraints.new("TRACK_TO")
    c.target = aim
    c.track_axis = "TRACK_NEGATIVE_Z"
    c.up_axis = "UP_Y"
    for b in bokeh + dust:
        cr = b["o"].constraints.new("COPY_ROTATION")
        cr.target = cam
    w = sc.world or bpy.data.worlds.new("world")
    sc.world = w
    w.use_nodes = True
    wt = w.node_tree
    bg = wt.nodes["Background"]
    bg.inputs["Color"].default_value = (0.006, 0.008, 0.016, 1)
    bg2 = node(wt, "ShaderNodeBackground")
    bg2.inputs["Color"].default_value = (0.10, 0.085, 0.085, 1)
    lpw = node(wt, "ShaderNodeLightPath")
    mxw = node(wt, "ShaderNodeMixShader")
    wt.links.new(lpw.outputs["Is Glossy Ray"], mxw.inputs["Fac"])
    wt.links.new(bg.outputs[0], mxw.inputs[1])
    wt.links.new(bg2.outputs[0], mxw.inputs[2])
    wt.links.new(mxw.outputs[0], wt.nodes["World Output"].inputs["Surface"])
    return {"globes": globes, "sill": sill, "rig": rig, "lights": lights, "halos": halos, "bokeh": bokeh,
            "dust": dust, "spark": spark, "cam": cam, "aim": aim, "win": win}


# ------------------------------------------------------------------ layout of the ladder
def slots():
    w = [2 * RB * s for s in S]
    X = [0.0] * NG
    for i in range(NG - 2, -1, -1):
        X[i] = X[i + 1] - (w[i + 1] / 2 + 0.05 + 0.025 * S[i] + w[i] / 2)
    left, right = X[0] - w[0] / 2, X[-1] + w[-1] / 2
    return X, 0.5 * (left + right), right - left


XS, XC, WROW = slots()


# ------------------------------------------------------------------ animation state
def flake_events(t):
    """per globe: list of (time, strength) snow agitations."""
    ev = [[] for _ in range(NG)]
    ev[0].append((-1.3, 1.0))                               # the intro: the snow inside is still falling
    for j, tl in enumerate(TL.T_LAND):
        ev[j + 1].append((tl - 0.05, 0.55))
    for tt in (TL.T_SHAKE0, TL.T_SHAKE0 + 0.25, TL.T_SHAKE0 + 0.5):
        ev[NG - 1].append((tt, 1.0))
    for k, t0 in enumerate(TL.T_HOP):                        # each globe that lands in the row puffs
        ev[13 - k].append((t0 + TL.HOP_DUR, 0.45))
    for i in range(NG):
        ev[i].append((TL.T_STRUM + 0.02 * i, 0.95))
    return ev


EVENTS = flake_events(0)


def globe_states(t):
    """per globe: None (hidden) or dict(x, z, roty, sq, base (abs scale or None), dome_dz, dome_a (None = hidden),
    world (abs scale or None))."""
    st = [None] * NG
    if t < TL.T_HOP[0]:
        n = TL.landed(t)
        fly = None
        for j in range(NG - 1):
            if TL.T_GROW[j] <= t < TL.T_LAND[j]:
                fly = j + 1
        roty = 0.0
        if TL.T_SHAKE0 <= t < TL.T_SHAKE1 + 0.25:
            u = (t - TL.T_SHAKE0) / (TL.T_SHAKE1 + 0.25 - TL.T_SHAKE0)
            roty = math.radians(5.0) * math.sin(2 * math.pi * 4 * (t - TL.T_SHAKE0)) * math.sin(math.pi * u) ** 0.7
        sq = 1.0
        if n >= 1:
            u = (t - TL.T_LAND[n - 1]) / 0.30
            if 0 <= u < 1:
                sq = 1 - 0.045 * math.sin(math.pi * u) * (1 - u)
        # base: the outer base grows to the incoming size just before the dome lands
        bs = S[n]
        if fly is not None:
            bs = lerp(S[n], S[fly], ease((t - (TL.T_LAND[fly - 1] - 0.20)) / 0.20))
        ws = S[n] if n == 0 else lerp(S[n - 1], S[n], back_out((t - TL.T_LAND[n - 1]) / 0.32, 1.2))
        lift = abs(math.sin(roty)) * RB * S[n]
        for i in range(NG):
            d = {"x": 0.0, "z": lift, "roty": roty, "sq": sq, "base": None, "dome_dz": 0.0, "dome_a": None, "world": None,
                 "ground": bs}
            if i == (fly if fly is not None else n):
                d["base"] = bs
            if i == n:
                d["dome_a"] = 1.0
                d["world"] = ws
            elif i == n - 1:
                a = 1.0
                if fly is not None:
                    a = 1 - ease((t - TL.T_GROW[fly - 1]) / 0.16)
                d["dome_a"] = a if a > 0.01 else None
            elif fly is not None and i == fly:
                p = (t - TL.T_GROW[i - 1]) / TL.G_DUR
                d["dome_dz"] = (1 - back_out(p, 1.05)) * 1.15 * S[i]
                d["dome_a"] = ease(p / 0.45)
                d["sq"] = 1.0
            if d["base"] is None and d["dome_a"] is None and d["world"] is None:
                continue
            st[i] = d
        return st
    # D: the ladder. Stack 0..13-k hops from X[14-k] to X[13-k] during hop k.
    kc = int((t - TL.T_HOP[0]) // TL.HOP_DUR)
    for i in range(NG):
        full = {"x": XS[i], "z": 0.0, "roty": 0.0, "sq": 1.0, "base": S[i], "dome_dz": 0.0, "dome_a": 1.0, "world": S[i],
                "ground": S[i]}
        if i == NG - 1:
            st[i] = full
        else:
            k_last = 13 - i                                    # the hop that brings globe i to its slot
            if kc > k_last:
                st[i] = full
            elif kc >= 0 and i == 13 - kc:                     # outer globe of the moving stack
                p = (t - TL.T_HOP[kc]) / TL.HOP_DUR
                d = dict(full)
                d["x"] = lerp(XS[i + 1], XS[i], ease(p))
                d["z"] = (0.32 * S[i] + 0.10 * S[i + 1]) * math.sin(math.pi * clamp(p)) ** 0.9
                st[i] = d
        if st[i] is not None and i <= 13:                      # landing squash in its slot
            u = (t - TL.T_HOP[13 - i] - TL.HOP_DUR) / 0.25
            if 0 <= u < 1:
                st[i]["sq"] = 1 - 0.06 * math.sin(math.pi * u) * (1 - u)
        if st[i] is not None:                                  # the final hop wave, small to big, on the strum
            u = (t - TL.T_STRUM - 0.03 * i) / 0.36
            if 0 <= u < 1:
                st[i]["z"] += 0.16 * S[i] * math.sin(math.pi * u)
    return st


def h_display(t):
    """globe height the camera frames in A..C: follows each growth with a lag (0.45 s)."""
    h = S[0]
    for j in range(NG - 1):
        if t > TL.T_LAND[j]:
            h += (S[j + 1] - S[j]) * (1 - math.exp(-(t - TL.T_LAND[j]) / 0.45))
    return h


def camera_pose(t):
    """(target, distance, azimuth deg, elevation deg, fstop, rig size)."""
    def pose_abc(tt):
        h = h_display(tt)
        if tt < TL.T_A1 + 0.4:
            x = ease(tt / (TL.T_A1 + 0.4))
            f, az = lerp(0.50, 0.56, x), lerp(-18, -8, x)
        elif tt < TL.T_C0:
            x = (tt - TL.T_A1 - 0.4) / (TL.T_C0 - TL.T_A1 - 0.4)
            f, az = lerp(0.56, 0.58, x), lerp(-8, 6, ease(x))
        else:
            x = (tt - TL.T_C0) / (TL.T_HOP[0] - TL.T_C0)
            f, az = lerp(0.58, 0.64, ease(x)), lerp(6, 3, ease(x))
        d = h / (f * 2 * TANV)
        return (0.0, 0.0, 0.50 * h), d, az, 7.0, 1.8
    if t < TL.T_HOP[0] - 0.25:
        return pose_abc(t)
    t0 = TL.T_HOP[0] - 0.25
    (tx0, ty0, tz0), d0, az0, el0, fs0 = pose_abc(t0)
    # D: frame from just ahead of the hopping stack to the big globe, so the row is revealed as it is laid down
    acc = [0.0, 0.0, 0.0, 0.0]
    nsm = 8
    for j in range(nsm):                                       # a short time average: smooth, a little lag
        tt = max(t0, t - 0.35 * j / (nsm - 1))
        x_l, s_l = stack_left(tt)
        acc[0] += x_l / nsm
        acc[1] += s_l / nsm
    az1 = float(os.environ.get("LAZ", 12.0))
    el1 = float(os.environ.get("LEL", 6.0))
    x = ease((t - t0) / 0.9)
    az, el = lerp(az0, az1, x), lerp(el0, el1, x)
    (tx1, _, tz1), d1 = fit_view(acc[0], acc[1], XS[-1], S[-1], az, el)
    push = 1 - 0.035 * ease((t - TL.T_HOP[-1] - HOP_END) / (TL.T_FADE1 - TL.T_HOP[-1] - HOP_END))
    tgt = (lerp(tx0, tx1, x), 0.0, lerp(tz0, tz1, x))
    return tgt, lerp(d0, d1 * push, x), az, el, lerp(fs0, 2.4, x)


HOP_END = 0.25


def stack_left(t):
    """left edge to frame in D: just ahead of the moving stack (its next slot), with the stack size."""
    kc = int((t - TL.T_HOP[0]) // TL.HOP_DUR)
    if t < TL.T_HOP[0]:
        return XS[-1] - 0.6 * S[-1], S[-1]
    if kc >= NG - 1:
        return XS[0], S[0]
    i = 13 - kc                                                # outer globe of the moving stack
    p = ease((t - TL.T_HOP[kc]) / TL.HOP_DUR)
    xi = lerp(XS[i + 1], XS[i], p)
    lead = lerp(XS[i], XS[max(0, i - 1)], p) - xi             # look one slot ahead
    return min(XS[-1], xi + 1.2 * lead), lerp(S[i + 1], S[i], p) if False else S[i]


def fit_view(xl, sl, xr, sr, az, el, margin=0.93):
    """camera target + distance so that globes from x = xl (size sl) to x = xr (size sr) fill the frame width."""
    a, e = math.radians(az), math.radians(el)
    back = (math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))
    pts = [(xl - RB * sl, -RB * sl, 0.0), (xl - RB * sl, -RB * sl, sl), (xl - RB * sl, RB * sl, 0.0),
           (xr + RB * sr, -RB * sr, 0.0), (xr + RB * sr, -RB * sr, sr), (xr + RB * sr, RB * sr, 0.0)]
    zt = float(os.environ.get("LZT", 0.60)) * sr
    vpts = [(xr, -RB * sr, 1.06 * sr), (xr, -RB * sr, -0.30 * sr)]
    tx = 0.5 * (xl + xr)

    def proj(d, tx_):
        C = (tx_ + d * back[0], d * back[1], zt + d * back[2])
        f = (-back[0], -back[1], -back[2])
        r = (f[1], -f[0], 0.0)
        rn = math.hypot(r[0], r[1])
        r = (r[0] / rn, r[1] / rn, 0.0)
        u = (r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0])
        out, vy = [], []
        for p in pts + vpts:
            v = (p[0] - C[0], p[1] - C[1], p[2] - C[2])
            depth = v[0] * f[0] + v[1] * f[1] + v[2] * f[2]
            if p in pts:
                out.append((v[0] * r[0] + v[1] * r[1]) / depth)
            else:
                vy.append(abs(v[0] * u[0] + v[1] * u[1] + v[2] * u[2]) / depth)
        return min(out), max(out), max(vy)
    d = 10.0
    for _ in range(4):
        lo, hi = 0.5, 400.0
        for _ in range(40):
            d = 0.5 * (lo + hi)
            mn, mx, my = proj(d, tx)
            if max(-mn, mx) > TANH * margin or my > TANV:
                lo = d
            else:
                hi = d
        d = hi
        mn, mx, my = proj(d, tx)
        tx += 0.5 * (mn + mx) * d * 0.9
    return (tx, 0.0, zt), d


# ------------------------------------------------------------------ per frame
def set_vis(o, v):
    o.hide_render = not v
    o.hide_viewport = not v


def world_tex(k, t):
    if k == 0:
        return pic_name(0, TL.picture_step0(t) if t < TL.T_LAND[0] else 28)
    if k == NG - 1:
        if t >= TL.T_FINAL:
            return "pic_k14_final.png"
        s = 46
        for tt, step in TL.T_STEP:
            if t >= tt:
                s = step
        return pic_name(14, s)
    return pic_name(k, TL.BORN[k])


def flakes(G, k, t):
    """snow flakes inside globe k (local coords): each agitation throws flakes up, they swirl and settle."""
    ev = EVENTS[k]
    top = 0.58
    for f in G["flakes"]:
        hmax, spin = 0.0, 0.0
        for te, A in ev:
            tau = t - te
            if tau <= 0 or A <= 0:
                continue
            rise = ease_out(tau / 0.4)
            hh = A * f["h"] * top * rise - f["v"] * max(0.0, tau - 0.4)
            hmax = max(hmax, hh)
            spin += A * f["sp"] * 2.2 * (1 - math.exp(-tau / 1.1))
        o = f["o"]
        if hmax <= 0.004:
            set_vis(o, False)
            continue
        set_vis(o, True)
        a = f["a"] + spin + 0.15 * math.sin(0.9 * t + f["ph"])
        r = f["r"] * (0.9 + 0.1 * math.sin(1.3 * t + f["ph"]))
        o.location = (r * math.cos(a), r * math.sin(a), HB + 0.045 + hmax)
        o.scale = (f["sz"],) * 3
        o.rotation_euler = (f["ph"], 0.6 * t + f["ph"], 0)


def apply(Sc, t):
    st = globe_states(t)
    for k, G in enumerate(Sc["globes"]):
        s = st[k]
        if s is None:
            for o in [G["base"], G["glass"], G["rim"]] + list(G["world"].children_recursive):
                set_vis(o, False)
            continue
        g = G["g"]
        g.location = (s["x"], 0.0, s["z"])
        g.rotation_euler = (0.0, s["roty"], 0.0)
        g.scale = (1, 1, 1)
        sq = s["sq"]
        xy, zz = (2 - sq) ** 0.5, sq
        set_vis(G["base"], s["base"] is not None)
        if s["base"] is not None:
            b = s["base"]
            G["base"].scale = (b * xy, b * xy, b * zz)
        on = s["dome_a"] is not None
        set_vis(G["glass"], on)
        set_vis(G["rim"], on)
        if on:
            sk = S[k]
            G["dome"].location = (0, 0, s["dome_dz"] + (s["base"] - sk) * HB * zz if s["base"] else s["dome_dz"])
            G["dome"].scale = (sk * xy, sk * xy, sk * zz)
            G["glass"].color = (1, 1, 1, s["dome_a"])
            G["rim"].hide_render = s["dome_a"] < 0.5
        won = s["world"] is not None
        for o in G["world"].children_recursive:
            if not o.name.startswith("flake"):
                set_vis(o, won)
        if not won:
            for f in G["flakes"]:
                set_vis(f["o"], False)
            continue
        ws = s["world"]
        G["world"].scale = (ws * xy, ws * xy, ws * zz)
        G["world"].location = (0, 0, (s["ground"] - ws) * HB * zz)
        im = tex(world_tex(k, t))
        tn = [n for n in G["card_m"].node_tree.nodes if n.type == "TEX_IMAGE"][0]
        if tn.image != im:
            tn.image = im
        flakes(G, k, t)
        # snowman life: head tilt, a wave in C, a wink at the end, a blink in the intro
        G["head"].rotation_euler = (0, math.radians(5) * math.sin(2 * math.pi * t / 3.1 + k), 0)
        if G["arm_r"] is not None:
            wv = 0.0
            for w0, w1 in ((TL.T_WAVE0, TL.T_WAVE1), (TL.T_STRUM, TL.T_STRUM + 0.5)):
                if k == NG - 1 and w0 <= t < w1 + 0.1:
                    u = (t - w0) / (w1 + 0.1 - w0)
                    wv = math.sin(math.pi * u) * (0.6 + 0.4 * math.sin(2 * math.pi * 4 * (t - w0) - math.pi / 2))
            G["arm_r"].rotation_euler = (0, math.radians(62 - 58 * wv), 0)
        blink = (1.75 <= t < 1.88 and k == 0) or (4.25 <= t < 4.38 and k == 0)
        wink = k == NG - 1 and TL.T_WINK0 <= t < TL.T_WINK1
        for i, e in enumerate(G["eyes"]):
            closed = blink or (wink and i == 1)
            e.scale = (0.011, 0.006, 0.0022) if closed else (0.0085, 0.006, 0.0095)

    # world-fixed and rig parts
    tgt, dist, az, el, fstop = camera_pose(t)
    size = dist * 0.56 * 2 * TANV                             # rig scale: the background always fills the frame
    a, e = math.radians(az), math.radians(el)
    cam, aim = Sc["cam"], Sc["aim"]
    aim.location = tgt
    cam.location = (tgt[0] + dist * math.sin(a) * math.cos(e), tgt[1] - dist * math.cos(a) * math.cos(e),
                    tgt[2] + dist * math.sin(e))
    cam.data.dof.focus_distance = max(0.1, dist - 0.35 * size)
    cam.data.dof.aperture_fstop = fstop / size
    rig = Sc["rig"]
    rig.location = tgt
    rig.scale = (size, size, size)
    mr = Sc["sill"].active_material.node_tree.nodes["depthfade"]
    mr.inputs["From Min"].default_value = 1.6 * size
    mr.inputs["From Max"].default_value = 5.5 * size
    light_in = 0.62 + 0.38 * ease(t / 1.6)
    glow_in = 0.45 + 0.55 * ease(t / 2.0)
    for name, (o, e0) in Sc["lights"].items():
        o.data.energy = e0 * size * size * light_in
    Sc["win"].active_material.node_tree.nodes["em"].inputs["Strength"].default_value = 0.55 * (0.35 + 0.65 * glow_in)
    for o, k in Sc["halos"]:
        o.color = (*o.color[:3], k * (0.3 + 0.7 * glow_in))
    for b in Sc["bokeh"]:
        x, y, z = b["p"]
        if b["fall"]:
            z = ((z - b["fall"] * t + 2.6) % 6.4) - 2.6
            x = x + 0.25 * math.sin(0.4 * t + b["ph"])
        b["o"].location = (x + 0.08 * math.sin(0.3 * t + b["ph"]), y, z)
        b["o"].scale = (b["r"],) * 3
        tw = 0.78 + 0.22 * math.sin(b["w"] * t * 2.0 + b["ph"])
        b["o"].color = (*b["c"], 1.1 * b["k"] * tw * glow_in)
    for m_ in Sc["dust"]:
        x, y, z = m_["p"]
        L = m_["L"]
        zz = ((z + m_["v"] * L * t) % (2.6 * L))
        m_["o"].location = (x + 0.08 * L * math.sin(0.7 * t + m_["ph"]) ,
                            y + 0.05 * L * math.cos(0.5 * t + m_["ph"]), zz)
        m_["o"].scale = (m_["r"],) * 3
        m_["o"].color = (1.0, 0.80, 0.55, 1.6 * (0.35 + 0.65 * (0.5 + 0.5 * math.sin(1.3 * t + m_["ph"]))) * glow_in)
    # sparkles at the dome rim on each landing (A..C) and at each landing in the row (D)
    bursts = []
    for j, tl in enumerate(TL.T_LAND):
        bursts.append((tl, 0.0, HB * S[j + 1] + 0.01, 0.95 * RD * S[j + 1], S[j + 1]))
    for k, t0 in enumerate(TL.T_HOP):
        i = 13 - k
        bursts.append((t0 + TL.HOP_DUR, XS[i], HB * S[i] * 0.5, 0.9 * RB * S[i], S[i]))
    active = [b for b in bursts if 0 <= t - b[0] < 0.55][:2]
    for k, sp in enumerate(Sc["spark"]):
        bi = k // 24
        if bi < len(active):
            tb, x, z, R, s_ = active[bi]
            u = (t - tb) / 0.55
            r = R * (0.85 + 0.45 * ease_out(u) * sp["s"])
            sp["o"].hide_render = False
            el_ = sp["z"] * 10.0
            sp["o"].location = (x + r * math.cos(sp["a"]), r * math.sin(sp["a"]) * 0.6,
                                z + r * math.sin(el_) * 0.4 + 0.12 * s_ * u)
            sz = 0.45 * sp["r"] * s_ * (1 - u) ** 0.7
            sp["o"].scale = (sz,) * 3
            sp["o"].color = (1.0, 0.86, 0.60, 26.0 * (1 - u) ** 1.5)
        else:
            sp["o"].hide_render = True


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
    cy.transmission_bounces = 8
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
    vs.exposure = 0.35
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
        if os.environ.get("REVERSE") == "1":                   # a helper job renders from the end
            jobs = jobs[::-1]
    import time
    for t, path in jobs:
        if os.path.exists(path) and a.frames:
            continue
        t0 = time.time()
        apply(Sc, t)
        sc.render.filepath = path + ".tmp.png"
        bpy.ops.render.render(write_still=True)
        os.replace(path + ".tmp.png", path)
        print(f"wrote {path} {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
