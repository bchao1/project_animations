"""Doorframe teaser: Blender (bpy 4.5) scene + per-frame animation + render. No text on screen.

A wooden doorframe in a sunlit hall. Pencil height marks climb the right casing (height = 1.68 m * side / 256 of the
real OURS[14] schedule); next to each mark a taped crayon drawing shows the real x0-hat of that step. Window light
falls on the wall; in the ending the light turns to late afternoon and the camera pulls back to the whole doorframe.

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
import bmesh  # noqa: E402 (after bpy)
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import timeline as TL  # noqa: E402

TEX = os.path.join(HERE, "data", "tex")
LENS = 50.0
TANH = 18.0 / LENS                       # tan(half horizontal fov), 36 mm sensor
DOOR_X0, DOOR_X1, DOOR_H = -0.92, 0.0, 2.10
CAS_W, CAS_D = 0.09, 0.022               # casing width and depth (it stands out of the wall)
WALL_T = 0.14
FAR_Y = 3.2                               # back wall of the room behind the door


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


def node(nt, kind, **kw):
    n = nt.nodes.new(kind)
    for k, v in kw.items():
        setattr(n, k, v)
    return n


def box(name, x0, x1, y0, y1, z0, z1, mat):
    bpy.ops.mesh.primitive_cube_add(size=1)
    o = bpy.context.object
    o.name = name
    o.scale = (x1 - x0, y1 - y0, z1 - z0)
    o.location = ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if mat:
        o.data.materials.append(mat)
    return o


def bevel(o, w=0.003):
    m = o.modifiers.new("bev", "BEVEL")
    m.width = w
    m.segments = 2
    m.limit_method = "ANGLE"


# ------------------------------------------------------------------ materials
def mat_wood(name, c0, c1, scale=3.0, rough=0.42, coat=0.25):
    """honey wood: stretched wave rings (grain along z) + fine noise."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    tc = node(nt, "ShaderNodeTexCoord")
    mp = node(nt, "ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (scale * 6, scale * 6, scale * 0.35)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    w = node(nt, "ShaderNodeTexWave", wave_type="RINGS")
    w.inputs["Scale"].default_value = 1.0
    w.inputs["Distortion"].default_value = 6.0
    w.inputs["Detail"].default_value = 4.0
    w.inputs["Detail Scale"].default_value = 1.5
    nt.links.new(mp.outputs["Vector"], w.inputs["Vector"])
    ns = node(nt, "ShaderNodeTexNoise")
    ns.inputs["Scale"].default_value = 180.0
    nt.links.new(mp.outputs["Vector"], ns.inputs["Vector"])
    mix = node(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
    nt.links.new(ns.outputs["Fac"], mix.inputs[0])
    mix.inputs[1].default_value = 0.25
    nt.links.new(w.outputs["Fac"], mix.inputs[2])
    ramp = node(nt, "ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*c0, 1)
    ramp.color_ramp.elements[1].color = (*c1, 1)
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[1].position = 0.95
    nt.links.new(mix.outputs[0], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = rough
    p.inputs["Coat Weight"].default_value = coat
    p.inputs["Coat Roughness"].default_value = 0.18
    bp = node(nt, "ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.05
    nt.links.new(w.outputs["Fac"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], p.inputs["Normal"])
    return m


def mat_floor(name):
    """planks along x: brick texture rows with wood colour per plank."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    tc = node(nt, "ShaderNodeTexCoord")
    br = node(nt, "ShaderNodeTexBrick")
    br.inputs["Scale"].default_value = 1.0
    br.inputs["Mortar Size"].default_value = 0.004
    br.inputs["Brick Width"].default_value = 1.6
    br.inputs["Row Height"].default_value = 0.14
    br.inputs["Color1"].default_value = (0.40, 0.22, 0.11, 1)
    br.inputs["Color2"].default_value = (0.52, 0.31, 0.16, 1)
    br.inputs["Mortar"].default_value = (0.10, 0.05, 0.03, 1)
    nt.links.new(tc.outputs["Object"], br.inputs["Vector"])
    mp = node(nt, "ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.5, 14.0, 1.0)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    ns = node(nt, "ShaderNodeTexNoise")
    ns.inputs["Scale"].default_value = 6.0
    ns.inputs["Detail"].default_value = 8.0
    nt.links.new(mp.outputs["Vector"], ns.inputs["Vector"])
    mul = node(nt, "ShaderNodeMixRGB", blend_type="MULTIPLY")
    mul.inputs["Fac"].default_value = 0.45
    nt.links.new(br.outputs["Color"], mul.inputs["Color1"])
    nt.links.new(ns.outputs["Color"], mul.inputs["Color2"])
    nt.links.new(mul.outputs["Color"], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.32
    p.inputs["Coat Weight"].default_value = 0.4
    p.inputs["Coat Roughness"].default_value = 0.12
    return m


def mat_plaster(name, rgb):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    tc = node(nt, "ShaderNodeTexCoord")
    ns = node(nt, "ShaderNodeTexNoise")
    ns.inputs["Scale"].default_value = 40.0
    ns.inputs["Detail"].default_value = 10.0
    nt.links.new(tc.outputs["Object"], ns.inputs["Vector"])
    ramp = node(nt, "ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (rgb[0] * 0.93, rgb[1] * 0.93, rgb[2] * 0.93, 1)
    ramp.color_ramp.elements[1].color = (*rgb, 1)
    nt.links.new(ns.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.9
    bp = node(nt, "ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.12
    bp.inputs["Distance"].default_value = 0.002
    nt.links.new(ns.outputs["Fac"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], p.inputs["Normal"])
    return m


def mat_plain(name, rgb, rough, metal=0.0, coat=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*rgb, 1)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    p.inputs["Coat Weight"].default_value = coat
    return m


def mat_paper(name, img):
    """crayon drawing: image colour, matte paper, alpha (fade-in) and emission strength (glint) set per frame."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    t = node(nt, "ShaderNodeTexImage")
    t.image = img
    t.interpolation = "Cubic"
    nt.links.new(t.outputs["Color"], p.inputs["Base Color"])
    nt.links.new(t.outputs["Color"], p.inputs["Emission Color"])
    p.inputs["Emission Strength"].default_value = 0.0
    p.inputs["Roughness"].default_value = 0.78
    p.inputs["Sheen Weight"].default_value = 0.25
    p.inputs["Subsurface Weight"].default_value = 0.0
    return m


def mat_tape(name, img):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    t = node(nt, "ShaderNodeTexImage")
    t.image = img
    nt.links.new(t.outputs["Color"], p.inputs["Base Color"])
    am = node(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(t.outputs["Alpha"], am.inputs[0])
    am.inputs[1].default_value = 1.0
    am.name = "alpha"
    nt.links.new(am.outputs[0], p.inputs["Alpha"])
    p.inputs["Roughness"].default_value = 0.55
    p.inputs["Transmission Weight"].default_value = 0.0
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
def paper_mesh(name, curl):
    """unit sheet in the xz plane facing -y, hinge (origin) at the top edge centre, z from 0 down to -1.
    The bottom corners lift off the wall by `curl` (fraction of the side)."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    N = 14
    vs = {}
    for i in range(N + 1):
        for k in range(N + 1):
            u, v = i / N, k / N                       # v = 0 top, 1 bottom
            lift = curl * (v ** 2.2) * (0.35 + 0.65 * abs(2 * u - 1) ** 1.5)
            vs[i, k] = bm.verts.new((u - 0.5, -lift, -v))
    for i in range(N):
        for k in range(N):
            f = bm.faces.new((vs[i, k], vs[i, k + 1], vs[i + 1, k + 1], vs[i + 1, k]))
            for lp, (a, b) in zip(f.loops, ((i, k), (i, k + 1), (i + 1, k + 1), (i + 1, k))):
                lp[uv].uv = (a / N, 1 - b / N)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return me


def quad_mesh(name):
    me = bpy.data.meshes.new(name)
    me.from_pydata([(-0.5, 0, -0.5), (0.5, 0, -0.5), (0.5, 0, 0.5), (-0.5, 0, 0.5)], [], [(0, 1, 2, 3)])
    uvl = me.uv_layers.new(name="UVMap")
    for lp, uvv in zip(me.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
        uvl.data[lp.index].uv = uvv
    return me


def pencil(sc):
    """pencil with its tip at the origin and the body along +z (hex painted body, sharpened wood, graphite)."""
    paint = mat_plain("pencil_paint", (0.10, 0.30, 0.34), 0.35, coat=0.6)
    woodm = mat_plain("pencil_wood", (0.78, 0.58, 0.38), 0.6)
    lead = mat_plain("lead", (0.05, 0.05, 0.055), 0.3, metal=0.5)
    parts = []
    bpy.ops.mesh.primitive_cylinder_add(vertices=6, radius=0.0042, depth=0.15, location=(0, 0, 0.022 + 0.075))
    o = bpy.context.object
    o.data.materials.append(paint)
    parts.append(o)
    bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=0.0040, radius2=0.0009, depth=0.019, location=(0, 0, 0.0035 + 0.0095))
    o = bpy.context.object
    o.data.materials.append(woodm)
    parts.append(o)
    bpy.ops.mesh.primitive_cone_add(vertices=16, radius1=0.0009, radius2=0.0001, depth=0.0035, location=(0, 0, 0.00175))
    o = bpy.context.object
    o.rotation_euler = (math.pi, 0, 0)
    o.data.materials.append(lead)
    parts.append(o)
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.0044, depth=0.012, location=(0, 0, 0.172 + 0.006))
    o = bpy.context.object
    o.data.materials.append(mat_plain("ferrule", (0.75, 0.70, 0.55), 0.3, metal=1.0))
    parts.append(o)
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.0042, depth=0.01, location=(0, 0, 0.184 + 0.005))
    o = bpy.context.object
    o.data.materials.append(mat_plain("eraser", (0.85, 0.50, 0.48), 0.7))
    parts.append(o)
    root = bpy.data.objects.new("pencil", None)
    sc.collection.objects.link(root)
    for o in parts:
        o.parent = root
    # the cone pointing down: flip the sharpened wood so its narrow end is at the tip
    parts[1].rotation_euler = (math.pi, 0, 0)
    return root, parts


# ------------------------------------------------------------------ scene
def build():
    sc = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    rnd = random.Random(7)
    wall = mat_plaster("wall", (0.80, 0.72, 0.60))
    farwall = mat_plaster("farwall", (0.86, 0.74, 0.58))
    oak = mat_wood("oak", (0.42, 0.22, 0.09), (0.74, 0.50, 0.26), scale=3.0)
    oak2 = mat_wood("oak2", (0.40, 0.21, 0.09), (0.70, 0.47, 0.24), scale=2.2)
    base = mat_wood("base", (0.36, 0.19, 0.08), (0.62, 0.40, 0.20), scale=2.0)

    # wall with the door opening (wall face at y = 0, room on the -y side)
    box("wall_l", -7.0, DOOR_X0, 0.0, WALL_T, 0.0, 3.2, wall)
    box("wall_r", DOOR_X1, 7.0, 0.0, WALL_T, 0.0, 3.2, wall)
    box("wall_t", DOOR_X0, DOOR_X1, 0.0, WALL_T, DOOR_H, 3.2, wall)
    # casing (stands out of the wall) and jamb linings
    cr = box("casing_r", DOOR_X1 - 0.004, DOOR_X1 + CAS_W, -CAS_D, 0.0, 0.0, DOOR_H + CAS_W, oak)
    cl = box("casing_l", DOOR_X0 - CAS_W, DOOR_X0 + 0.004, -CAS_D, 0.0, 0.0, DOOR_H + CAS_W, oak)
    ch = box("casing_h", DOOR_X0 - CAS_W - 0.012, DOOR_X1 + CAS_W + 0.012, -CAS_D - 0.004, 0.0, DOOR_H + CAS_W - 0.004,
             DOOR_H + CAS_W + 0.07, oak2)
    for o in (cr, cl, ch):
        bevel(o, 0.004)
    box("jamb_r", DOOR_X1 - 0.02, DOOR_X1, -0.001, WALL_T + 0.001, 0.0, DOOR_H, oak2)
    box("jamb_l", DOOR_X0, DOOR_X0 + 0.02, -0.001, WALL_T + 0.001, 0.0, DOOR_H, oak2)
    box("jamb_t", DOOR_X0, DOOR_X1, -0.001, WALL_T + 0.001, DOOR_H - 0.02, DOOR_H, oak2)
    # baseboards
    bevel(box("base_r", DOOR_X1 + CAS_W, 7.0, -0.016, 0.0, 0.0, 0.11, base), 0.003)
    bevel(box("base_l", -7.0, DOOR_X0 - CAS_W, -0.016, 0.0, 0.0, 0.11, base), 0.003)
    # floor (both rooms) and the room behind the door
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, -4.0, 0))
    fl = bpy.context.object
    fl.scale = (24, 24, 1)
    fl.data.materials.append(mat_floor("floor"))
    box("far_wall", -5.0, 5.0, FAR_Y, FAR_Y + 0.1, 0.0, 3.2, farwall)
    box("far_side", -5.0, -4.9, WALL_T, FAR_Y, 0.0, 3.2, farwall)
    box("far_side2", 4.9, 5.0, WALL_T, FAR_Y, 0.0, 3.2, farwall)
    box("far_ceil", -5.0, 5.0, WALL_T, FAR_Y, 3.2, 3.3, farwall)

    # pencil marks on the right casing: unit bar, origin at its left end
    lead = mat_plain("graphite", (0.09, 0.085, 0.085), 0.38, metal=0.35)
    me_bar = bpy.data.meshes.new("bar")
    me_bar.from_pydata([(0, -0.5, -0.5), (1, -0.5, -0.5), (1, 0.5, -0.5), (0, 0.5, -0.5),
                        (0, -0.5, 0.5), (1, -0.5, 0.5), (1, 0.5, 0.5), (0, 0.5, 0.5)], [],
                       [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)])
    me_bar.materials.append(lead)
    marks = []
    for i, h in enumerate(TL.MARK_H):
        o = bpy.data.objects.new(f"mark{i}", me_bar)
        sc.collection.objects.link(o)
        o.location = (DOOR_X1 + 0.012 + rnd.uniform(-0.003, 0.003), -CAS_D - 0.0003, h)
        o.rotation_euler = (0, math.radians(rnd.uniform(-1.2, 1.2)), 0)
        marks.append({"o": o, "len": 0.062 + rnd.uniform(-0.006, 0.004)})

    # papers and tape
    tape_img = bpy.data.images.load(os.path.join(TEX, "tape.png"))
    tape_m = mat_tape("tape", tape_img)
    me_q = quad_mesh("quad")
    me_q.materials.append(tape_m)
    papers = []
    layer = {}
    for j, (mi, step, tland) in enumerate(TL.PAPERS):
        L = layer.get(mi, 0)
        layer[mi] = L + 1
        w = TL.PAPER_W[mi]
        me = paper_mesh(f"paper{j}", 0.035 if L == 0 else 0.02)
        img = bpy.data.images.load(os.path.join(TEX, f"p{j:02d}.png"))
        m = mat_paper(f"pm{j}", img)
        m.blend_method = "HASHED" if hasattr(m, "blend_method") else None
        me.materials.append(m)
        o = bpy.data.objects.new(f"paper{j}", me)
        sc.collection.objects.link(o)
        rot = math.radians(rnd.uniform(-3.5, 3.5)) if L == 0 else math.radians(rnd.uniform(-5, 5))
        dx = 0.0 if L == 0 else rnd.uniform(-0.06, 0.06) * w
        dz = 0.0 if L == 0 else rnd.uniform(-0.05, 0.03) * w
        home = (TL.PAPER_XC[mi] + dx, -0.0012 - 0.0016 * L, TL.MARK_H[mi] + w / 2 + dz)
        tapes = []
        tl = 0.26 * w + 0.012
        for side in (-1, 1):
            q = bpy.data.objects.new(f"tape{j}_{side}", me_q)
            sc.collection.objects.link(q)
            q.parent = o
            q.location = (side * 0.44, -0.0007 / w, -0.035)
            q.rotation_euler = (0, math.radians(side * rnd.uniform(32, 46)), 0)
            q.scale = (tl / w, 1, 0.32 * tl / w)
            tapes.append(q)
        papers.append({"o": o, "m": m, "w": w, "rot": rot, "home": home, "t": tland, "mi": mi, "L": L, "tapes": tapes,
                       "tl": tl})

    pen_root, pen_parts = pencil(sc)

    # window gobo: an invisible occluder with a 2x2-pane hole between the sun and the wall (shadow rays only)
    gobo = bpy.data.objects.new("gobo", None)
    sc.collection.objects.link(gobo)
    HW, HH, MUL = 0.55, 0.70, 0.035                     # half hole size (x, y in gobo space), mullion half width
    occ = mat_plain("occ", (0, 0, 0), 1.0)
    pieces = [(-6, -HW, -6, 6), (HW, 6, -6, 6), (-HW, HW, HH, 6), (-HW, HW, -6, -HH), (-MUL, MUL, -HH, HH), (-HW, HW, -MUL, MUL)]
    for k, (x0, x1, y0, y1) in enumerate(pieces):
        bpy.ops.mesh.primitive_plane_add(size=1)
        o = bpy.context.object
        o.name = f"occ{k}"
        o.scale = (x1 - x0, y1 - y0, 1)
        o.location = ((x0 + x1) / 2, (y0 + y1) / 2, 0)
        bpy.ops.object.transform_apply(location=True, scale=True)
        o.data.materials.append(occ)
        o.parent = gobo
        o.visible_camera = False
        o.visible_diffuse = False
        o.visible_glossy = False
        o.visible_transmission = False
        o.visible_volume_scatter = False

    ld = bpy.data.lights.new("sun", "SUN")
    ld.angle = math.radians(1.2)
    sun = bpy.data.objects.new("sun", ld)
    sc.collection.objects.link(sun)
    # cool sky fill from the room side, warm light in the room behind the door
    fd = bpy.data.lights.new("fill", "AREA")
    fd.shape = "DISK"
    fd.size = 3.0
    fd.color = (0.80, 0.86, 1.0)
    fill = bpy.data.objects.new("fill", fd)
    sc.collection.objects.link(fill)
    fill.location = (0.6, -4.5, 2.6)
    fill.rotation_euler = (math.radians(70), 0, 0)
    bd = bpy.data.lights.new("back", "AREA")
    bd.shape = "RECTANGLE"
    bd.size, bd.size_y = 2.5, 1.5
    bd.color = (1.0, 0.78, 0.52)
    back = bpy.data.objects.new("back", bd)
    sc.collection.objects.link(back)
    back.location = (-0.6, 1.6, 3.0)
    back.rotation_euler = (math.radians(-20), 0, 0)

    # bokeh: fairy lights in the room behind the door, dust motes in the sunbeam
    bpy.ops.mesh.primitive_plane_add(size=2)
    disc = bpy.context.object.data
    bpy.data.objects.remove(bpy.context.object, do_unlink=True)
    disc_b = disc.copy()
    disc_b.materials.append(mat_glow("bokeh", 0.72, 1.0))
    disc_d = disc.copy()
    disc_d.materials.append(mat_glow("dust", 0.0, 1.0, gauss=True))
    bokeh = []
    for k in range(26):
        o = bpy.data.objects.new(f"bokeh{k}", disc_b)
        sc.collection.objects.link(o)
        o.visible_shadow = False
        o.visible_diffuse = False
        o.visible_glossy = False
        u = k / 25
        x = lerp(-3.0, 1.6, u)
        bokeh.append({"o": o, "p": (x, FAR_Y - 0.25, 2.35 - 0.35 * math.sin(math.pi * (u * 2.3 % 1)) + rnd.uniform(-0.04, 0.04)),
                      "r": rnd.uniform(0.035, 0.06), "ph": rnd.uniform(0, 6.28),
                      "c": rnd.choice([(1.0, 0.62, 0.25), (1.0, 0.72, 0.38), (1.0, 0.52, 0.20)]), "k": rnd.uniform(0.6, 1.0)})
    dust = []
    for k in range(110):
        o = bpy.data.objects.new(f"dust{k}", disc_d)
        sc.collection.objects.link(o)
        o.visible_shadow = False
        o.visible_diffuse = False
        o.visible_glossy = False
        dust.append({"o": o, "u": rnd.uniform(0.04, 0.85), "a": rnd.uniform(-1, 1), "b": rnd.uniform(-1, 1),
                     "r": rnd.uniform(0.0012, 0.0035), "ph": rnd.uniform(0, 6.28), "v": rnd.uniform(0.005, 0.02)})

    cd = bpy.data.cameras.new("cam")
    cd.lens = LENS
    cd.sensor_width = 36
    cd.sensor_fit = "HORIZONTAL"
    cd.dof.use_dof = True
    cd.dof.aperture_blades = 0
    cd.clip_start = 0.02
    cam = bpy.data.objects.new("cam", cd)
    sc.collection.objects.link(cam)
    sc.camera = cam
    aim = bpy.data.objects.new("aim", None)
    sc.collection.objects.link(aim)
    c = cam.constraints.new("TRACK_TO")
    c.target = aim
    c.track_axis = "TRACK_NEGATIVE_Z"
    c.up_axis = "UP_Y"
    for b in bokeh + dust:
        cr_ = b["o"].constraints.new("COPY_ROTATION")
        cr_.target = cam

    w = sc.world or bpy.data.worlds.new("world")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.55, 0.50, 0.46, 1)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.12
    return {"marks": marks, "papers": papers, "pen": pen_root, "gobo": gobo, "sun": sun, "fill": fill, "back": back,
            "bokeh": bokeh, "dust": dust, "cam": cam, "aim": aim}


# ------------------------------------------------------------------ light and camera
def afternoon(t):
    return ease((t - 13.8) / 4.2)


def sun_state(t):
    """(direction the light travels, patch centre on the wall, colour, strength)."""
    a = afternoon(t)
    el = math.radians(lerp(38, 20, a) - 1.0 * t / TL.DUR)
    az = math.radians(lerp(32, 46, a) + 0.6 * t)
    d = Vector((math.cos(el) * math.sin(az), math.cos(el) * math.cos(az), -math.sin(el)))
    cx = lerp(0.34, 0.62, ease(t / 13.5)) + 0.75 * a
    cz = lerp(0.62, 0.92, ease(t / 13.5)) + 0.15 * a
    col = tuple(lerp(c0, c1, a) for c0, c1 in zip((1.0, 0.86, 0.68), (1.0, 0.60, 0.32)))
    return d, Vector((cx, 0.0, cz)), col, lerp(5.0, 4.4, a)


def frame_box(i):
    """(x0, x1, z0, z1) to frame when marks 0..i are up."""
    w = TL.PAPER_W[i]
    x0 = DOOR_X1 - 0.07 - 0.02 * i
    x1 = TL.PAPER_XC[i] + w / 2 + 0.04
    z0 = TL.MARK_H[0] - TL.PAPER_W[0] * 0.4 - 0.02 * i
    z1 = TL.MARK_H[i] + w * 1.05
    return x0, x1, z0, z1


def box_pose(b, pad=1.18):
    x0, x1, z0, z1 = b
    W = max(x1 - x0, (z1 - z0) * 16 / 9) * pad
    return (0.5 * (x0 + x1), 0.5 * (z0 + z1), W)


END_BOX = (DOOR_X0 - CAS_W - 0.20, TL.PAPER_XC[-1] + TL.PAPER_W[-1] / 2 + 0.22, 0.0, DOOR_H + 0.16)
CAM_TAU = 0.40


def follow(t):
    """(x, z, W): the frame follows each new mark with a lag (starts 0.1 s before the mark)."""
    x, z, W = box_pose(frame_box(0), 1.35)
    for i in range(1, 12):
        t0 = TL.T_MARK[i] - 0.1
        if t > t0:
            nx, nz, nW = box_pose(frame_box(i))
            k = 1 - math.exp(-(t - t0) / CAM_TAU)
            x, z, W = lerp(x, nx, k), lerp(z, nz, k), lerp(W, nW, k)
    return x, z, W


def camera_pose(t):
    """(target, distance, azimuth deg, elevation deg, fstop)."""
    x, z, W = follow(t)
    az = lerp(-16, -8, ease(t / 8.0)) + lerp(0, 4, ease((t - 8) / 6))
    el = 4.0
    # intro: a slow push in on the first mark
    if t < TL.T_MARK[1]:
        W *= lerp(1.25, 1.0, ease(t / TL.T_MARK[1]))
    p = ease((t - TL.T_PULL0) / (TL.T_PULL1 - TL.T_PULL0))
    if p > 0:
        ex, ez, eW = box_pose(END_BOX, 1.03)
        x, z, W = lerp(x, ex, p), lerp(z, ez, p), lerp(W, eW, p)
        az = lerp(az, -6.0, p)
        el = lerp(el, 3.0, p)
    W *= 1 - 0.035 * ease((t - TL.T_PULL1) / (TL.DUR - TL.T_PULL1))   # a slow push in on the final view
    dist = W / (2 * TANH)
    fstop = clamp(2.2 * W / 0.4, 2.0, 22.0)
    return (x, 0.0, z), dist, az, el, fstop


# ------------------------------------------------------------------ per frame
def paper_state(P, t):
    """None (hidden) or (location, rotation, alpha, tape scale)."""
    t1 = P["t"]
    t0 = t1 - TL.PAPER_DUR
    if t < t0:
        return None
    p = clamp((t - t0) / TL.PAPER_DUR)
    hx, hy, hz = P["home"]
    w = P["w"]
    e = ease_out(p)
    swing = -math.radians(55) * (1 - p) ** 2
    u = (t - t1) / 0.45
    if 0 <= u < 1:
        swing -= math.radians(5) * abs(math.sin(2 * math.pi * u * 1.5)) * (1 - u) ** 2
    loc = (hx + 0.06 * w * (1 - e), hy - 0.05 * w * (1 - e), hz + 0.12 * w * (1 - e))
    rot = (swing, P["rot"] * (0.4 + 0.6 * e), 0.0)
    alpha = ease(p / 0.3)
    ts = ease_out((t - t1 + 0.02) / 0.12)
    return loc, rot, alpha, ts


def pencil_state(t, S):
    """pencil tip position and visibility: it draws each mark left to right in MARK_DUR, then lifts away."""
    best = None
    for i, tm in enumerate(TL.T_MARK):
        if tm - 0.24 <= t < tm + 0.34:
            best = i
    if best is None:
        return None
    i = best
    tm = TL.T_MARK[i]
    mk = S["marks"][i]["o"]
    L = S["marks"][i]["len"]
    x0, y0, z0 = mk.location
    start = Vector((x0 - 0.004, y0 - 0.0006, z0))
    end = Vector((x0 + L, y0 - 0.0006, z0))
    away = Vector((0.07, -0.10, 0.05))
    if t < tm:
        u = ease((t - (tm - 0.24)) / 0.24)
        prev = TL.T_MARK[i - 1] if i else -9
        if tm - prev <= 0.5 + 1e-6:                      # comes straight from the previous mark
            pm = S["marks"][i - 1]
            a = Vector(pm["o"].location) + Vector((pm["len"], -0.0006, 0)) + away * 0.5
        else:
            a = start + away * 2.0
        p = a.lerp(start + Vector((0, -0.002, 0.004)), u)
        if u > 0.8:
            p = p.lerp(start, (u - 0.8) / 0.2)
        return p, 1.0
    if t < tm + TL.MARK_DUR:
        u = (t - tm) / TL.MARK_DUR
        return start.lerp(end, ease(u)), 1.0
    u = ease((t - tm - TL.MARK_DUR) / (0.34 - TL.MARK_DUR))
    nxt = TL.T_MARK[i + 1] if i + 1 < 12 else 99
    if nxt - tm <= 0.5 + 1e-6:
        return end.lerp(end + away * 0.5, u), 1.0
    return end.lerp(end + away * 2.0, u), 1.0


def apply(S, t):
    # marks
    for i, m in enumerate(S["marks"]):
        u = (t - TL.T_MARK[i]) / TL.MARK_DUR
        o = m["o"]
        o.hide_render = u <= 0
        o.scale = (max(1e-4, m["len"] * ease(u) if u < 1 else m["len"]), 0.0008, 0.0030)
    # papers
    for P in S["papers"]:
        st = paper_state(P, t)
        o = P["o"]
        o.hide_render = st is None
        for q in P["tapes"]:
            q.hide_render = st is None or st[3] <= 0
        if st is None:
            continue
        loc, rot, alpha, ts = st
        o.location = loc
        o.rotation_euler = (rot[0], rot[1], rot[2])
        o.scale = (P["w"], P["w"], P["w"])
        bsdf = P["m"].node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Alpha"].default_value = alpha
        g = 0.0
        top = max((q for q in S["papers"] if q["mi"] == P["mi"]), key=lambda q: q["L"])
        if top is P:
            u = (t - TL.T_GLINT[P["mi"]]) / 0.5
            if 0 <= u < 1:
                g = 0.55 * math.sin(math.pi * u) ** 2
        bsdf.inputs["Emission Strength"].default_value = g
        for q in P["tapes"]:
            sx = P["tl"] / P["w"]
            q.scale = (sx * max(ts, 1e-3), 1, 0.32 * sx * max(ts, 1e-3))
    # pencil
    ps = pencil_state(t, S)
    pen = S["pen"]
    for ch in pen.children:
        ch.hide_render = ps is None
    if ps is not None:
        p, _ = ps
        pen.location = p
        axis = Vector((0.55, -0.62, 0.56)).normalized()
        pen.rotation_mode = "QUATERNION"
        pen.rotation_quaternion = axis.to_track_quat("Z", "Y")
    # sun, window patch
    d, C, col, s = sun_state(t)
    sun = S["sun"]
    sun.rotation_mode = "QUATERNION"
    sun.rotation_quaternion = (-d).to_track_quat("Z", "Y")
    sun.data.color = col
    wake = 0.55 + 0.45 * ease(t / 1.4)
    sun.data.energy = s * wake
    g = S["gobo"]
    g.rotation_mode = "QUATERNION"
    g.rotation_quaternion = (-d).to_track_quat("Z", "Y")
    g.location = C - d * 2.4
    a = afternoon(t)
    S["fill"].data.energy = lerp(220, 150, a) * wake
    S["back"].data.energy = lerp(260, 320, a) * wake
    S["back"].data.color = tuple(lerp(c0, c1, a) for c0, c1 in zip((1.0, 0.80, 0.56), (1.0, 0.62, 0.36)))
    # camera
    tgt, dist, az, el, fstop = camera_pose(t)
    A, E = math.radians(az), math.radians(el)
    cam, aim = S["cam"], S["aim"]
    aim.location = tgt
    cam.location = (tgt[0] + dist * math.sin(A) * math.cos(E), tgt[1] - dist * math.cos(A) * math.cos(E),
                    tgt[2] + dist * math.sin(E))
    cam.data.dof.focus_distance = dist
    cam.data.dof.aperture_fstop = fstop
    # bokeh (fairy lights through the door) and dust in the sunbeam
    for b in S["bokeh"]:
        x, y, z = b["p"]
        b["o"].location = (x, y, z)
        b["o"].scale = (b["r"],) * 3
        tw = 0.8 + 0.2 * math.sin(1.7 * t + b["ph"])
        b["o"].color = (*b["c"], 2.4 * b["k"] * tw)
    side = Vector((-d.y, d.x, 0)).normalized()
    up = side.cross(d).normalized()
    for m_ in S["dust"]:
        u = m_["u"]
        p = C - d * (2.4 * u) + side * (m_["a"] * 0.5) + up * (m_["b"] * 0.6)
        p += Vector((0.03 * math.sin(0.4 * t + m_["ph"]), 0.02 * math.cos(0.3 * t + m_["ph"]),
                     (m_["v"] * t + 0.6) % 1.2 - 0.6))
        if p.y > -0.01:
            p.y = -0.01 - (p.y % 0.3)
        m_["o"].location = p
        m_["o"].scale = (m_["r"],) * 3
        m_["o"].color = (1.0, 0.86, 0.62, 4.0 * (0.4 + 0.6 * (0.5 + 0.5 * math.sin(1.1 * t + m_["ph"]))) * wake)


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
    cy.adaptive_threshold = 0.015
    cy.max_bounces = 6
    cy.diffuse_bounces = 3
    cy.transparent_max_bounces = 16
    cy.caustics_reflective = False
    cy.caustics_refractive = False
    cy.sample_clamp_indirect = 5.0
    sc.render.use_persistent_data = True
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_depth = "8"
    vs = sc.view_settings
    try:
        vs.view_transform = "AgX"
        vs.look = "AgX - Base Contrast"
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
    ap.add_argument("--exposure", type=float, default=None)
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
    if a.exposure is not None:
        sc.view_settings.exposure = a.exposure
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
