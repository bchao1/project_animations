"""Darkroom teaser: Blender (bpy 4.5) scene + per-frame animation + render. No text on screen.

Run with the bpy venv (see CLAUDE.md):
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
P = TL.P
LENS = 50.0
TANV = 18.0 * 9 / 16 / LENS
TANH = 18.0 / LENS

FLOOR = 0.10                     # inner floor of the tray
SURF = 0.32                      # developer surface
TRAY_IN = 5.0                    # inner side of the tray
LIFT = 1.2                       # lens height above the surface = LIFT x paper side (projection grows with height)
COL_Y = 3.4                      # enlarger column
LINE_Y, LINE_Z, LINE_HALF, SAG = 4.6, 12.6, 16.0, 0.55
GAP = 0.22
SAFE = (1.0, 0.10, 0.035)        # safelight colour
WARM = (1.0, 0.60, 0.30)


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


def lerp3(a, b, x):
    return tuple(lerp(p, q, x) for p, q in zip(a, b))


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


def link(o, sc):
    sc.collection.objects.link(o)
    return o


# ------------------------------------------------------------------ materials
def mat_plain(name, rgb, rough, coat=0.0, metal=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*rgb, 1)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Coat Weight"].default_value = coat
    p.inputs["Coat Roughness"].default_value = 0.05
    p.inputs["Metallic"].default_value = metal
    return m


def mat_liquid(name, tint=(0.98, 0.95, 0.88)):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*tint, 1)
    p.inputs["Transmission Weight"].default_value = 1.0
    p.inputs["Roughness"].default_value = 0.0
    p.inputs["IOR"].default_value = 1.33
    return m


def mat_print(name):
    """paper: base = mix(paper white, mix(grey tex, colour tex, col), dev); emission = white x flash (exposure)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    tg = node(nt, "ShaderNodeTexImage", name="texG", interpolation="Cubic")
    tcol = node(nt, "ShaderNodeTexImage", name="texC", interpolation="Cubic")
    col = value(nt, "col", 0.0)
    dev = value(nt, "dev", 1.0)
    fl = value(nt, "flash", 0.0)
    m1 = node(nt, "ShaderNodeMix", data_type="RGBA")
    nt.links.new(col.outputs[0], m1.inputs["Factor"])
    nt.links.new(tg.outputs["Color"], m1.inputs[6])
    nt.links.new(tcol.outputs["Color"], m1.inputs[7])
    m2 = node(nt, "ShaderNodeMix", data_type="RGBA")
    nt.links.new(dev.outputs[0], m2.inputs["Factor"])
    m2.inputs[6].default_value = (0.84, 0.82, 0.76, 1)
    nt.links.new(m1.outputs[2], m2.inputs[7])
    nt.links.new(m2.outputs[2], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.42
    p.inputs["Emission Color"].default_value = (1.0, 0.93, 0.80, 1)
    nt.links.new(fl.outputs[0], p.inputs["Emission Strength"])
    al = value(nt, "alpha", 1.0)
    nt.links.new(al.outputs[0], p.inputs["Alpha"])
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


def mat_beam(name):
    """exposure light cone: additive, brighter near the lens (object z = 1) and soft at the side faces."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    out = nt.nodes["Material Output"]
    tc = node(nt, "ShaderNodeTexCoord")
    sep = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    pw = node(nt, "ShaderNodeMath", operation="POWER")
    nt.links.new(sep.outputs["Z"], pw.inputs[0])
    pw.inputs[1].default_value = 1.6
    lw = node(nt, "ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.5
    inv = node(nt, "ShaderNodeMath", operation="SUBTRACT")
    inv.inputs[0].default_value = 1.0
    nt.links.new(lw.outputs["Facing"], inv.inputs[1])
    mul = node(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(pw.outputs[0], mul.inputs[0])
    nt.links.new(inv.outputs[0], mul.inputs[1])
    add0 = node(nt, "ShaderNodeMath", operation="ADD")
    nt.links.new(mul.outputs[0], add0.inputs[0])
    add0.inputs[1].default_value = 0.08
    oi = node(nt, "ShaderNodeObjectInfo")
    mul2 = node(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(add0.outputs[0], mul2.inputs[0])
    nt.links.new(oi.outputs["Alpha"], mul2.inputs[1])
    em = node(nt, "ShaderNodeEmission")
    em.inputs["Color"].default_value = (1.0, 0.92, 0.78, 1)
    nt.links.new(mul2.outputs[0], em.inputs["Strength"])
    tr = node(nt, "ShaderNodeBsdfTransparent")
    add = node(nt, "ShaderNodeAddShader")
    nt.links.new(tr.outputs[0], add.inputs[0])
    nt.links.new(em.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], out.inputs["Surface"])
    return m


def mat_emit(name, rgb, strength):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    em = node(nt, "ShaderNodeEmission")
    em.name = "em"
    em.inputs["Color"].default_value = (*rgb, 1)
    em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    return m


# ------------------------------------------------------------------ meshes
def box_mesh(name, sx, sy, sz, z0=0.0):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((v.co.x * sx, v.co.y * sy, v.co.z * sz + z0 + sz / 2 - 0.0))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    return me


def obj(sc, name, me, mats=(), loc=(0, 0, 0), bevel=0.0, seg=3):
    o = link(bpy.data.objects.new(name, me), sc)
    for m in mats:
        o.data.materials.append(m)
    o.location = loc
    if bevel:
        b = o.modifiers.new("bev", "BEVEL")
        b.width = bevel
        b.segments = seg
        b.limit_method = "ANGLE"
    return o


def tray_mesh(name, side, depth, wall):
    """open box: outer side x side x depth, wall thickness `wall`, base at z = 0."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((v.co.x * side, v.co.y * side, (v.co.z + 0.5) * depth))
    top = [f for f in bm.faces if f.normal.z > 0.9]
    bmesh.ops.delete(bm, geom=top, context="FACES")
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    return me


def print_flat_mesh(name):
    """unit square lying flat (z = 0), centre at origin, uv 0..1."""
    me = bpy.data.meshes.new(name)
    me.from_pydata([(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0), (-0.5, 0.5, 0)], [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new(name="UVMap")
    for lp, (u, v) in zip(me.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
        uv.data[lp.index].uv = (u, v)
    return me


def print_hang_mesh(name):
    """unit square standing in the xz plane facing -y, origin at the top centre (it swings from the clips)."""
    me = bpy.data.meshes.new(name)
    me.from_pydata([(-0.5, 0, -1), (0.5, 0, -1), (0.5, 0, 0), (-0.5, 0, 0)], [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new(name="UVMap")
    for lp, (u, v) in zip(me.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
        uv.data[lp.index].uv = (u, v)
    return me


def frustum_mesh(name, top):
    """square frustum: bottom side 1 at z = 0, top side `top` at z = 1 (open ends)."""
    b, t = 0.5, top / 2
    vs = [(-b, -b, 0), (b, -b, 0), (b, b, 0), (-b, b, 0), (-t, -t, 1), (t, -t, 1), (t, t, 1), (-t, t, 1)]
    fs = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(vs, [], fs)
    return me


NG = 251
GX = np.linspace(-TRAY_IN / 2, TRAY_IN / 2, NG)
XX, YY = np.meshgrid(GX, GX, indexing="xy")


def liquid_mesh(name):
    me = bpy.data.meshes.new(name)
    vs = np.stack([XX.ravel(), YY.ravel(), np.zeros(NG * NG)], 1)
    idx = np.arange(NG * NG).reshape(NG, NG)
    fs = np.stack([idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()], 1)
    me.from_pydata(vs.tolist(), [], fs.tolist())
    for p in me.polygons:
        p.use_smooth = True
    return me


# ------------------------------------------------------------------ scene
IMG = {}


def tex(name):
    if name not in IMG:
        IMG[name] = bpy.data.images.load(os.path.join(TEX, name), check_existing=True)
    return IMG[name]


def line_xs():
    W = sum(P) + GAP * 10
    xs, x = [], -W / 2
    for p in P:
        xs.append(x + p / 2)
        x += p + GAP
    return xs, W


LX, LW = line_xs()


def line_z(x):
    return LINE_Z - SAG * (1 - (x / LINE_HALF) ** 2)


def build():
    sc = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    rnd = random.Random(5)

    # table (dark wet slate), fades out with distance so there is no horizon line
    tm = mat_plain("table", (0.035, 0.032, 0.03), 0.22, coat=0.5)
    nt = tm.node_tree
    tc = node(nt, "ShaderNodeTexCoord")
    ln = node(nt, "ShaderNodeVectorMath", operation="LENGTH")
    nt.links.new(tc.outputs["Object"], ln.inputs[0])
    mr = node(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    mr.inputs["From Min"].default_value = 9.0
    mr.inputs["From Max"].default_value = 22.0
    mr.inputs["To Min"].default_value = 1.0
    mr.inputs["To Max"].default_value = 0.0
    nt.links.new(ln.outputs["Value"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], nt.nodes["Principled BSDF"].inputs["Alpha"])
    nz = node(nt, "ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 3.0
    rr = node(nt, "ShaderNodeMapRange")
    rr.inputs["To Min"].default_value = 0.12
    rr.inputs["To Max"].default_value = 0.4
    nt.links.new(nz.outputs["Fac"], rr.inputs["Value"])
    nt.links.new(rr.outputs["Result"], nt.nodes["Principled BSDF"].inputs["Roughness"])
    bpy.ops.mesh.primitive_plane_add(size=60, location=(0, 2, 0))
    table = bpy.context.object
    table.data.materials.append(tm)

    # developer tray (the main one) and two more trays as fixed scale references
    plast = mat_plain("tray", (0.05, 0.05, 0.055), 0.28, coat=0.4)
    plast2 = mat_plain("tray2", (0.32, 0.30, 0.28), 0.3, coat=0.4)
    liq = mat_liquid("dev")
    trays = []
    for name, x, side, m in (("tray", 0.0, TRAY_IN + 0.2, plast), ("trayL", -6.4, 4.6, plast2), ("trayR", 6.4, 4.6, plast)):
        o = obj(sc, name, tray_mesh(name, side, 0.52, 0.1), [m], (x, 0.0 if x == 0 else 0.7, 0.0))
        s = o.modifiers.new("solid", "SOLIDIFY")
        s.thickness = 0.1
        s.offset = -1
        b = o.modifiers.new("bev", "BEVEL")
        b.width = 0.035
        b.segments = 3
        b.limit_method = "ANGLE"
        trays.append(o)
        if x != 0:
            bpy.ops.mesh.primitive_plane_add(size=side - 0.2, location=(x, 0.7, SURF - 0.02))
            lq = bpy.context.object
            lq.data.materials.append(liq)
            lq.visible_shadow = False
    liquid = obj(sc, "liquid", liquid_mesh("liquid"), [liq], (0, 0, SURF))
    liquid.visible_shadow = False

    # prints in the tray (flat) and on the drying line (hanging)
    me_flat, me_hang = print_flat_mesh("flat"), print_hang_mesh("hang")
    prints, hangs = [], []
    for j in range(11):
        m = mat_print(f"pt{j}")
        o = obj(sc, f"print{j}", me_flat.copy(), [m], (0, 0, FLOOR + 0.004 + 0.004 * j))
        o.scale = (P[j], P[j], 1)
        prints.append(o)
        mh = mat_print(f"ph{j}")
        mh.node_tree.nodes["texG"].image = tex(f"gl_{j:02d}.png")
        mh.node_tree.nodes["texC"].image = tex(f"c_{j:02d}.png")
        oh = obj(sc, f"hang{j}", me_hang.copy(), [mh])
        oh.scale = (P[j], 1, P[j])
        hangs.append(oh)

    # enlarger: baseboard, column with a rack, carriage arm, head, bellows, lens
    metal = mat_plain("metal", (0.55, 0.55, 0.56), 0.25, metal=1.0)
    black = mat_plain("black", (0.02, 0.02, 0.022), 0.45, coat=0.2)
    bellows = mat_plain("bellows", (0.012, 0.012, 0.012), 0.7)
    obj(sc, "base", box_mesh("base", 2.6, 1.6, 0.12), [black], (0, COL_Y + 0.2, 0), bevel=0.03)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.17, depth=10.0, location=(0, COL_Y, 5.0), vertices=48)
    col = bpy.context.object
    col.data.materials.append(metal)
    for p_ in col.data.polygons:
        p_.use_smooth = True
    bm = bmesh.new()
    for k in range(78):
        z = 0.6 + 0.12 * k
        r = bmesh.ops.create_cube(bm, size=1.0)
        for v in r["verts"]:
            v.co = Vector((v.co.x * 0.16, v.co.y * 0.05 - 0.19, v.co.z * 0.045 + z))
    rme = bpy.data.meshes.new("rack")
    bm.to_mesh(rme)
    bm.free()
    obj(sc, "rack", rme, [metal], (0, COL_Y, 0))
    head = bpy.data.objects.new("head", None)
    link(head, sc)
    parts = [
        obj(sc, "carriage", box_mesh("carr", 0.6, 0.55, 0.7), [black], (0, COL_Y - 0.05, 0.75), bevel=0.04),
        obj(sc, "arm", box_mesh("arm", 0.32, COL_Y - 0.6, 0.22), [black], (0, 0.3 + (COL_Y - 0.6) / 2, 1.05), bevel=0.03),
        obj(sc, "housing", box_mesh("housing", 1.5, 1.5, 0.95), [black], (0, 0, 0.62), bevel=0.08),
        obj(sc, "lamp", box_mesh("lamp", 1.0, 1.0, 0.5), [black], (0, 0, 1.57), bevel=0.12),
    ]
    bel = frustum_mesh("bellows", 1.0 / 0.62)
    parts.append(obj(sc, "bellows", bel, [bellows], (0, 0, 0.32)))
    parts[-1].scale = (0.62, 0.62, 0.30)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.2, depth=0.32, location=(0, 0, 0.16), vertices=48)
    lens = bpy.context.object
    lens.data.materials.append(black)
    parts.append(lens)
    for o in parts:
        o.parent = head
    glass = mat_emit("lensglow", (1.0, 0.9, 0.75), 0.0)
    bpy.ops.mesh.primitive_circle_add(radius=0.14, fill_type="NGON", location=(0, 0, -0.002), vertices=48)
    lg = bpy.context.object
    lg.data.materials.append(glass)
    lg.parent = head
    beam = obj(sc, "beam", frustum_mesh("beam", 0.08), [mat_beam("beam")])
    beam.visible_shadow = False
    beam.visible_diffuse = False
    beam.visible_glossy = False
    beam.visible_transmission = False
    spot_d = bpy.data.lights.new("expo", "SPOT")
    spot_d.spot_size = math.radians(64)
    spot_d.spot_blend = 0.15
    spot_d.color = (1.0, 0.9, 0.75)
    spot_d.shadow_soft_size = 0.05
    spot = link(bpy.data.objects.new("expo", spot_d), sc)
    spot.parent = head

    # tongs: two bamboo strips joined at the hinge, rubber tips. Local: tips at origin, handle along +x
    bamboo = mat_plain("bamboo", (0.62, 0.45, 0.25), 0.45, coat=0.3)
    rubber = mat_plain("rubber", (0.05, 0.05, 0.05), 0.6)
    tongs = bpy.data.objects.new("tongs", None)
    link(tongs, sc)
    for side in (-1, 1):
        a = obj(sc, f"tong{side}", box_mesh("tg", 3.0, 0.12, 0.035), [bamboo], (1.5, 0.09 * side, 0.03), bevel=0.012)
        a.rotation_euler = (0, 0, -side * math.radians(2.2))
        a.parent = tongs
        bpy.ops.mesh.primitive_cylinder_add(radius=0.06, depth=0.07, location=(0.06, 0.03 * side, 0.0), vertices=24)
        tip = bpy.context.object
        tip.data.materials.append(rubber)
        tip.parent = tongs
    obj(sc, "hinge", box_mesh("hg", 0.25, 0.3, 0.12), [bamboo], (3.0, 0, -0.03), bevel=0.03).parent = tongs

    # brown glass bottles at the back (no labels), a thermometer-free counter
    amber = bpy.data.materials.new("amber")
    amber.use_nodes = True
    ab = amber.node_tree.nodes["Principled BSDF"]
    ab.inputs["Base Color"].default_value = (0.35, 0.12, 0.03, 1)
    ab.inputs["Transmission Weight"].default_value = 0.9
    ab.inputs["Roughness"].default_value = 0.05
    for k, (x, y, r, h) in enumerate(((-4.2, 5.2, 0.55, 2.4), (-3.0, 5.8, 0.45, 2.0), (3.6, 5.4, 0.5, 2.6),
                                      (4.8, 6.0, 0.42, 1.8))):
        bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=h, location=(x, y, h / 2), vertices=48)
        b = bpy.context.object
        b.data.materials.append(amber)
        sb = b.modifiers.new("bev", "BEVEL")
        sb.width = 0.12
        sb.segments = 4
        for p_ in b.data.polygons:
            p_.use_smooth = True
        bpy.ops.mesh.primitive_cylinder_add(radius=r * 0.45, depth=0.35, location=(x, y, h + 0.17), vertices=32)
        bpy.context.object.data.materials.append(black)

    # safelight lamp at the back (housing + glowing panel) and its light
    safe_mat = mat_emit("safe_panel", SAFE, 9.0)
    obj(sc, "safe_box", box_mesh("sb", 1.5, 0.5, 1.1), [black], (1.6, 6.8, 5.6), bevel=0.06)
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(1.6, 6.54, 6.15), rotation=(math.radians(90), 0, 0))
    panel = bpy.context.object
    panel.scale = (1.3, 0.9, 1)
    panel.data.materials.append(safe_mat)

    def area(name, loc, aim, size, color, energy, shape="DISK"):
        ld = bpy.data.lights.new(name, "AREA")
        ld.size = size
        ld.color = color
        ld.energy = energy
        ld.shape = shape
        o = link(bpy.data.objects.new(name, ld), sc)
        o.location = loc
        d = Vector(aim) - Vector(loc)
        o.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        return o
    lights = {
        "key": (area("key", (-3.0, -4.0, 9.0), (0, 0, 0), 5.0, SAFE, 2600), 2600),
        "back": (area("back", (1.6, 6.3, 6.15), (0, 0, 0.3), 1.4, SAFE, 1500, "RECTANGLE"), 1500),
        "fill": (area("fill", (5.0, -3.0, 2.0), (0, 0, 0.5), 3.0, (1.0, 0.25, 0.12), 120), 120),
        "linekey": (area("linekey", (-6.0, -12.0, 20.0), (0, LINE_Y, LINE_Z - 2), 8.0, SAFE, 9000), 9000),
        "linerim": (area("linerim", (6.0, 10.0, 16.0), (0, LINE_Y, LINE_Z - 2), 6.0, SAFE, 2500), 2500),
    }

    # drying line (catenary) with wooden clips
    cu = bpy.data.curves.new("line", "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = 0.022
    cu.bevel_resolution = 3
    sp = cu.splines.new("POLY")
    xs = np.linspace(-LINE_HALF, LINE_HALF, 81)
    sp.points.add(len(xs) - 1)
    for p_, x in zip(sp.points, xs):
        p_.co = (x, LINE_Y, line_z(x), 1)
    lo = link(bpy.data.objects.new("line", cu), sc)
    lo.data.materials.append(mat_plain("cord", (0.75, 0.72, 0.66), 0.7))
    wood = mat_plain("wood", (0.66, 0.48, 0.28), 0.5)
    clips = []
    cm = box_mesh("clip", 0.075, 0.045, 0.36, -0.24)
    for j in range(11):
        for side in (-1, 1):
            x = LX[j] + side * (P[j] / 2 - 0.16)
            c = bpy.data.objects.new(f"clip{j}{side}", None)
            link(c, sc)
            c.location = (x, LINE_Y, line_z(x))
            for s2 in (-1, 1):
                a = obj(sc, f"clipw{j}{side}{s2}", cm, [wood], (0, 0.03 * s2, 0), bevel=0.012)
                a.parent = c
            clips.append({"o": c, "j": j, "x": x})

    # glints / bokeh (additive camera-facing discs), dust in the light, a soft glow behind the line
    bpy.ops.mesh.primitive_plane_add(size=2)
    disc = bpy.context.object.data
    bpy.data.objects.remove(bpy.context.object, do_unlink=True)
    disc_b = disc.copy()
    disc_b.materials.append(mat_glow("bokeh", 0.72, 1.0))
    disc_d = disc.copy()
    disc_d.materials.append(mat_glow("dust", 0.0, 1.0, gauss=True))
    disc_h = disc.copy()
    disc_h.materials.append(mat_glow("halo", 0.0, 1.0, gauss=True))

    def orb(name, me):
        o = link(bpy.data.objects.new(name, me), sc)
        o.visible_shadow = False
        o.visible_diffuse = False
        o.visible_glossy = False
        o.visible_transmission = False
        return o
    halo = orb("halo", disc_h)
    halo.location = (0.0, 14.0, LINE_Z - 1.0)
    halo.rotation_euler = (math.radians(90), 0, 0)
    halo.scale = (26, 12, 1)
    bokeh = []
    for k in range(40):                                  # far behind the line (seen in D)
        o = orb(f"bk{k}", disc_b)
        bokeh.append({"o": o, "p": (rnd.uniform(-24, 24), rnd.uniform(16, 26), rnd.uniform(2, 24)),
                      "r": rnd.uniform(0.35, 0.9), "ph": rnd.uniform(0, 6.28), "w": rnd.uniform(0.3, 1.0),
                      "k": rnd.uniform(0.3, 1.0), "warm": rnd.random() < 0.4})
    for k in range(36):                                  # glints on the wet table around the tray (A..C)
        while True:
            x, y = rnd.uniform(-9, 9), rnd.uniform(-6, 6)
            if max(abs(x), abs(y)) > 3.0:
                break
        o = orb(f"gl{k}", disc_b)
        bokeh.append({"o": o, "p": (x, y, 0.06), "r": rnd.uniform(0.04, 0.12), "ph": rnd.uniform(0, 6.28),
                      "w": rnd.uniform(0.3, 1.0), "k": rnd.uniform(0.3, 1.0), "warm": False, "table": True})
    dust = []
    for k in range(120):
        L = (1.0, 2.0, 4.0)[k % 3]
        o = orb(f"dust{k}", disc_d)
        dust.append({"o": o, "L": L, "p": (rnd.uniform(-2.2, 2.2) * L, rnd.uniform(-1.5, 2.5) * L, rnd.uniform(0.3, 2.0) * L),
                     "r": rnd.uniform(0.006, 0.014) * L ** 0.8, "ph": rnd.uniform(0, 6.28), "v": rnd.uniform(0.02, 0.06)})

    # drops (fall from the tongs tip into the tray)
    dm = bpy.data.materials.new("drop")
    dm.use_nodes = True
    dp = dm.node_tree.nodes["Principled BSDF"]
    dp.inputs["Transmission Weight"].default_value = 1.0
    dp.inputs["Roughness"].default_value = 0.0
    dp.inputs["IOR"].default_value = 1.33
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, segments=24, ring_count=12)
    drop = bpy.context.object
    drop.data.materials.append(dm)
    for p_ in drop.data.polygons:
        p_.use_smooth = True

    # camera
    cd = bpy.data.cameras.new("cam")
    cd.lens = LENS
    cd.sensor_width = 36
    cd.sensor_fit = "HORIZONTAL"
    cd.dof.use_dof = True
    cd.clip_end = 400
    cam = link(bpy.data.objects.new("cam", cd), sc)
    sc.camera = cam
    aim = link(bpy.data.objects.new("aim", None), sc)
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
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.006, 0.0025, 0.0025, 1)
    return {"prints": prints, "hangs": hangs, "head": head, "lensglow": glass, "beam": beam, "spot": spot,
            "tongs": tongs, "liquid": liquid, "lights": lights, "safe_mat": safe_mat, "clips": clips,
            "bokeh": bokeh, "dust": dust, "halo": halo, "drop": drop, "cam": cam, "aim": aim}


# ------------------------------------------------------------------ animation state
def lens_z(p):
    return SURF + LIFT * p


def head_side(t):
    """paper side the enlarger head is set for: it rises one notch an eighth before each landing (small overshoot)."""
    s = P[0]
    for j in range(1, 11):
        t0 = TL.T_LAND[j] - TL.EIGHTH
        if t >= t0:
            s += (P[j] - P[j - 1]) * back_out((t - t0) / TL.RISE, 1.6)
    return s


def flash(t):
    """exposure flash level: one on the first beat (the first print), one on each landing."""
    ts = [TL.T_DEV0] + TL.T_LAND[1:]
    f = 0.0
    for k, t0 in enumerate(ts):
        u = t - t0
        if -0.04 <= u < 0:
            f = max(f, (u + 0.04) / 0.04)
        elif u >= 0:
            f = max(f, math.exp(-u / 0.11))
    return f


def flash_side(t):
    j = 0
    for i in range(1, 11):
        if t >= TL.T_LAND[i] - 0.04:
            j = i
    return P[j]


CAM_TAU = 0.45


def s_display(t):
    s = P[0]
    for j in range(1, 11):
        if t > TL.T_LAND[j]:
            s += (P[j] - P[j - 1]) * (1 - math.exp(-(t - TL.T_LAND[j]) / CAM_TAU))
    return s


def pose_tray(t):
    """camera over the tray: (target, distance, azimuth, elevation, fstop, focus offset)."""
    s = s_display(t)
    if t < TL.T_A1:
        x = ease(t / TL.T_A1)
        fh, az, el = lerp(1.55, 2.05, x), lerp(-22, -8, x), lerp(56, 47, x)
    elif t < 13.5:
        x = (t - TL.T_A1) / (13.5 - TL.T_A1)
        fh, az, el = 2.05, lerp(-8, 9, ease(x)), 47
    else:
        x = ease((t - 13.5) / (TL.T_CRANE0 - 13.5))
        fh, az, el = lerp(2.05, 1.7, x), lerp(9, 5, x), lerp(47, 55, x)
    d = fh * s / (2 * TANV)
    tgt = (0.0, 0.05 * s, SURF + 0.40 * s)
    return tgt, d, az, el, 1.6 * s


def pose_line(t):
    d = LW * 1.10 / (2 * TANH)
    push = 1 - 0.04 * ease((t - TL.T_CRANE1) / (TL.T_FADE1 - TL.T_CRANE1))
    tgt = (0.0, LINE_Y, LINE_Z - 2.9)
    return tgt, d * push, lerp(-3, 2, ease((t - TL.T_CRANE0) / (TL.T_FADE1 - TL.T_CRANE0))), 3.0, 14.0


def camera_pose(t):
    if t < TL.T_CRANE0:
        return pose_tray(t)
    a, b = pose_tray(TL.T_CRANE0 - 1e-3), pose_line(t)
    x = ease((t - TL.T_CRANE0) / (TL.T_CRANE1 - TL.T_CRANE0))
    xa = ease(clamp((t - TL.T_CRANE0) / (TL.T_CRANE1 - TL.T_CRANE0) * 1.25))
    return (lerp3(a[0], b[0], x), lerp(a[1], b[1], xa), lerp(a[2], b[2], x), lerp(a[3], b[3], x),
            math.exp(lerp(math.log(a[4]), math.log(b[4]), x)))


# tongs poses: (tip xyz, hinge xyz)
T_REST = ((2.05, -1.55, 0.30), (4.9, -2.35, 0.62))
T_HOVER = ((0.72, -0.78, 0.62), (3.3, -2.1, 1.55))
T_TOUCH = ((0.50, -0.56, FLOOR + 0.04), (3.2, -1.7, 0.95))
T_OFF = ((4.2, -3.6, 1.6), (7.2, -4.6, 2.4))


def tongs_pose(t):
    if t < TL.T_TONG_IN0:
        return T_OFF
    if t < TL.T_TONG_IN1:
        x = ease((t - TL.T_TONG_IN0) / (TL.T_TONG_IN1 - TL.T_TONG_IN0))
        return lerp3(T_OFF[0], T_HOVER[0], x), lerp3(T_OFF[1], T_HOVER[1], x)
    if t < TL.T_NUDGE - 0.25:
        return T_HOVER
    if t < TL.T_NUDGE:
        x = ease((t - TL.T_NUDGE + 0.25) / 0.25) ** 1.5
        return lerp3(T_HOVER[0], T_TOUCH[0], x), lerp3(T_HOVER[1], T_TOUCH[1], x)
    if t < TL.T_NUDGE + 0.35:
        x = ease((t - TL.T_NUDGE) / 0.35)
        return lerp3(T_TOUCH[0], T_HOVER[0], x), lerp3(T_TOUCH[1], T_HOVER[1], x)
    if t < TL.T_TONG_OUT0:
        return T_HOVER
    x = ease((t - TL.T_TONG_OUT0) / (TL.T_TONG_OUT1 - TL.T_TONG_OUT0))
    return lerp3(T_HOVER[0], T_REST[0], x), lerp3(T_HOVER[1], T_REST[1], x)


def drops():
    """(t_impact, x, y, z_from): A from the hovering tongs; C from the tongs resting on the edge (falls inside)."""
    out = [(t, T_HOVER[0][0] + 0.03, T_HOVER[0][1], T_HOVER[0][2] - 0.07) for t in TL.T_DRIPS_A]
    out += [(t, T_REST[0][0] - 0.05, T_REST[0][1] + 0.03, T_REST[0][2] + 0.25) for t in TL.T_DRIPS_C]
    return out


DROPS = drops()
FALL = 0.22


def ripple_sources():
    """(t0, kind, x, y, amp, wavelength, side)."""
    src = []
    for t0, x, y, z in DROPS:
        src.append((t0, "pt", x, y, 0.010, 0.10, 0))
    src.append((TL.T_NUDGE, "pt", T_TOUCH[0][0], T_TOUCH[0][1], 0.012, 0.14, 0))
    src.append((TL.T_TONG_IN1 - 0.3, "pt", T_HOVER[0][0], T_HOVER[0][1], 0.0, 0.1, 0))
    for j in range(1, 11):
        src.append((TL.T_LAND[j] - 0.05, "sq", 0, 0, 0.011, 0.16, P[j]))
    return src


RIPPLES = ripple_sources()


def liquid_heights(t):
    h = 0.0012 * np.sin(2.1 * XX + 1.3 * t) * np.cos(1.7 * YY - 0.9 * t) + 0.0008 * np.sin(3.3 * (XX + YY) - 2.0 * t)
    if TL.T_STEP_C[43] - 0.25 <= t:                        # the tray is rocked in C (agitation): a slow tilt wave
        a = 0.006 * ease((t - 13.5) / 0.5)
        h = h + a * np.sin(1.25 * XX - 2 * math.pi * 1.0 * t)
    for t0, kind, x, y, amp, lam, side in RIPPLES:
        u = t - t0
        if u < 0 or u > 2.5 or amp == 0:
            continue
        if kind == "pt":
            d = np.sqrt((XX - x) ** 2 + (YY - y) ** 2)
        else:
            d = np.abs(np.maximum(np.abs(XX), np.abs(YY)) - side / 2)
        c = 0.9
        w = 0.06 + 0.35 * u
        r = d - c * u
        h = h + amp * math.exp(-u / 0.8) * np.cos(2 * math.pi * r / lam) * np.exp(-(r / w) ** 2) * (0.04 / (0.04 + 0.3 * u))
    return h


def nudge(t):
    """print 0 slides and turns a little when the tongs touch it."""
    x = ease((t - TL.T_NUDGE) / 0.5)
    return 0.07 * x, -0.05 * x, math.radians(-6) * x


def warm(t):
    return ease((t - TL.T_WARM0) / (TL.T_WARM1 - TL.T_WARM0))


# ------------------------------------------------------------------ per frame
def set_tex(m, name, img):
    tn = m.node_tree.nodes[name]
    if tn.image != img:
        tn.image = img


def apply(S, t):
    nt_ = lambda o: o.active_material.node_tree.nodes  # noqa: E731
    in_tray = t < TL.T_CRANE1 + 0.3
    jn = TL.tray_print(t)
    step = TL.tray_step(t)
    f = flash(t)
    # prints in the tray
    for j, o in enumerate(S["prints"]):
        vis = in_tray and j <= jn and (j >= jn - 1 or t < 0)
        o.hide_render = not vis
        if not vis:
            continue
        nd = nt_(o)
        k = min(max(step, TL.K[j]), TL.LAST[j])
        set_tex(o.active_material, "texG", tex(f"g_{j:02d}_{k:02d}.png"))
        z = FLOOR + 0.004 + 0.004 * j
        if j == 0:
            dx, dy, rz = nudge(t)
            o.location = (dx, dy, z)
            o.rotation_euler = (0, 0, rz)
            dev = ease((t - TL.T_DEV0) / (TL.T_DEV1 - TL.T_DEV0)) ** 1.3
        else:
            tl = TL.T_LAND[j]
            p = clamp((t - tl + TL.DROP) / TL.DROP)
            o.location = (0.02 * (1 - p), -0.03 * (1 - p), lerp(SURF + 0.55, z, p ** 1.7))
            o.rotation_euler = (math.radians(9) * (1 - p), math.radians(-5) * (1 - p), math.radians(7) * (1 - p) ** 1.5)
            dev = ease((t - tl - 0.02) / TL.DEV_B) ** 1.2
        nd["dev"].outputs[0].default_value = dev
        nd["flash"].outputs[0].default_value = (1.6 if j == jn else 0.0) * f
        nd["col"].outputs[0].default_value = 0.0
    S["liquid"].hide_render = not in_tray
    if in_tray:
        h = liquid_heights(t)
        me = S["liquid"].data
        co = np.stack([XX.ravel(), YY.ravel(), h.ravel()], 1).astype(np.float32)
        me.vertices.foreach_set("co", co.ravel())
        me.update()

    # enlarger head, exposure light
    hs = head_side(t)
    S["head"].location = (0, 0, lens_z(hs))
    fs = flash_side(t)
    beam = S["beam"]
    beam.hide_render = f < 0.01 or not in_tray
    beam.location = (0, 0, SURF + 0.003)
    beam.scale = (fs * 0.98, fs * 0.98, lens_z(hs) - SURF - 0.004)
    beam.color = (1, 1, 1, 0.55 * f)
    S["lensglow"].node_tree.nodes["em"].inputs["Strength"].default_value = 1.5 + 30.0 * f
    S["spot"].data.energy = 260.0 * fs * fs * f
    S["spot"].data.spot_size = 2 * math.atan(0.72 / LIFT)

    # tongs
    tip, hinge = tongs_pose(t)
    d = Vector(hinge) - Vector(tip)
    S["tongs"].location = tip
    q = d.to_track_quat("X", "Z")
    S["tongs"].rotation_euler = q.to_euler()
    # one visible drop at a time
    dr = S["drop"]
    dr.hide_render = True
    for t0, x, y, z0 in DROPS:
        u = (t - (t0 - FALL)) / FALL
        if 0 <= u < 1:
            dr.hide_render = False
            dr.location = (x, y, lerp(z0, SURF, u ** 2))
            dr.scale = (0.028, 0.028, 0.028 * (1 + 0.6 * u))
        elif -0.6 <= (t - (t0 - FALL)) < 0:                # the drop swells at the tip first
            g = ease(1 + (t - (t0 - FALL)) / 0.6)
            dr.hide_render = False
            dr.location = (x, y, z0 + 0.01)
            dr.scale = (0.028 * g, 0.028 * g, 0.03 * g)

    # drying line: each print falls into its clips on its eighth, then swings a little
    for j, o in enumerate(S["hangs"]):
        t0 = TL.T_HANG[j]
        u = (t - t0 + TL.HANG_DUR) / TL.HANG_DUR
        o.hide_render = u < 0
        if u < 0:
            continue
        x = LX[j]
        ztop = line_z(x) - 0.13
        p = clamp(u)
        o.location = (x, LINE_Y + 0.012, ztop + 1.4 * (1 - p ** 1.8))
        sw = 0.0
        if t >= t0:
            v = t - t0
            sw = math.radians(9) * math.exp(-v / 0.9) * math.sin(2 * math.pi * v / 1.1) / (1 + 0.15 * P[j])
        o.rotation_euler = (sw, 0, math.radians(3) * (1 - p) * (1 if j % 2 else -1))
        nd = nt_(o)
        nd["alpha"].outputs[0].default_value = ease(p / 0.45)
        nd["dev"].outputs[0].default_value = 1.0
        nd["col"].outputs[0].default_value = warm(t)
        nd["flash"].outputs[0].default_value = 0.0
    for c in S["clips"]:
        u = (t - TL.T_HANG[c["j"]]) / 0.2
        s = 1.0 - 0.12 * math.sin(math.pi * clamp(u)) if 0 <= u < 1 else 1.0
        c["o"].scale = (1, s, 1)

    # light: the scene wakes out of the dark; the safelight warms at the end
    w = warm(t)
    col = lerp3(SAFE, WARM, w)
    wake = 0.25 + 0.75 * ease(t / 1.5)
    for name, (o, e0) in S["lights"].items():
        o.data.color = col if name != "fill" else lerp3((1.0, 0.25, 0.12), (1.0, 0.7, 0.45), w)
        k = 1.0
        if name.startswith("line"):
            k = ease((t - TL.T_CRANE0) / 0.8) * (1 + 0.5 * w)
        o.data.energy = e0 * wake * k
    S["safe_mat"].node_tree.nodes["em"].inputs["Color"].default_value = (*col, 1)
    S["halo"].color = (*lerp3((0.30, 0.03, 0.02), (0.55, 0.26, 0.10), w), 0.5 * ease((t - TL.T_CRANE0) / 1.0))
    for b in S["bokeh"]:
        x, y, z = b["p"]
        b["o"].location = (x + 0.15 * math.sin(0.3 * t + b["ph"]), y, z + (0 if b.get("table") else 0.12 * math.sin(0.25 * t + 2 * b["ph"])))
        b["o"].scale = (b["r"],) * 3
        tw = 0.75 + 0.25 * math.sin(b["w"] * t * 2.0 + b["ph"])
        c0 = (1.0, 0.16, 0.06) if not b["warm"] else (1.0, 0.35, 0.12)
        cc = lerp3(c0, (1.0, 0.62, 0.30), w)
        k = b["k"] * tw * wake * (1.3 if b.get("table") else ease((t - TL.T_CRANE0) / 1.0))
        b["o"].color = (*cc, k)
    for m_ in S["dust"]:
        x, y, z = m_["p"]
        L = m_["L"]
        zz = (z + m_["v"] * L * t) % (2.0 * L)
        m_["o"].location = (x + 0.08 * L * math.sin(0.7 * t + m_["ph"]), y + 0.05 * L * math.cos(0.5 * t + m_["ph"]),
                            SURF + 0.2 + zz)
        m_["o"].scale = (m_["r"],) * 3
        m_["o"].color = (*lerp3((1.0, 0.3, 0.15), (1.0, 0.75, 0.5), w),
                         1.6 * (0.35 + 0.65 * (0.5 + 0.5 * math.sin(1.3 * t + m_["ph"]))) * wake * (1 - ease((t - TL.T_CRANE0) / 0.6)))

    # camera
    tgt, dist, az, el, fstop = camera_pose(t)
    a, e = math.radians(az), math.radians(el)
    cam, aim = S["cam"], S["aim"]
    aim.location = tgt
    cam.location = (tgt[0] + dist * math.sin(a) * math.cos(e), tgt[1] - dist * math.cos(a) * math.cos(e),
                    tgt[2] + dist * math.sin(e))
    if t < TL.T_CRANE0:
        fp = Vector((0, 0, FLOOR))                       # focus on the print
    else:
        fp = Vector((0, LINE_Y, LINE_Z - 2.5))
        x = ease((t - TL.T_CRANE0) / (TL.T_CRANE1 - TL.T_CRANE0))
        fp = Vector((0, 0, FLOOR)).lerp(fp, x)
    cam.data.dof.focus_distance = max(0.1, (Vector(cam.location) - fp).length)
    cam.data.dof.aperture_fstop = fstop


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
    cy.max_bounces = 10
    cy.transmission_bounces = 8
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
        sc.render.filepath = path + ".tmp.png"
        bpy.ops.render.render(write_still=True)
        os.replace(path + ".tmp.png", path)
        print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
