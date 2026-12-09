"""Stacking-cups teaser: Blender (bpy 4.5) scene + per-frame animation + render. No text on screen.

Run with the bpy venv (see CLAUDE.md):
  LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib /home/bchao/bulk/envs/bpy45/bin/python scene.py \
      --mode preview|final --times 0,6.2,12 | --frames 0:1230 [--stride 2] [--out DIR] [--device CPU|GPU]
Frames go to DIR/f_0000.png (stills: DIR/still_<mode>_<t>.png). Frames that exist are skipped.
"""
import argparse
import math
import os
import random
import sys

import bpy
import bmesh
from mathutils import Euler, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import timeline as TL  # noqa: E402

TEX = os.path.join(HERE, "data", "tex")
H = TL.H
NC = TL.NC
A_RIM = TL.A_RIM
LENS = 70.0
TANV = 18.0 * 9 / 16 / LENS          # tan(half vertical fov), 36 mm wide sensor, 16:9
SIZE0 = 1.0 / 0.37                    # frame height at the start (rig scale 1)


# ------------------------------------------------------------------ helpers
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def ease_out(x):
    x = clamp(x)
    return 1 - (1 - x) ** 3


def ease_in(x):
    x = clamp(x)
    return x * x


def lerp(a, b, x):
    return a + (b - a) * x


def squash(u, amp):
    """1 at rest; a damped squash after a landing (u = 0..1 over the squash time)."""
    if u < 0 or u >= 1:
        return 1.0
    return 1 - amp * math.sin(math.pi * u * 1.6) * (1 - u) ** 1.5


def hsv(h, s, v):
    import colorsys
    return colorsys.hsv_to_rgb(h, s, v)


PALETTE = [(232, 136, 204), (192, 128, 220), (150, 128, 226), (118, 146, 232), (104, 182, 232), (100, 204, 186),
           (124, 206, 132), (186, 220, 104), (244, 222, 104), (248, 192, 100), (246, 156, 104), (240, 122, 124)]


def body_rgb(k):
    """linear rgb of the cup colour (same list as make_textures.PALETTE)."""
    return tuple((c / 255) ** 2.2 for c in PALETTE[k])


# ------------------------------------------------------------------ geometry
NSEG = 160


def cup_mesh():
    """unit cup, upside down: rim at z = 0, closed top at z = 1; UV u = angle (front at 0.5), v = arc fraction."""
    me = bpy.data.meshes.new("cup")
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    prof = TL.profile(150)
    rows = []
    for f, r, z in prof[:-1]:
        ring = []
        for s in range(NSEG):
            phi = -math.pi + 2 * math.pi * s / NSEG
            ring.append(bm.verts.new((r * math.sin(phi), -r * math.cos(phi), z)))
        rows.append((f, ring))
    for k in range(len(rows) - 1):
        (fa, ra), (fb, rb) = rows[k], rows[k + 1]
        for s in range(NSEG):
            s2 = (s + 1) % NSEG
            face = bm.faces.new((ra[s], ra[s2], rb[s2], rb[s]))
            u0, u1 = s / NSEG, (s + 1) / NSEG
            for lp, (uu, vv) in zip(face.loops, ((u0, fa), (u1, fa), (u1, fb), (u0, fb))):
                lp[uv].uv = (uu, vv)
    f, ring = rows[-1]
    apex = bm.verts.new((0, 0, 1.0))
    for s in range(NSEG):
        s2 = (s + 1) % NSEG
        face = bm.faces.new((ring[s], ring[s2], apex))
        for lp, (uu, vv) in zip(face.loops, ((s / NSEG, f), ((s + 1) / NSEG, f), ((s + 0.5) / NSEG, 1.0))):
            lp[uv].uv = (uu, vv)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    # outward normals: the side normal must point away from the axis
    p = me.polygons[NSEG * 10]
    c = p.center
    if p.normal.x * c.x + p.normal.y * c.y < 0:
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
        bm.to_mesh(me)
        bm.free()
    return me


# ------------------------------------------------------------------ materials
def node(nt, kind, **kw):
    n = nt.nodes.new(kind)
    for k, v in kw.items():
        setattr(n, k, v)
    return n


def mat_plastic(name, img):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    t = node(nt, "ShaderNodeTexImage")
    t.image = img
    t.interpolation = "Cubic"
    nt.links.new(t.outputs["Color"], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.30
    p.inputs["Coat Weight"].default_value = 0.45
    p.inputs["Coat Roughness"].default_value = 0.10
    p.inputs["Specular IOR Level"].default_value = 0.45
    p.inputs["Subsurface Weight"].default_value = 0.0
    return m


def mat_plain(name, rgb, rough, coat=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*rgb, 1)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Coat Weight"].default_value = coat
    p.inputs["Coat Roughness"].default_value = 0.1
    return m


def mat_glow(name, edge0, edge1, gauss=False, stretch=None):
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


def mat_mat():
    """foam play mat: big pastel tiles (world fixed), soft seams, fine foam bump, fades to plain cream far away."""
    m = bpy.data.materials.new("playmat")
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    tc = node(nt, "ShaderNodeTexCoord")
    T = 9.0
    sc = node(nt, "ShaderNodeVectorMath", operation="SCALE")
    sc.inputs["Scale"].default_value = 1.0 / T
    nt.links.new(tc.outputs["Object"], sc.inputs[0])
    fl = node(nt, "ShaderNodeVectorMath", operation="FLOOR")
    nt.links.new(sc.outputs[0], fl.inputs[0])
    wn = node(nt, "ShaderNodeTexWhiteNoise", noise_dimensions="3D")
    nt.links.new(fl.outputs[0], wn.inputs["Vector"])
    ramp = node(nt, "ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.interpolation = "CONSTANT"
    cols = [(0.86, 0.74, 0.60), (0.70, 0.80, 0.66), (0.90, 0.68, 0.62), (0.72, 0.76, 0.86), (0.90, 0.80, 0.56)]
    cr.elements[0].position = 0.0
    cr.elements[0].color = (*[c ** 2.2 for c in cols[0]], 1)
    cr.elements[1].position = 0.2
    cr.elements[1].color = (*[c ** 2.2 for c in cols[1]], 1)
    for i, c in enumerate(cols[2:]):
        e = cr.elements.new(0.4 + 0.2 * i)
        e.color = (*[v ** 2.2 for v in c], 1)
    nt.links.new(wn.outputs["Value"], ramp.inputs["Fac"])
    # seams: distance to the tile edge
    fr = node(nt, "ShaderNodeVectorMath", operation="FRACTION")
    nt.links.new(sc.outputs[0], fr.inputs[0])
    sep = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(fr.outputs[0], sep.inputs[0])

    def edge(o):
        a = node(nt, "ShaderNodeMath", operation="SUBTRACT")
        a.inputs[1].default_value = 0.5
        nt.links.new(sep.outputs[o], a.inputs[0])
        b = node(nt, "ShaderNodeMath", operation="ABSOLUTE")
        nt.links.new(a.outputs[0], b.inputs[0])
        return b
    ex, ey = edge("X"), edge("Y")
    mx = node(nt, "ShaderNodeMath", operation="MAXIMUM")
    nt.links.new(ex.outputs[0], mx.inputs[0])
    nt.links.new(ey.outputs[0], mx.inputs[1])
    sm = node(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    sm.inputs["From Min"].default_value = 0.488
    sm.inputs["From Max"].default_value = 0.498
    sm.inputs["To Min"].default_value = 1.0
    sm.inputs["To Max"].default_value = 0.72
    nt.links.new(mx.outputs[0], sm.inputs["Value"])
    mulc = node(nt, "ShaderNodeVectorMath", operation="SCALE")
    nt.links.new(ramp.outputs["Color"], mulc.inputs[0])
    nt.links.new(sm.outputs["Result"], mulc.inputs["Scale"])
    # far fade to plain cream
    sep2 = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep2.inputs[0])
    cxy = node(nt, "ShaderNodeCombineXYZ")
    nt.links.new(sep2.outputs["X"], cxy.inputs["X"])
    nt.links.new(sep2.outputs["Y"], cxy.inputs["Y"])
    ln = node(nt, "ShaderNodeVectorMath", operation="LENGTH")
    nt.links.new(cxy.outputs[0], ln.inputs[0])
    fd = node(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    fd.inputs["From Min"].default_value = 60.0
    fd.inputs["From Max"].default_value = 260.0
    nt.links.new(ln.outputs["Value"], fd.inputs["Value"])
    mix = node(nt, "ShaderNodeMix", data_type="RGBA")
    nt.links.new(fd.outputs["Result"], mix.inputs["Factor"])
    nt.links.new(mulc.outputs[0], mix.inputs[6])
    mix.inputs[7].default_value = (0.74 ** 2.2, 0.64 ** 2.2, 0.54 ** 2.2, 1)
    nt.links.new(mix.outputs[2], p.inputs["Base Color"])
    # foam bump
    nz = node(nt, "ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 9.0
    nz.inputs["Detail"].default_value = 6.0
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    bp = node(nt, "ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.08
    bp.inputs["Distance"].default_value = 0.02
    nt.links.new(nz.outputs["Fac"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], p.inputs["Normal"])
    p.inputs["Roughness"].default_value = 0.78
    p.inputs["Sheen Weight"].default_value = 0.3
    return m


def mat_wall():
    """emissive back wall: warm cream, brighter towards the top left (the window side)."""
    m = bpy.data.materials.new("wall")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    out = nt.nodes["Material Output"]
    tc = node(nt, "ShaderNodeTexCoord")
    sep = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    add = node(nt, "ShaderNodeMath", operation="ADD")
    nt.links.new(sep.outputs["Y"], add.inputs[0])
    inv = node(nt, "ShaderNodeMath", operation="SUBTRACT")
    inv.inputs[0].default_value = 1.0
    nt.links.new(sep.outputs["X"], inv.inputs[1])
    nt.links.new(inv.outputs[0], add.inputs[1])
    mul = node(nt, "ShaderNodeMath", operation="MULTIPLY")
    mul.inputs[1].default_value = 0.5
    nt.links.new(add.outputs[0], mul.inputs[0])
    ramp = node(nt, "ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (0.50, 0.34, 0.24, 1)
    ramp.color_ramp.elements[1].position = 0.85
    ramp.color_ramp.elements[1].color = (1.0, 0.82, 0.58, 1)
    nt.links.new(mul.outputs[0], ramp.inputs["Fac"])
    em = node(nt, "ShaderNodeEmission")
    em.name = "em"
    em.inputs["Strength"].default_value = 0.55
    nt.links.new(ramp.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    return m


# ------------------------------------------------------------------ scene
IMG = {}


def tex(name):
    if name not in IMG:
        p = os.path.join(TEX, name)
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        IMG[name] = bpy.data.images.load(p, check_existing=True)
    return IMG[name]


def first_tex(k):
    return "c00_n0.png" if k == 0 else f"c{k:02d}_s{TL.BORN[k]:02d}.png"


def build():
    sc = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    me = cup_mesh()
    cups = []
    for k in range(NC):
        mo = mat_plastic(f"plastic{k}", tex(first_tex(k)))
        rgb = body_rgb(k)
        mi = mat_plain(f"inner{k}", tuple(0.72 * c for c in rgb), 0.45, coat=0.2)
        o = bpy.data.objects.new(f"cup{k}", me)
        sc.collection.objects.link(o)
        if len(me.materials) == 0:
            me.materials.append(mo)
            me.materials.append(mi)
        o.material_slots[0].link = "OBJECT"
        o.material_slots[0].material = mo
        o.material_slots[1].link = "OBJECT"
        o.material_slots[1].material = mi
        sol = o.modifiers.new("solid", "SOLIDIFY")
        sol.thickness = TL.WALL
        sol.offset = -1
        sol.use_rim = True
        sol.material_offset = 1
        sol.material_offset_rim = 1
        cups.append({"o": o, "mat": mo})

    # play mat (world fixed)
    bpy.ops.mesh.primitive_plane_add(size=3000, location=(0, 0, 0))
    floor = bpy.context.object
    floor.data.materials.append(mat_mat())

    rig = bpy.data.objects.new("rig", None)
    sc.collection.objects.link(rig)

    def child(o):
        o.parent = rig
        return o

    # back wall (rig): far behind the subject, emissive, so the frame never shows an edge
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 0, 0))
    wall = child(bpy.context.object)
    wall.location = (0, 75.0, 20.0)
    wall.rotation_euler = (math.radians(90), 0, 0)
    wall.scale = (420, 160, 1)
    wall.data.materials.append(mat_wall())
    wall.visible_shadow = False

    # lights. The sun is world fixed (soft morning sun from the front left); the rim and fill scale with the rig.
    sd = bpy.data.lights.new("sun", "SUN")
    sd.energy = 7.0
    sd.angle = math.radians(7)
    sd.color = (1.0, 0.82, 0.62)
    sun = bpy.data.objects.new("sun", sd)
    sc.collection.objects.link(sun)
    sun.rotation_euler = Euler((math.radians(-58), 0, math.radians(68)), "XYZ")

    def area(name, loc, size, color, energy):
        ld = bpy.data.lights.new(name, "AREA")
        ld.size = size
        ld.color = color
        ld.energy = energy
        ld.shape = "DISK"
        o = child(bpy.data.objects.new(name, ld))
        sc.collection.objects.link(o)
        o.location = loc
        d = -Vector(loc) + Vector((0, 0, 0.5))
        o.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        return o
    lights = {
        "rim": (area("rim", (3.0, 3.4, 2.6), 2.0, (1.0, 0.80, 0.62), 220), 220),
        "rim2": (area("rim2", (-3.2, 3.0, 1.8), 1.6, (0.85, 0.80, 1.0), 90), 90),
        "fill": (area("fill", (2.4, -4.2, 1.6), 3.5, (1.0, 0.94, 0.88), 160), 160),
        "key2": (area("key2", (-3.0, -3.6, 2.8), 2.5, (1.0, 0.90, 0.80), 90), 90),
    }

    # toy blocks and balls in the background (rig), soft and out of focus
    rnd = random.Random(5)
    blocks = []
    pal = [(0.97, 0.78, 0.74), (0.78, 0.90, 0.82), (0.80, 0.86, 0.97), (0.98, 0.91, 0.70), (0.90, 0.80, 0.95)]
    spots = [(-5.2, 9.0, 1.1, 20), (-3.6, 11.5, 0.8, -15), (-4.6, 10.8, 0.75, 35), (5.4, 13.0, 1.0, 12),
             (6.8, 10.5, 0.7, -30), (3.9, 17.0, 1.3, 8), (-8.5, 18.0, 1.4, -10), (9.5, 19.0, 1.1, 25)]
    for i, (x, y, s, rz) in enumerate(spots):
        bpy.ops.mesh.primitive_cube_add(size=1)
        b = child(bpy.context.object)
        b.location = (x, y, s / 2)
        b.scale = (s, s, s)
        b.rotation_euler = (0, 0, math.radians(rz))
        bv = b.modifiers.new("bevel", "BEVEL")
        bv.width = 0.12
        bv.segments = 4
        b.data.polygons.foreach_set("use_smooth", [True] * len(b.data.polygons))
        b.data.materials.append(mat_plain(f"block{i}", tuple(c ** 2.2 for c in pal[i % len(pal)]), 0.5, 0.2))
        blocks.append(b)
    # stacked block on the left pile
    bpy.ops.mesh.primitive_cube_add(size=1)
    b = child(bpy.context.object)
    b.location = (-4.9, 9.4, 1.1 + 0.4)
    b.scale = (0.8, 0.8, 0.8)
    b.rotation_euler = (0, 0, math.radians(-8))
    bv = b.modifiers.new("bevel", "BEVEL")
    bv.width = 0.1
    bv.segments = 4
    b.data.materials.append(mat_plain("block_top", tuple(c ** 2.2 for c in pal[2]), 0.5, 0.2))
    for i, (x, y, r) in enumerate(((2.8, 8.0, 0.45), (-7.0, 14.0, 0.9), (7.8, 15.5, 0.8))):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=1, segments=48, ring_count=24)
        s = child(bpy.context.object)
        s.location = (x, y, r)
        s.scale = (r, r, r)
        s.data.polygons.foreach_set("use_smooth", [True] * len(s.data.polygons))
        s.data.materials.append(mat_plain(f"ball{i}", tuple(c ** 2.2 for c in pal[(i + 3) % 5]), 0.3, 0.5))

    # bokeh sparkles, dust, light shafts (emission = object colour)
    bpy.ops.mesh.primitive_plane_add(size=2)
    disc = bpy.context.object.data
    bpy.data.objects.remove(bpy.context.object, do_unlink=True)
    disc_b = disc.copy()
    disc_b.materials.append(mat_glow("bokeh", 0.72, 1.0))
    disc_d = disc.copy()
    disc_d.materials.append(mat_glow("dust", 0.0, 1.0, gauss=True))
    disc_h = disc.copy()
    disc_h.materials.append(mat_glow("halo", 0.0, 1.0, gauss=True))

    def orb(name, me_, parent=True):
        o = bpy.data.objects.new(name, me_)
        sc.collection.objects.link(o)
        if parent:
            o.parent = rig
        o.visible_shadow = False
        o.visible_diffuse = False
        o.visible_glossy = False
        return o
    halos = []
    for name, loc, scl, col in (("halo", (-6.0, 40.0, 10.0), (26, 16, 1), (1.0, 0.86, 0.62, 0.9)),
                                ("halo2", (2.0, 30.0, 2.5), (14, 5, 1), (1.0, 0.72, 0.52, 0.35))):
        o = orb(name, disc_h)
        o.location = loc
        o.rotation_euler = (math.radians(90), 0, 0)
        o.scale = scl
        o.color = col
        halos.append((o, col[3]))
    o = orb("haze", disc_h)                                     # soft warm strip that hides the floor-wall line
    o.location = (0.0, 70.0, 0.0)
    o.rotation_euler = (math.radians(90), 0, 0)
    o.scale = (300, 20, 1)
    o.color = (1.0, 0.84, 0.68, 0.30)
    halos.append((o, 0.30))
    shafts = []
    for k in range(3):
        o = orb(f"shaft{k}", disc_h)
        o.location = (-4.0 + 2.6 * k, 12.0 + 2 * k, 4.0)
        o.rotation_euler = (math.radians(90), math.radians(-34), 0)
        o.scale = (0.9 + 0.4 * k, 9.0, 1)
        shafts.append((o, 0.10 - 0.025 * k))
    bokeh = []
    for k in range(26):
        o = orb(f"bokeh{k}", disc_b)
        bokeh.append({"o": o, "p": (rnd.uniform(-8.0, 8.0), rnd.uniform(9.0, 16.0), rnd.uniform(1.5, 6.5)),
                      "r": rnd.uniform(0.18, 0.5), "ph": rnd.uniform(0, 6.28), "w": rnd.uniform(0.3, 1.0),
                      "c": rnd.choice([(1.0, 0.92, 0.75), (1.0, 0.84, 0.62), (0.95, 0.90, 1.0), (1.0, 0.80, 0.78)]),
                      "k": rnd.uniform(0.15, 0.45)})
    dust = []
    for k in range(140):
        L = (1.0, 3.0, 8.0)[k % 3]
        cx = TL.XN if L < 2 else (TL.XN * 0.6 if L < 5 else 1.0)
        o = orb(f"dust{k}", disc_d, parent=False)
        dust.append({"o": o, "L": L, "p": (cx + rnd.uniform(-2.6, 2.6) * L, rnd.uniform(-1.0, 3.0) * L,
                                            rnd.uniform(0.0, 2.6) * L),
                     "r": rnd.uniform(0.008, 0.018) * L ** 0.85, "ph": rnd.uniform(0, 6.28), "v": rnd.uniform(0.02, 0.06)})

    # camera
    cd = bpy.data.cameras.new("cam")
    cd.lens = LENS
    cd.sensor_width = 36
    cd.sensor_fit = "HORIZONTAL"
    cd.dof.use_dof = True
    cd.clip_end = 6000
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
        cr = b["o"].constraints.new("COPY_ROTATION")
        cr.target = cam

    w = sc.world or bpy.data.worlds.new("world")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.82, 0.68, 0.55, 1)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.22
    return {"cups": cups, "rig": rig, "lights": lights, "bokeh": bokeh, "dust": dust, "halos": halos,
            "shafts": shafts, "cam": cam, "aim": aim, "floor": floor, "sun": sun}


# ------------------------------------------------------------------ animation state
def pose(base, rot, pivot):
    """object location for a cup whose base point is `base` after rotating by euler `rot` about local `pivot`."""
    R = Euler(rot, "XYZ").to_matrix()
    pv = Vector(pivot)
    return tuple(Vector(base) + pv - R @ pv), rot


def rock(t):
    """(tilt about y, pivot side) of the small cup in A: it tips onto its rim edge and back on every other beat."""
    for i, t0 in enumerate(TL.T_ROCK):
        u = (t - t0) / 0.5
        if 0 <= u < 1:
            s = 1 if i % 2 == 0 else -1
            return s * math.radians(9) * math.sin(math.pi * u) * (1 - 0.35 * u), s
    return 0.0, 1


# flight of each incoming cup in B and the camera framing in B (from a random search in scratch/search.py: no part
# passes through the old cup, as much of the flip in frame as possible)
FL_PF, FL_X0, FL_Z0, FL_TOP, FL_BUMP, FL_QX, FL_QTH = 0.626, 1.931, 0.293, 0.109, 0.336, 0.811, 0.731
CAM_ZB, CAM_FB = 0.90, 0.366


def cup_states(t):
    """per cup: None (hidden) or dict(loc, rot, sx, sz, tex)."""
    st = [None] * NC
    XN = TL.XN

    def put(k, x, z, rot=(0.0, 0.0, 0.0), pivot=(0.0, 0.0, 0.0), sq=1.0, y=0.0):
        loc, r = pose((x, y, z), rot, (pivot[0] * H[k], pivot[1] * H[k], pivot[2] * H[k]))
        st[k] = {"loc": loc, "rot": r, "sx": H[k] * (2 - sq) ** 0.5, "sz": H[k] * sq}

    if t < TL.T_D0:
        n = TL.landed(t)
        # the outer cup
        if n == 0:
            th, s = rock(t)
            put(0, XN, 0.0, (0.0, th, 0.0), (s * A_RIM, 0.0, 0.0))
        else:
            sq = squash((t - TL.T_LAND[n - 1]) / 0.42, 0.10)
            rz = 0.0
            if n == 11 and TL.T_SP0 <= t < TL.T_SP1:
                u = (t - TL.T_SP0) / (TL.T_SP1 - TL.T_SP0)
                rz = 2 * math.pi * ease(u)
                put(n, XN, 0.22 * H[n] * math.sin(math.pi * u) ** 1.2, (0.0, 0.0, rz))
                st[n]["sq"] = 1.0
            else:
                put(n, XN, 0.0, sq=sq)
            u2 = (t - TL.T_SP1) / 0.4                         # landing after the spin hop
            if n == 11 and 0 <= u2 < 1:
                put(n, XN, 0.0, sq=squash(u2, 0.06))
        # the incoming cup
        for j in range(11):
            if TL.T_GROW[j] <= t < TL.T_LAND[j]:
                k = j + 1
                p = (t - TL.T_GROW[j]) / TL.G_DUR
                s = 1 if j % 2 == 0 else -1
                hk, hj = H[k], H[j]
                ztop = hj + FL_TOP * hk
                pf = FL_PF
                if p <= pf:
                    q = p / pf
                    x = XN + s * FL_X0 * hk * (1 - ease(q / FL_QX))
                    z = lerp(FL_Z0 * hk, ztop, ease(q)) + FL_BUMP * hk * math.sin(math.pi * q)
                    th = s * math.pi * (1 - ease(q / FL_QTH))
                else:
                    q2 = (p - pf) / (1 - pf)
                    x, z, th = XN, ztop * (1 - q2 * q2), 0.0
                put(k, x, z, (0.0, th, 0.0), (0.0, 0.0, 0.5))
    else:
        # D: the tower. Squash values first, then stack the landed cups bottom to top.
        sq = [1.0] * NC
        wave = [1.0] * NC
        for k in range(NC):
            tl = TL.T_TOP[k]
            sq[k] = squash((t - tl) / 0.42, 0.09 if k < 11 else 0.06)
            u = (t - TL.T_STRUM - 0.04 * (11 - k)) / 0.45
            wave[k] = squash(u, 0.07)
        # sway of the whole tower about the base rim edge
        th = 0.0
        if TL.T_SWAY0 <= t < TL.T_SWAY1:
            u = (t - TL.T_SWAY0) / (TL.T_SWAY1 - TL.T_SWAY0)
            th = math.radians(2.4) * math.sin(2 * math.pi * u) * (1 - u) ** 1.3
        piv = Vector((A_RIM * H[11] * (1 if th >= 0 else -1), 0.0, 0.0))
        Rs = Euler((0.0, th, 0.0), "XYZ").to_matrix()
        zc = 0.0
        landed = [k for k in range(NC) if t >= TL.T_TOP[k]]
        for k in sorted(landed, reverse=True):              # 11 first (bottom)
            s_ = sq[k] * wave[k]
            if k < 11:
                zc += TL.rest_height(k) * (sq[k + 1] * wave[k + 1])
            hop = 0.0
            if k == 0:
                u = (t - TL.T_STRUM) / 0.5
                if 0 <= u < 1:
                    hop = 0.55 * H[0] * math.sin(math.pi * u)
            b = piv + Rs @ (Vector((0.0, 0.0, zc + hop)) - piv)
            st[k] = {"loc": tuple(b), "rot": (0.0, th, 0.0), "sx": H[k] * (2 - s_) ** 0.5, "sz": H[k] * s_}
        # cup 11 hops from the nest to the tower spot
        if t < TL.T_BASE:
            p = (t - TL.T_D0) / (TL.T_BASE - TL.T_D0)
            c = H[10] + 0.22
            x = lerp(XN, 0.0, ease((p - 0.35) / 0.45))
            z = c * ease_out(p / 0.45) if p < 0.8 else c * (1 - ((p - 0.8) / 0.2) ** 2)
            put(11, x, z, (0.0, -math.radians(8) * math.sin(math.pi * clamp((p - 0.2) / 0.7)), 0.0), (0, 0, 0.5))
        # flights and the nest
        for k in range(11):
            tl = TL.T_LIFT[k]
            if t >= TL.T_TOP[k]:
                continue
            if t < tl:
                revealed = t >= (TL.T_D0 if k == 10 else TL.T_LIFT[k + 1])
                if revealed:
                    put(k, XN, 0.0)
                continue
            p = (t - tl) / TL.FLY
            z1 = TL.TZ[k]
            c = 0.35 * H[k] + 0.25
            x = lerp(XN, 0.0, ease((p - 0.22) / 0.5))
            if p < 0.8:
                z = (z1 + c) * ease_out(p / 0.7)
            else:
                z = z1 + c * (1 - ((p - 0.8) / 0.2) ** 2)
            spin = 2 * math.pi * ease((p - 0.05) / 0.8) * (1 if k % 2 else -1)
            tilt = -math.radians(10) * math.sin(math.pi * clamp((p - 0.3) / 0.6))
            put(k, x, z, (0.0, tilt, spin), (0.0, 0.0, 0.5))
    # textures
    for k in range(NC):
        if st[k] is None:
            continue
        if k == 0:
            if t < 1.4:
                m = TL.noise_mix0(t)
                i = min(4, int(round((m - 0.30) / 0.14)))
                st[k]["tex"] = f"c00_n{i}.png" if m < 0.93 else "c00_s00.png"
            elif t < TL.T_A1:
                s = TL.sticker_step0(t)
                if TL.T_BLINK_A <= t < TL.T_BLINK_A + 0.15:
                    st[k]["tex"] = f"c00_s{TL.sticker_step0(TL.T_BLINK_A + 0.05):02d}_blink.png"
                else:
                    st[k]["tex"] = f"c00_s{s:02d}.png"
            elif TL.T_STRUM <= t < TL.T_STRUM + 0.55:
                st[k]["tex"] = "c00_s19_wink.png"
            else:
                st[k]["tex"] = "c00_s19.png"
        elif k == 11:
            if t < TL.T_SWAP:
                st[k]["tex"] = "c11_s46.png"
            elif TL.T_BLINK_C <= t < TL.T_BLINK_C + 0.15:
                st[k]["tex"] = "c11_final_blink.png"
            else:
                st[k]["tex"] = "c11_final.png"
        else:
            st[k]["tex"] = f"c{k:02d}_s{TL.BORN[k]:02d}.png"
    return st


CAM_TAU = 0.45


def h_display(t):
    """cup height the camera frames in A..C: it follows each growth with a lag."""
    h = H[0]
    for j in range(11):
        if t > TL.T_LAND[j]:
            h += (H[j + 1] - H[j]) * (1 - math.exp(-(t - TL.T_LAND[j]) / CAM_TAU))
    return h


FH_END = TL.TOWER_H * 1.15


def camera_pose(t):
    """(target xyz, frame height, azimuth deg, elevation deg)."""
    def abc(tt):
        h = h_display(tt)
        if tt < 6.0:
            x = ease(tt / 6.0)
            f, az, el = lerp(0.37, CAM_FB, x), lerp(-15, -6, x), lerp(8.0, 6.5, x)
        elif tt < TL.T_LAND[-1]:
            x = (tt - 6.0) / (TL.T_LAND[-1] - 6.0)
            f, az, el = lerp(CAM_FB, CAM_FB + 0.02, x), lerp(-6, 6, ease(x)), 6.5
        else:
            x = ease((tt - TL.T_LAND[-1]) / (TL.T_D0 - TL.T_LAND[-1]))
            f, az, el = lerp(CAM_FB + 0.02, 0.54, x), lerp(6, 2, x), lerp(6.5, 6.0, x)
        fh = h / f
        zt = lerp(0.47, CAM_ZB, ease((tt - 5.0) / 1.0)) - 0.20 * ease((tt - TL.T_LAND[-1]) / 1.5)
        return (TL.XN, 0.0, zt * h), fh, az, el

    if t < TL.T_D0 - 0.3:
        return abc(t)
    (tx0, ty0, tz0), fh0, az0, el0 = abc(TL.T_D0 - 0.3)
    x = ease((t - TL.T_D0 + 0.3) / 2.0)
    push = 1 - 0.025 * ease((t - 15.4) / (TL.DUR - 15.4))
    tgt = (lerp(tx0, 1.4, x), 0.0, lerp(tz0, 0.50 * TL.TOWER_H + 0.1, x))
    return tgt, lerp(fh0, FH_END, x) * push, lerp(az0, -7.0, x), lerp(el0, 5.0, x)


# ------------------------------------------------------------------ per frame
def apply(S, t):
    st = cup_states(t)
    for k, c in enumerate(S["cups"]):
        o = c["o"]
        s = st[k]
        o.hide_render = s is None
        o.hide_viewport = s is None
        if s is None:
            continue
        o.location = s["loc"]
        o.rotation_euler = s["rot"]
        o.scale = (s["sx"], s["sx"], s["sz"])
        im = tex(s["tex"])
        tn = [n for n in c["mat"].node_tree.nodes if n.type == "TEX_IMAGE"][0]
        if tn.image != im:
            tn.image = im

    tgt, fh, az, el = camera_pose(t)
    d = fh / (2 * TANV)
    size = fh / SIZE0
    a, e = math.radians(az), math.radians(el)
    cam, aim = S["cam"], S["aim"]
    aim.location = tgt
    cam.location = (tgt[0] + d * math.sin(a) * math.cos(e), tgt[1] - d * math.cos(a) * math.cos(e),
                    tgt[2] + d * math.sin(e))
    # focus on the front of the subject; aperture opens less as the scene grows (macro feel at the start)
    cam.data.dof.focus_distance = max(0.1, d - 0.75 * fh * 0.37)
    cam.data.dof.aperture_fstop = 0.7 * size ** 0.35
    rig = S["rig"]
    rig.location = (tgt[0], tgt[1], 0.0)
    rig.rotation_euler = (0, 0, a)
    rig.scale = (size, size, size)
    light_in = 0.6 + 0.4 * ease(t / 1.6)
    glow_in = 0.5 + 0.5 * ease((t - 0.1) / 2.0)
    for name, (o, e0) in S["lights"].items():
        o.data.energy = e0 * size * size * light_in
    S["sun"].data.energy = 7.0 * light_in
    for o, k in S["halos"]:
        o.color = (*o.color[:3], k * glow_in)
    for o, k in S["shafts"]:
        o.color = (1.0, 0.88, 0.66, k * glow_in * (0.8 + 0.2 * math.sin(0.6 * t)))
    for b in S["bokeh"]:
        x, y, z = b["p"]
        b["o"].location = (x + 0.15 * math.sin(0.3 * t + b["ph"]), y, z + 0.12 * math.sin(0.25 * t + 2 * b["ph"]))
        b["o"].scale = (b["r"],) * 3
        tw = 0.75 + 0.25 * math.sin(b["w"] * t * 2.0 + b["ph"])
        b["o"].color = (*b["c"], b["k"] * tw * glow_in)
    for m_ in S["dust"]:
        x, y, z = m_["p"]
        L = m_["L"]
        zz = (z + m_["v"] * L * t) % (2.6 * L)
        m_["o"].location = (x + 0.08 * L * math.sin(0.7 * t + m_["ph"]), y + 0.05 * L * math.cos(0.5 * t + m_["ph"]),
                            0.1 * L + zz)
        m_["o"].scale = (m_["r"],) * 3
        m_["o"].color = (1.0, 0.92, 0.75, 1.6 * (0.35 + 0.65 * (0.5 + 0.5 * math.sin(1.3 * t + m_["ph"]))) * glow_in)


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
        if hasattr(cy, "denoising_use_gpu"):
            cy.denoising_use_gpu = True                     # OIDN on the GPU (on the CPU it took 10 s a frame)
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
    cy.glossy_bounces = 3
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
    ap.add_argument("--exposure", type=float, default=None)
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
    if a.exposure is not None:
        bpy.context.scene.view_settings.exposure = a.exposure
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
        print(f"wrote {path} {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
