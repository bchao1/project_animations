"""v4 3D nesting-doll teaser: the v3 motion, timing and sound, with a realistic, high-end look. No text on screen.

v4 changes (Brian 2026-12-07: "so realistic, high-end, classy ... dolls feels like cartoon"): lacquer-miniature
textures (make_textures_v4.py: deep colours, gold-leaf mask in alpha, painted porcelain face, oval gilt picture);
gold leaf is real metal under a clear coat with a faint orange-peel; pale linden wood inside; a studio HDRI in the
reflections only (the camera sees a dark warm space); rectangular softbox and strip lights that draw long highlights;
warm amber backdrop and bokeh (no mauve); a dark walnut table in the ladder part; a soft glare on the highlights.

Run with the bpy venv (see CLAUDE.md):
  LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib /home/bchao/bulk/envs/bpy45/bin/python scene_v4.py \
      --mode preview|final --times 0,6.2,12 | --frames 0:1080 [--out DIR] [--device CPU|GPU]
Frames go to DIR/f_0000.png (stills: DIR/still_<t>.png).
"""
import argparse
import json
import math
import os
import sys

import bpy
import bmesh

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import timeline_v3 as TL  # noqa: E402

PLAN = json.load(open(os.path.join(HERE, "data", "plan.json")))
TEX = os.path.join(HERE, "data", "tex_v4")
HDRI = os.path.join(HERE, "data", "hdri", os.environ.get("HDRI", "brown_photostudio_02_2k.hdr"))
SIZES = TL.SIZES
H = [s / 64.0 for s in SIZES]            # doll heights in scene units (smallest = 1)
SPLIT = PLAN["split"]                    # split row from the top of the doll
THICK = 0.012                            # shell thickness (fraction of doll height)
ZF = 6.0                                 # float height of the doll base in A..C (floor at z = 0)
LENS = 70.0
TANV = math.tan(math.atan(18.0 * 9 / 16 / LENS))   # tan(half vertical fov) for a 36 mm wide sensor, 16:9
TANH = 18.0 / LENS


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


def prof(y):
    ys, rs = PLAN["ys"], PLAN["rs"]
    if y <= ys[0]:
        return rs[0] * y / ys[0]
    if y >= ys[-1]:
        return rs[-1]
    lo, hi = 0, len(ys) - 1
    while hi - lo > 1:
        m = (lo + hi) // 2
        if ys[m] <= y:
            lo = m
        else:
            hi = m
    w = (y - ys[lo]) / (ys[hi] - ys[lo])
    return rs[lo] * (1 - w) + rs[hi] * w


# ------------------------------------------------------------------ geometry
NSEG = 192


def shell(name, y0, y1, nrow, cap_top, cap_bot):
    """surface of revolution of the profile between rows y0..y1 (from the top), doll height 1, base at z = 0."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    rows = []
    for k in range(nrow + 1):
        y = y0 + (y1 - y0) * k / nrow
        r = prof(max(y, 1e-4))
        ring = []
        for s in range(NSEG):
            phi = -math.pi + 2 * math.pi * s / NSEG
            ring.append(bm.verts.new((r * math.sin(phi), -r * math.cos(phi), 1.0 - y)))
        rows.append((y, ring))
    for k in range(nrow):
        (ya, ra), (yb, rb) = rows[k], rows[k + 1]
        for s in range(NSEG):
            s2 = (s + 1) % NSEG
            f = bm.faces.new((ra[s], rb[s], rb[s2], ra[s2]))
            u0, u1 = s / NSEG, (s + 1) / NSEG
            for lp, (uu, vv) in zip(f.loops, ((u0, 1 - ya), (u0, 1 - yb), (u1, 1 - yb), (u1, 1 - ya))):
                lp[uv].uv = (uu, vv)
    if cap_top:
        y, ring = rows[0]
        apex = bm.verts.new((0, 0, 1.0))
        for s in range(NSEG):
            s2 = (s + 1) % NSEG
            f = bm.faces.new((apex, ring[s], ring[s2]))
            for lp, (uu, vv) in zip(f.loops, (((s + 0.5) / NSEG, 1.0), (s / NSEG, 1 - y), ((s + 1) / NSEG, 1 - y))):
                lp[uv].uv = (uu, vv)
    if cap_bot:
        y, ring = rows[-1]
        ctr = bm.verts.new((0, 0, 0.0))
        for s in range(NSEG):
            s2 = (s + 1) % NSEG
            f = bm.faces.new((ctr, ring[s2], ring[s]))
            for lp, (uu, vv) in zip(f.loops, (((s + 0.5) / NSEG, 0.0), ((s + 1) / NSEG, 0.002), (s / NSEG, 0.002))):
                lp[uv].uv = (uu, vv)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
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


def mat_lacquer(name, img):
    """paint + gold leaf (texture alpha) under a clear coat. Metallic = gold mask; the gold is raised a little."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    t = node(nt, "ShaderNodeTexImage")
    t.image = img
    t.interpolation = "Cubic"
    tc = node(nt, "ShaderNodeTexCoord")
    # hand-painted unevenness: the paint colour varies a few percent at low frequency
    nz = node(nt, "ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 3.0
    nz.inputs["Detail"].default_value = 3.0
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    vr = node(nt, "ShaderNodeMapRange")
    vr.inputs["To Min"].default_value = 0.93
    vr.inputs["To Max"].default_value = 1.06
    nt.links.new(nz.outputs["Fac"], vr.inputs["Value"])
    mulc = node(nt, "ShaderNodeVectorMath", operation="SCALE")
    nt.links.new(t.outputs["Color"], mulc.inputs[0])
    nt.links.new(vr.outputs["Result"], mulc.inputs["Scale"])
    nt.links.new(mulc.outputs[0], p.inputs["Base Color"])
    nt.links.new(t.outputs["Alpha"], p.inputs["Metallic"])
    # roughness: satin paint 0.40, gold leaf 0.20, with a faint variation
    nz2 = node(nt, "ShaderNodeTexNoise")
    nz2.inputs["Scale"].default_value = 22.0
    nt.links.new(tc.outputs["Object"], nz2.inputs["Vector"])
    rr = node(nt, "ShaderNodeMapRange")
    rr.inputs["To Min"].default_value = -0.05
    rr.inputs["To Max"].default_value = 0.05
    nt.links.new(nz2.outputs["Fac"], rr.inputs["Value"])
    rmix = node(nt, "ShaderNodeMapRange")                  # alpha 0 -> 0.40, alpha 1 -> 0.20
    rmix.inputs["To Min"].default_value = 0.40
    rmix.inputs["To Max"].default_value = 0.20
    nt.links.new(t.outputs["Alpha"], rmix.inputs["Value"])
    radd = node(nt, "ShaderNodeMath", operation="ADD")
    nt.links.new(rmix.outputs["Result"], radd.inputs[0])
    nt.links.new(rr.outputs["Result"], radd.inputs[1])
    nt.links.new(radd.outputs[0], p.inputs["Roughness"])
    # the gold leaf is raised a little (bump from the mask)
    bp = node(nt, "ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.35
    bp.inputs["Distance"].default_value = 0.0015
    nt.links.new(t.outputs["Alpha"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], p.inputs["Normal"])
    # clear coat with a faint orange-peel
    nz3 = node(nt, "ShaderNodeTexNoise")
    nz3.inputs["Scale"].default_value = 140.0
    nz3.inputs["Detail"].default_value = 1.0
    nt.links.new(tc.outputs["Object"], nz3.inputs["Vector"])
    bc = node(nt, "ShaderNodeBump")
    bc.inputs["Strength"].default_value = 0.05
    bc.inputs["Distance"].default_value = 0.0008
    nt.links.new(nz3.outputs["Fac"], bc.inputs["Height"])
    nt.links.new(bc.outputs["Normal"], p.inputs["Coat Normal"])
    p.inputs["Coat Weight"].default_value = 1.0
    p.inputs["Coat Roughness"].default_value = 0.022
    p.inputs["Coat IOR"].default_value = 1.52
    p.inputs["Specular IOR Level"].default_value = 0.5
    m.blend_method = "HASHED" if hasattr(m, "blend_method") else None
    return m


def mat_wood(name):
    """pale linden, the bare wood inside the halves and at the cut rims."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    tc = node(nt, "ShaderNodeTexCoord")
    w = node(nt, "ShaderNodeTexWave")
    w.wave_type = "RINGS"
    w.inputs["Scale"].default_value = 9.0
    w.inputs["Distortion"].default_value = 2.5
    w.inputs["Detail"].default_value = 4.0
    w.inputs["Detail Scale"].default_value = 1.5
    nt.links.new(tc.outputs["Object"], w.inputs["Vector"])
    ramp = node(nt, "ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.50, 0.33, 0.17, 1)
    ramp.color_ramp.elements[1].color = (0.70, 0.52, 0.32, 1)
    nt.links.new(w.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.62
    return m


def mat_walnut(name):
    """dark walnut table top with a polished coat (the floor of the ladder part)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    tc = node(nt, "ShaderNodeTexCoord")
    mp = node(nt, "ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.0, 7.0, 1.0)         # long grain along x
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    w = node(nt, "ShaderNodeTexWave")
    w.wave_type = "BANDS"
    w.bands_direction = "Y"
    w.inputs["Scale"].default_value = 0.22
    w.inputs["Distortion"].default_value = 7.0
    w.inputs["Detail"].default_value = 6.0
    w.inputs["Detail Scale"].default_value = 2.0
    nt.links.new(mp.outputs[0], w.inputs["Vector"])
    ramp = node(nt, "ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.010, 0.0050, 0.0028, 1)
    ramp.color_ramp.elements[1].color = (0.060, 0.030, 0.014, 1)
    nt.links.new(w.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.30
    p.inputs["Coat Weight"].default_value = 0.85
    p.inputs["Coat Roughness"].default_value = 0.07
    return m


def mat_emit_objcolor(name, strength):
    """emission colour = object colour (rgb) * alpha channel * strength (per-object brightness via obj.color)."""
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


def mat_glow(name, edge0, edge1, gauss=False, rim=0.0):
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
    if rim > 0:
        rr = node(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        rr.inputs["From Min"].default_value = 0.45
        rr.inputs["From Max"].default_value = 0.92
        rr.inputs["To Min"].default_value = 1.0 - rim
        rr.inputs["To Max"].default_value = 1.0
        nt.links.new(ln.outputs["Value"], rr.inputs["Value"])
        mm = node(nt, "ShaderNodeMath", operation="MULTIPLY")
        nt.links.new(fall, mm.inputs[0])
        nt.links.new(rr.outputs["Result"], mm.inputs[1])
        fall = mm.outputs[0]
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


def mat_plain(name, rgb, rough, coat=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*rgb, 1)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Coat Weight"].default_value = coat
    p.inputs["Coat Roughness"].default_value = 0.05
    return m


# ------------------------------------------------------------------ scene
IMG = {}


def tex(name):
    if name not in IMG:
        p = os.path.join(TEX, name)
        if not os.path.exists(p):                          # preview with a partial texture set: nearest step
            base, s = name[:5], name[5:7]
            cands = sorted(f for f in os.listdir(TEX) if f.startswith(base) and f[5:7].isdigit())
            if s.isdigit() and cands:
                p = os.path.join(TEX, min(cands, key=lambda f: abs(int(f[5:7]) - int(s))))
        IMG[name] = bpy.data.images.load(p, check_existing=True)
        IMG[name].alpha_mode = "CHANNEL_PACKED"
    return IMG[name]


def build():
    sc = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    global DOLLS_COLL
    DOLLS_COLL = bpy.data.collections.new("dolls")      # not linked to the scene: only a light-linking set
    wood = mat_wood("wood")
    me_top = shell("top", 0.0, SPLIT, 110, True, False)
    me_bot = shell("bot", SPLIT, 1.0, 120, False, True)
    dolls = []
    for i in range(12):
        first = f"d{i:02d}_s{TL.BORN[i]:02d}.png" if i else "d00_s00.png"
        m = mat_lacquer(f"lac{i}", tex(first))
        parts = []
        for nm, me in (("top", me_top), ("bot", me_bot)):
            o = bpy.data.objects.new(f"{nm}{i}", me)
            sc.collection.objects.link(o)
            o.data.materials.clear() if False else None
            o.material_slots  # noqa
            parts.append(o)
        for o in parts:
            o.data = o.data  # shared mesh
            if len(o.data.materials) == 0:
                o.data.materials.append(m)
                o.data.materials.append(wood)
            o.material_slots[0].link = "OBJECT"
            o.material_slots[0].material = m
            o.material_slots[1].link = "OBJECT"
            o.material_slots[1].material = wood
            sol = o.modifiers.new("solid", "SOLIDIFY")
            sol.thickness = THICK
            sol.offset = -1
            sol.use_rim = True
            sol.material_offset = 1
            sol.material_offset_rim = 1
        dolls.append({"top": parts[0], "bot": parts[1], "mat": m})
        for o in parts:
            DOLLS_COLL.objects.link(o)

    # floor (only seen in the ladder part) and a backdrop that follows the camera target
    bpy.ops.mesh.primitive_plane_add(size=400, location=(0, 0, 0))
    floor = bpy.context.object
    fm = mat_walnut("floor")
    nt = fm.node_tree                                  # alpha = fade-in value x radial falloff (melts into the glow)
    tc = node(nt, "ShaderNodeTexCoord")
    sep = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs[0])
    cx = node(nt, "ShaderNodeCombineXYZ")
    nt.links.new(sep.outputs["X"], cx.inputs["X"])
    nt.links.new(sep.outputs["Y"], cx.inputs["Y"])
    ln = node(nt, "ShaderNodeVectorMath", operation="LENGTH")
    nt.links.new(cx.outputs[0], ln.inputs[0])
    mr = node(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    mr.inputs["From Min"].default_value = 11.0
    mr.inputs["From Max"].default_value = 30.0
    mr.inputs["To Min"].default_value = 1.0
    mr.inputs["To Max"].default_value = 0.0
    nt.links.new(ln.outputs["Value"], mr.inputs["Value"])
    fv = node(nt, "ShaderNodeValue")
    fv.name = "fade"
    fv.outputs[0].default_value = 1.0
    mul = node(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(mr.outputs["Result"], mul.inputs[0])
    nt.links.new(fv.outputs[0], mul.inputs[1])
    nt.links.new(mul.outputs[0], nt.nodes["Principled BSDF"].inputs["Alpha"])
    floor.data.materials.append(fm)
    floor.location = (XC, 5.0, 0.0)
    rig = bpy.data.objects.new("rig", None)
    sc.collection.objects.link(rig)

    # lights (children of the rig; energies scale with the rig size each frame)
    def area(name, loc, sx, sy, color, energy):
        ld = bpy.data.lights.new(name, "AREA")
        ld.shape = "RECTANGLE"
        ld.size, ld.size_y = sx, sy
        ld.color = color
        ld.energy = energy
        o = bpy.data.objects.new(name, ld)
        sc.collection.objects.link(o)
        o.parent = rig
        o.location = loc
        c_ = o.constraints.new("TRACK_TO")
        c_.target = rig
        c_.track_axis = "TRACK_NEGATIVE_Z"
        c_.up_axis = "UP_Y"
        try:
            o.light_linking.receiver_collection = DOLLS_COLL
        except AttributeError as ex:
            print("no light linking:", ex, flush=True)
        return o
    E = {"key": 240, "stripL": 230, "stripR": 360, "top": 80, "fill": 30}
    lights = {
        "key": (area("key", (-3.2, -2.2, 1.7), 1.1, 1.7, (1.0, 0.88, 0.74), E["key"]), E["key"]),
        "stripL": (area("stripL", (-2.7, 2.0, 0.9), 0.30, 3.4, (1.0, 0.80, 0.56), E["stripL"]), E["stripL"]),
        "stripR": (area("stripR", (2.6, 2.2, 1.1), 0.30, 3.4, (1.0, 0.70, 0.42), E["stripR"]), E["stripR"]),
        "top": (area("top", (0.3, 0.4, 3.6), 1.8, 1.8, (1.0, 0.90, 0.80), E["top"]), E["top"]),
        "fill": (area("fill", (2.9, -2.6, -0.3), 3.0, 3.0, (0.80, 0.74, 0.78), E["fill"]), E["fill"]),
    }
    sd = bpy.data.lights.new("pool", "SPOT")
    sd.energy = 900
    sd.spot_size = math.radians(42)
    sd.spot_blend = 0.9
    sd.color = (1.0, 0.62, 0.35)
    pool = bpy.data.objects.new("pool", sd)
    sc.collection.objects.link(pool)
    pool.parent = rig
    pool.location = (0, 8, 4)
    pool.rotation_euler = (math.radians(-30), 0, 0)
    lights["pool"] = (pool, 900)

    # bokeh lights, dust motes, sparkles (emission = object colour)
    emis = mat_emit_objcolor("emit", 1.0)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1, segments=16, ring_count=8)
    sph = bpy.context.object.data
    bpy.data.objects.remove(bpy.context.object, do_unlink=True)
    sph.materials.append(emis)
    import random
    rnd = random.Random(7)

    bpy.ops.mesh.primitive_plane_add(size=2)
    disc = bpy.context.object.data
    bpy.data.objects.remove(bpy.context.object, do_unlink=True)
    disc_b = disc.copy()
    disc_b.materials.append(mat_glow("bokeh", 0.80, 1.0, rim=0.35))
    disc_d = disc.copy()
    disc_d.materials.append(mat_glow("dust", 0.0, 1.0, gauss=True))
    disc_h = disc.copy()
    disc_h.materials.append(mat_glow("halo", 0.0, 1.0, gauss=True))

    def orb(name, me, cam_facing=True):
        o = bpy.data.objects.new(name, me)
        sc.collection.objects.link(o)
        o.parent = rig
        o.visible_shadow = False
        o.visible_diffuse = False
        return o
    halo = orb("halo", disc_h)
    halo.location = (0.0, 7.0, 0.3)
    halo.rotation_euler = (math.radians(90), 0, 0)
    halo.scale = (15, 10, 1)
    halo.color = (0.045, 0.022, 0.012, 0.6)
    halo2 = orb("halo2", disc_h)
    halo2.location = (-0.6, 6.5, 1.2)
    halo2.rotation_euler = (math.radians(90), 0, 0)
    halo2.scale = (4.5, 3.4, 1)
    halo2.color = (0.85, 0.50, 0.24, 0.14)
    bokeh = []
    for k in range(30):
        o = orb(f"bokeh{k}", disc_b)
        bokeh.append({"o": o, "p": (rnd.uniform(-7.5, 7.5), rnd.uniform(6.0, 12.0), rnd.uniform(-3.0, 4.5)),
                      "r": rnd.uniform(0.10, 0.30), "ph": rnd.uniform(0, 6.28), "w": rnd.uniform(0.3, 1.0),
                      "c": rnd.choice([(1.0, 0.62, 0.26), (1.0, 0.72, 0.40), (0.98, 0.55, 0.22), (1.0, 0.82, 0.56)]),
                      "k": rnd.uniform(0.35, 1.0)})
    dust = []
    for k in range(150):
        L = (1.0, 2.2, 4.6)[k % 3]                      # cloud size in units of the first doll
        o = bpy.data.objects.new(f"dust{k}", disc_d)
        sc.collection.objects.link(o)
        o.visible_shadow = False
        o.visible_diffuse = False
        dust.append({"o": o, "L": L, "p": (rnd.uniform(-2.8, 2.8) * L, rnd.uniform(-1.0, 3.5) * L, rnd.uniform(-1.0, 2.0) * L),
                     "r": rnd.uniform(0.010, 0.022) * L ** 0.8, "ph": rnd.uniform(0, 6.28), "v": rnd.uniform(0.04, 0.10)})
    spark = []
    for k in range(48):
        o = bpy.data.objects.new(f"spark{k}", sph)
        sc.collection.objects.link(o)
        spark.append({"o": o, "a": rnd.uniform(0, 6.28), "s": rnd.uniform(0.7, 1.35), "z": rnd.uniform(-0.05, 0.05),
                      "r": rnd.uniform(0.010, 0.02)})

    # camera
    cd = bpy.data.cameras.new("cam")
    cd.lens = LENS
    cd.sensor_width = 36
    cd.sensor_fit = "HORIZONTAL"
    cd.dof.use_dof = True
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
    wn = w.node_tree
    bg = wn.nodes["Background"]
    env = node(wn, "ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(HDRI, check_existing=True)
    mpw = node(wn, "ShaderNodeMapping")
    mpw.inputs["Rotation"].default_value = (0, 0, math.radians(float(os.environ.get("HDRI_ROT", "35"))))
    tcw = node(wn, "ShaderNodeTexCoord")
    wn.links.new(tcw.outputs["Generated"], mpw.inputs["Vector"])
    wn.links.new(mpw.outputs[0], env.inputs["Vector"])
    wn.links.new(env.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = float(os.environ.get("HDRI_STR", "0.16"))
    dark = node(wn, "ShaderNodeBackground")
    dark.inputs["Color"].default_value = (0.006, 0.0038, 0.0028, 1)
    lp = node(wn, "ShaderNodeLightPath")
    mx = node(wn, "ShaderNodeMixShader")
    wn.links.new(lp.outputs["Is Camera Ray"], mx.inputs["Fac"])
    wn.links.new(bg.outputs[0], mx.inputs[1])
    wn.links.new(dark.outputs[0], mx.inputs[2])
    wn.links.new(mx.outputs[0], wn.nodes["World Output"].inputs["Surface"])
    return {"halo": [(halo, 0.6), (halo2, 0.14)], "dolls": dolls, "rig": rig, "lights": lights, "bokeh": bokeh, "dust": dust, "spark": spark,
            "cam": cam, "aim": aim, "floor": floor}


# ------------------------------------------------------------------ animation state
def slots():
    w = [0.80 * h for h in H]
    X = [0.0] * 12
    for i in range(10, -1, -1):
        X[i] = X[i + 1] - (w[i + 1] / 2 + 0.10 + 0.05 * H[i] + w[i] / 2)
    left, right = X[0] - w[0] / 2, X[11] + w[11] / 2
    return X, 0.5 * (left + right), right - left


XS, XC, WROW = slots()


def bob(t):
    return 0.05 * math.sin(2 * math.pi * t / 2.6)


def doll_states(t):
    """per doll: None (hidden) or dict(x, z, rot, dz_top, dz_bot, rot_top, rot_bot, sq, alpha, tex)."""
    st = [None] * 12
    if t < TL.T_D0 + 1e-9:
        n = TL.landed(t)
        outer = n
        base = ZF + bob(t) * H[outer]
        fly = None
        for j in range(11):
            if TL.T_GROW[j] <= t < TL.T_LAND[j]:
                fly = j + 1
        show = [outer] + ([fly] if fly is not None else [])
        for i in show:
            d = {"x": 0.0, "z": base, "rot": 0.0, "dz_top": 0.0, "dz_bot": 0.0, "rot_top": 0.0, "rot_bot": 0.0,
                 "sq": 1.0, "alpha": 1.0}
            if i == fly:
                p = (t - TL.T_GROW[i - 1]) / TL.G_DUR
                e = back_out(p, 1.1)
                d["dz_top"] = (1 - e) * 0.95 * H[i]
                d["dz_bot"] = -(1 - e) * 0.95 * H[i]
                d["rot_top"] = (1 - ease_out(p)) * math.radians(70)
                d["rot_bot"] = -(1 - ease_out(p)) * math.radians(70)
                d["alpha"] = ease(p / 0.45)
            if i == outer and fly is not None:
                d["z"] = base + THICK * H[fly]
            if i == outer and outer >= 1:
                u = (t - TL.T_LAND[outer - 1]) / 0.3
                if 0 <= u < 1:
                    d["sq"] = 1 - 0.07 * math.sin(math.pi * u) * (1 - u)
            d["rock"] = math.radians(2.6) * math.sin(2 * math.pi * t / 2.6 + 0.7)
            d["rock_y"] = math.radians(3.2) * math.sin(2 * math.pi * t / 3.4)
            d["rot"] += math.radians(9) * math.sin(2 * math.pi * t / 7.0)
            if i == 11 and TL.T_TW0 <= t < TL.T_TW1:
                d["rot"] += 2 * math.pi * ease((t - TL.T_TW0) / (TL.T_TW1 - TL.T_TW0))
            st[i] = d
    else:
        # D: the big doll lands, opens; the inner dolls pop out, largest first, into the row on the floor
        e = ease((t - TL.T_D0) / (TL.T_D1 - TL.T_D0))
        zb = lerp(ZF + bob(TL.T_D0) * H[11], 0.0, e)
        d11 = {"x": 0.0, "z": zb, "rot": 0.0, "dz_top": 0.0, "dz_bot": 0.0, "rot_top": 0.0, "rot_bot": 0.0,
               "sq": 1.0, "alpha": 1.0}
        u = (t - TL.T_D1) / 0.3
        if 0 <= u < 1:
            d11["sq"] = 1 - 0.06 * math.sin(math.pi * u) * (1 - u)
        op = ease((t - TL.T_LID0) / (TL.T_LID1 - TL.T_LID0)) * (1 - ease((t - TL.T_CLOSE0) / (TL.T_CLOSE1 - TL.T_CLOSE0)))
        d11["dz_top"] = op * 0.50 * H[11]
        d11["rot_top"] = op * math.radians(-12)
        d11["tilt"] = -op * math.radians(16)            # the lid swings up and back, out of the way
        d11["dy_top"] = op * 0.55 * H[11]
        st[11] = d11
        nxt = None                                    # largest inner doll still inside: visible in the open half
        for i in range(10, -1, -1):
            k = 10 - i
            t0 = TL.T_OUT[k]
            if t < t0:
                if nxt is None:
                    nxt = i
                    if op > 0.05:
                        st[i] = {"x": 0.0, "z": THICK * H[11], "rot": 0.0, "dz_top": 0.0, "dz_bot": 0.0,
                                 "rot_top": 0.0, "rot_bot": 0.0, "sq": 1.0, "alpha": 1.0}
                continue
            p = clamp((t - t0) / TL.OUT_DUR)
            rise = 0.75 * H[11] + 0.6 * H[i]
            # path: up out of the open doll, then an arc to the slot
            zx = ease_out(p / 0.38) if p < 0.38 else 1.0
            q = clamp((p - 0.25) / 0.75)
            x = lerp(0.0, XS[i], ease(q))
            z = (THICK * H[11]) * (1 - q) + rise * zx * (1 - ease(q)) + 0.35 * H[11] * math.sin(math.pi * q) * (q > 0)
            if p >= 1:
                x, z = XS[i], 0.0
            d = {"x": x, "z": max(0.0, z) if p >= 0.25 else z, "rot": 2 * math.pi * ease(q) * (1 if i % 2 else -1),
                 "dz_top": 0.0, "dz_bot": 0.0, "rot_top": 0.0, "rot_bot": 0.0, "sq": 1.0, "alpha": 1.0}
            u = (t - t0 - TL.OUT_DUR) / 0.28
            if 0 <= u < 1:
                d["sq"] = 1 - 0.08 * math.sin(math.pi * u) * (1 - u)
            st[i] = d
        # final hop, a wave from small to big
        for i in range(12):
            if st[i] is None:
                continue
            u = (t - TL.T_HOP - 0.035 * i) / 0.36
            if 0 <= u < 1:
                st[i]["z"] += 0.22 * H[i] * math.sin(math.pi * u)
    # textures
    for i in range(12):
        if st[i] is None:
            continue
        if i == 0:
            s = TL.belly_step_doll0(t) if t < TL.T_D0 else 37
            st[i]["tex"] = f"d00_s{s:02d}.png"
        elif i == 11:
            if t < TL.T_C0 + 0.2:
                st[i]["tex"] = "d11_s48.png"
            elif t < TL.T_SWAP:
                st[i]["tex"] = "d11_s49.png"
            elif TL.T_WINK0 <= t < TL.T_WINK1 or (TL.T_HOP + 0.4 <= t < TL.T_HOP + 0.62):
                st[i]["tex"] = "d11_final_wink.png"
            else:
                st[i]["tex"] = "d11_final.png"
        else:
            st[i]["tex"] = f"d{i:02d}_s{TL.BORN[i]:02d}.png"
    return st


CAM_TAU = 0.45


def h_display(t):
    """doll height the camera frames in A..C: it follows each growth with a lag, so every new doll first looks
    bigger and then the camera eases back."""
    h = H[0]
    for j in range(11):
        if t > TL.T_LAND[j]:
            h += (H[j + 1] - H[j]) * (1 - math.exp(-(t - TL.T_LAND[j]) / CAM_TAU))
    return h


def camera_pose(t):
    """(target xyz, distance, azimuth deg, elevation deg, fstop, rig size)."""
    def pose_abc(tt):
        h = h_display(tt)
        if tt < TL.T_A1 + 0.4:
            f = lerp(0.38, 0.50, ease(tt / (TL.T_A1 + 0.4)))
            az = lerp(-24, -9, ease(tt / (TL.T_A1 + 0.4)))
        elif tt < TL.T_C0:
            x = (tt - TL.T_A1 - 0.4) / (TL.T_C0 - TL.T_A1 - 0.4)
            f, az = lerp(0.50, 0.52, x), lerp(-9, 7, ease(x))
        else:
            x = (tt - TL.T_C0) / (TL.T_D0 - TL.T_C0)
            f, az = lerp(0.52, 0.84, ease(x / 0.8)), lerp(7, 0, ease(x))
        d = h / (f * 2 * TANV)
        zt = ZF + bob(tt) * H[TL.landed(tt)] + 0.6 * h
        return (0.0, 0.0, zt), d, az, 4.0, 2.4, h

    if t < TL.T_D0:
        return pose_abc(t)
    # D: blend from the end of C to the ladder view
    (tx0, ty0, tz0), d0, az0, el0, fs0, s0 = pose_abc(TL.T_D0 - 1e-3)
    d1 = WROW * 1.16 / (2 * TANH)
    zt1 = 0.58 * H[11]
    x = ease((t - TL.T_D0) / 1.3)
    push = 1 - 0.05 * ease((t - TL.T_D1) / (TL.T_FADE1 - TL.T_D1))
    e = ease((t - TL.T_D0) / (TL.T_D1 - TL.T_D0))
    zdoll = lerp(ZF + bob(TL.T_D0) * H[11], 0.0, e) + 0.5 * H[11]      # centre of the descending doll
    tgt = (lerp(tx0, XC, x), 0.0, lerp(zdoll, zt1, x))
    return tgt, lerp(d0, d1 * push, x), lerp(az0, 0.0, x), lerp(el0, 6.5, x), lerp(fs0, 7.0, x), lerp(s0, 2.6, x)


# ------------------------------------------------------------------ per frame
def apply(S, t):
    st = doll_states(t)
    for i, d in enumerate(S["dolls"]):
        s = st[i]
        for part in ("top", "bot"):
            o = d[part]
            o.hide_render = s is None
            o.hide_viewport = s is None
        if s is None:
            continue
        sc_ = H[i]
        for part in ("top", "bot"):
            o = d[part]
            dz = s["dz_top"] if part == "top" else s["dz_bot"]
            rz = s["rot"] + (s["rot_top"] if part == "top" else s["rot_bot"])
            o.location = (s["x"], s.get("dy_top", 0.0) if part == "top" else 0.0, s["z"] + dz)
            o.rotation_euler = (s.get("rock", 0.0) + (s.get("tilt", 0.0) if part == "top" else 0.0), s.get("rock_y", 0.0), rz)
            o.scale = (sc_ * (2 - s["sq"]) ** 0.5, sc_ * (2 - s["sq"]) ** 0.5, sc_ * s["sq"])
        m = d["mat"]
        m.node_tree.nodes["Principled BSDF"].inputs["Alpha"].default_value = s["alpha"]
        im = tex(s["tex"])
        tn = [n for n in m.node_tree.nodes if n.type == "TEX_IMAGE"][0]
        if tn.image != im:
            tn.image = im

    fa = ease((t - TL.T_D0 + 0.1) / 0.55)
    S["floor"].hide_render = fa <= 0
    S["floor"].active_material.node_tree.nodes["fade"].outputs[0].default_value = fa
    tgt, dist, az, el, fstop, size = camera_pose(t)
    a, e = math.radians(az), math.radians(el)
    cam, aim = S["cam"], S["aim"]
    aim.location = tgt
    cam.location = (tgt[0] + dist * math.sin(a) * math.cos(e), tgt[1] - dist * math.cos(a) * math.cos(e),
                    tgt[2] + dist * math.sin(e))
    cam.data.dof.focus_distance = max(0.1, dist - 0.30 * size)
    cam.data.dof.aperture_fstop = fstop * size
    rig = S["rig"]
    rig.location = tgt
    rig.scale = (size, size, size)
    light_in = 0.35 + 0.65 * ease(t / 1.6)            # the scene wakes up out of the dark
    glow_in = ease((t - 0.2) / 2.2)
    for name, (o, e0) in S["lights"].items():
        o.data.energy = e0 * size * size * light_in
    for o, k in S["halo"]:
        o.color = (*o.color[:3], k * (0.3 + 0.7 * glow_in))
    for b in S["bokeh"]:
        x, y, z = b["p"]
        b["o"].location = (x + 0.15 * math.sin(0.3 * t + b["ph"]), y, z + 0.12 * math.sin(0.25 * t + 2 * b["ph"]))
        b["o"].scale = (b["r"],) * 3
        tw = 0.75 + 0.25 * math.sin(b["w"] * t * 2.0 + b["ph"])
        b["o"].color = (*b["c"], 0.6 * b["k"] * tw * glow_in)
    for m_ in S["dust"]:
        x, y, z = m_["p"]
        L = m_["L"]
        zz = ((z + 1.0 * L + m_["v"] * L * t) % (3.0 * L)) - 1.0 * L
        m_["o"].location = (x + 0.08 * L * math.sin(0.7 * t + m_["ph"]), y + 0.05 * L * math.cos(0.5 * t + m_["ph"]),
                            ZF + 0.5 + zz if t < TL.T_D0 + 0.6 else 0.3 * L + abs(zz))
        m_["o"].scale = (m_["r"],) * 3
        m_["o"].color = (1.0, 0.78, 0.50, 2.2 * (0.35 + 0.65 * (0.5 + 0.5 * math.sin(1.3 * t + m_["ph"]))) * glow_in)
    # sparkles at the seam of each landing (A..C) and at the ladder landings (D)
    bursts = []
    for j, tl in enumerate(TL.T_LAND):
        bursts.append((tl, j + 1, 0.0, ZF + bob(tl) * H[j + 1] + (1 - SPLIT) * H[j + 1], 0.62 * H[j + 1]))
    for k, t0 in enumerate(TL.T_OUT):
        i = 10 - k
        bursts.append((t0 + TL.OUT_DUR, i, XS[i], 0.03, 0.5 * H[i]))
    active = [b for b in bursts if 0 <= t - b[0] < 0.55][:2]
    for k, sp in enumerate(S["spark"]):
        bi = k // 24
        if bi < len(active):
            tb, i, x, z, R = active[bi]
            u = (t - tb) / 0.55
            r = R * (0.70 + 0.55 * ease_out(u) * sp["s"])
            sp["o"].hide_render = False
            el_ = sp["z"] * 14.0                            # elevation of the glint direction, about +-0.7 rad
            sp["o"].location = (x + r * math.cos(sp["a"]) * math.cos(el_), r * math.sin(sp["a"]) * math.cos(el_),
                                z + r * math.sin(el_) * 0.6 - 0.35 * H[i] * u ** 2)
            s_ = 0.6 * sp["r"] * H[i] * (1 - u) ** 0.7
            sp["o"].scale = (s_,) * 3
            sp["o"].color = (1.0, 0.78, 0.40, 30.0 * (1 - u) ** 1.5)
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
        cy.samples = 160
    else:
        sc.render.resolution_x, sc.render.resolution_y = 640, 360
        cy.samples = 24
    sc.render.resolution_percentage = 100
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.02
    cy.max_bounces = 8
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
        vs.look = os.environ.get("LOOK", "AgX - Medium High Contrast")
    except TypeError:
        try:
            vs.look = "Punchy"
        except TypeError:
            pass
    vs.exposure = float(os.environ.get("EXPOSURE", "0.25"))
    sc.render.fps = TL.FPS
    glare(sc)


def glare(sc):
    """compositor: a faint fog glow on the brightest highlights (the gold and the coat)."""
    try:
        sc.use_nodes = True
        tr = sc.node_tree
        for n in list(tr.nodes):
            tr.nodes.remove(n)
        rl = tr.nodes.new("CompositorNodeRLayers")
        gl = tr.nodes.new("CompositorNodeGlare")
        co = tr.nodes.new("CompositorNodeComposite")
        gl.glare_type = "FOG_GLOW"
        for k, v in (("quality", "HIGH"),):
            if hasattr(gl, k):
                setattr(gl, k, v)
        vals = {"Threshold": 2.0, "Strength": 0.10, "Size": 0.5}
        for k, v in vals.items():
            if k in gl.inputs:
                gl.inputs[k].default_value = v
        for k, v in (("threshold", 1.4), ("mix", -0.78), ("size", 7)):
            try:
                setattr(gl, k, v)
            except (AttributeError, TypeError):
                pass
        tr.links.new(rl.outputs["Image"], gl.inputs["Image"])
        tr.links.new(gl.outputs["Image"], co.inputs["Image"])
        print("glare on", [i.name for i in gl.inputs], flush=True)
    except Exception as ex:  # noqa: BLE001
        print("glare off:", ex, flush=True)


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
