"""3D snowflake teaser (c1): Blender (bpy 4.5) scene + per-frame animation + render. No text on screen.

Run with the bpy venv (see CLAUDE.md):
  LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib /home/bchao/bulk/envs/bpy45/bin/python scene.py \
      --mode preview|final --times 0,6.2,12 | --frames 0:1230 [--stride N] [--out DIR] [--device CPU|GPU]
Frames go to DIR/f_0000.png (stills: DIR/still_<mode>_<t>.png). Existing frames are skipped.
Needs data/flakes.json and data/tex/ from make_flakes.py.
"""
import argparse
import json
import math
import os
import random
import sys

import bpy
import bmesh
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import timeline as TL  # noqa: E402

FL = json.load(open(os.path.join(HERE, "data", "flakes.json")))["stages"]
TEX = os.path.join(HERE, "data", "tex")
R = TL.R
NST = TL.NST
LENS = 70.0
TANV = math.tan(math.atan(18.0 * 9 / 16 / LENS))   # tan(half vertical fov), 36 mm sensor, 16:9
TANH = 18.0 / LENS
HALF_T = 0.018                                      # half thickness of the ice plate (before bevel)
TILT0 = math.radians(16)                            # rest pose: the top leans away from the camera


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


def node(nt, kind, **kw):
    n = nt.nodes.new(kind)
    for k, v in kw.items():
        setattr(n, k, v)
    return n


# ------------------------------------------------------------------ materials
def mat_ice(name, bump_path, E):
    """clear ice: glossy transmission, a little milky diffuse so it reads on the dark, bump = ridges + growth rings."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (0.90, 0.95, 1.0, 1)
    p.inputs["Transmission Weight"].default_value = 0.78
    p.inputs["Roughness"].default_value = 0.06
    p.inputs["Coat Weight"].default_value = 0.5
    p.inputs["Coat Roughness"].default_value = 0.03
    p.inputs["Coat IOR"].default_value = 1.31
    p.inputs["IOR"].default_value = 1.31
    p.inputs["Specular IOR Level"].default_value = 0.6
    p.inputs["Emission Color"].default_value = (0.55, 0.75, 1.0, 1)
    p.inputs["Emission Strength"].default_value = 0.04
    tc = node(nt, "ShaderNodeTexCoord")
    mp = node(nt, "ShaderNodeMapping", vector_type="POINT")
    mp.inputs["Location"].default_value = (0.5, 0.5, 0.0)
    mp.inputs["Scale"].default_value = (0.5 / E, 0.5 / E, 1.0)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    im = node(nt, "ShaderNodeTexImage", interpolation="Cubic", extension="CLIP")
    im.image = bpy.data.images.load(bump_path, check_existing=True)
    im.image.colorspace_settings.name = "Non-Color"
    nt.links.new(mp.outputs["Vector"], im.inputs["Vector"])
    bp = node(nt, "ShaderNodeBump")
    bp.inputs["Strength"].default_value = 1.0
    bp.inputs["Distance"].default_value = 0.03
    nt.links.new(im.outputs["Color"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], p.inputs["Normal"])
    nt.links.new(bp.outputs["Normal"], p.inputs["Coat Normal"])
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


def mat_star():
    """four-point star glint on a 2x2 plane: soft core + two thin rays, strength = obj alpha, colour = obj colour."""
    m = bpy.data.materials.new("star")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    out = nt.nodes["Material Output"]
    tc = node(nt, "ShaderNodeTexCoord")
    sp = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sp.inputs[0])

    def expo(inp, k):                                   # exp(-k * |inp|)
        a = node(nt, "ShaderNodeMath", operation="ABSOLUTE")
        nt.links.new(inp, a.inputs[0])
        mm = node(nt, "ShaderNodeMath", operation="MULTIPLY")
        mm.inputs[1].default_value = -k
        nt.links.new(a.outputs[0], mm.inputs[0])
        e = node(nt, "ShaderNodeMath", operation="EXPONENT")
        nt.links.new(mm.outputs[0], e.inputs[0])
        return e.outputs[0]

    def mul(a, b):
        mm = node(nt, "ShaderNodeMath", operation="MULTIPLY")
        nt.links.new(a, mm.inputs[0])
        nt.links.new(b, mm.inputs[1])
        return mm.outputs[0]

    def add(a, b):
        mm = node(nt, "ShaderNodeMath", operation="ADD")
        nt.links.new(a, mm.inputs[0])
        nt.links.new(b, mm.inputs[1])
        return mm.outputs[0]
    X, Y = sp.outputs["X"], sp.outputs["Y"]
    ln = node(nt, "ShaderNodeVectorMath", operation="LENGTH")
    nt.links.new(tc.outputs["Object"], ln.inputs[0])
    core = expo(ln.outputs["Value"], 9.0)
    rays = add(mul(expo(Y, 45.0), expo(X, 2.2)), mul(expo(X, 45.0), expo(Y, 2.2)))
    tot = add(mul(core, core), mul(rays, rays))          # sharper core
    tot = add(tot, mul(core, rays))
    oi = node(nt, "ShaderNodeObjectInfo")
    s = mul(tot, oi.outputs["Alpha"])
    em = node(nt, "ShaderNodeEmission")
    nt.links.new(oi.outputs["Color"], em.inputs["Color"])
    nt.links.new(s, em.inputs["Strength"])
    tr = node(nt, "ShaderNodeBsdfTransparent")
    ad = node(nt, "ShaderNodeAddShader")
    nt.links.new(tr.outputs[0], ad.inputs[0])
    nt.links.new(em.outputs[0], ad.inputs[1])
    nt.links.new(ad.outputs[0], out.inputs["Surface"])
    return m


# ------------------------------------------------------------------ geometry
def flake_mesh(k):
    """stage k outline -> 2D curve, filled, extruded thin with a round bevel -> mesh (built once)."""
    sc = bpy.context.scene
    cu = bpy.data.curves.new(f"cu{k}", "CURVE")
    cu.dimensions = "2D"
    cu.fill_mode = "BOTH"
    cu.extrude = HALF_T
    cu.bevel_depth = 0.0                       # no curve bevel: it spikes at sharp corners; edges are rounded in the bump map
    cu.resolution_u = 1
    for c in FL[k]["contours"]:
        sp = cu.splines.new("POLY")
        sp.points.add(len(c) - 1)
        for i, (x, y) in enumerate(c):
            sp.points[i].co = (x, y, 0.0, 1.0)
        sp.use_cyclic_u = True
    ob = bpy.data.objects.new(f"tmp{k}", cu)
    sc.collection.objects.link(ob)
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    me.name = f"flake{k}"
    bpy.data.objects.remove(ob, do_unlink=True)
    bpy.data.curves.remove(cu)
    beads = FL[k]["beads"]
    if beads:
        bm = bmesh.new()
        bm.from_mesh(me)
        for x, y, r in beads:
            bmesh.ops.create_icosphere(bm, subdivisions=2, radius=r,
                                       matrix=Matrix.Translation((x, y, 0.0)) @ Matrix.Diagonal((1, 1, 0.75, 1)))
        bm.to_mesh(me)
        bm.free()
    for p in me.polygons:
        p.use_smooth = True
    try:
        me.set_sharp_from_angle(angle=math.radians(40))
    except Exception:
        pass
    return me


# ------------------------------------------------------------------ scene
def build():
    sc = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    flakes = []
    for k in range(NST):
        me = flake_mesh(k)
        me.materials.append(mat_ice(f"ice{k}", os.path.join(TEX, f"bump_{k:02d}.png"), FL[k]["E"]))
        hold = bpy.data.objects.new(f"hold{k}", None)
        sc.collection.objects.link(hold)
        o = bpy.data.objects.new(f"fl{k}", me)
        sc.collection.objects.link(o)
        o.parent = hold
        flakes.append({"hold": hold, "o": o})
    print("flake meshes:", [len(f["o"].data.polygons) for f in flakes], flush=True)

    rig = bpy.data.objects.new("rig", None)
    sc.collection.objects.link(rig)

    def area(name, size, color, energy, shape="DISK"):
        ld = bpy.data.lights.new(name, "AREA")
        ld.size = size
        ld.color = color
        ld.energy = energy
        ld.shape = shape
        o = bpy.data.objects.new(name, ld)
        sc.collection.objects.link(o)
        o.parent = rig
        return o
    # key: placed each frame so that the turn's glint pose reflects it into the lens (see apply)
    key = area("key", 2.2, (1.0, 0.84, 0.64), 330)
    rim = area("rim", 1.6, (0.62, 0.80, 1.0), 850)
    rim.location = (2.6, 3.2, 2.2)
    rim2 = area("rim2", 1.2, (0.75, 0.70, 1.0), 220)
    rim2.location = (-2.8, 2.6, -1.2)
    fill = area("fill", 3.0, (0.45, 0.58, 0.85), 45)
    fill.location = (2.8, -3.0, -0.8)
    for o in (rim, rim2, fill):
        c = o.constraints.new("TRACK_TO")
        c.target = rig
        c.track_axis = "TRACK_NEGATIVE_Z"
        c.up_axis = "UP_Y"
    kc = key.constraints.new("TRACK_TO")
    kc.target = rig
    kc.track_axis = "TRACK_NEGATIVE_Z"
    kc.up_axis = "UP_Y"
    lights = {"key": (key, 330), "rim": (rim, 850), "rim2": (rim2, 220), "fill": (fill, 45)}

    rnd = random.Random(11)
    bpy.ops.mesh.primitive_plane_add(size=2)
    disc = bpy.context.object.data
    bpy.data.objects.remove(bpy.context.object, do_unlink=True)
    disc_b = disc.copy()
    disc_b.materials.append(mat_glow("bokeh", 0.50, 1.0))
    disc_d = disc.copy()
    disc_d.materials.append(mat_glow("mote", 0.0, 1.0, gauss=True))
    disc_h = disc.copy()
    disc_h.materials.append(mat_glow("halo", 0.0, 1.0, gauss=True))
    disc_s = disc.copy()
    disc_s.materials.append(mat_star())

    def orb(name, me, parent=rig):
        o = bpy.data.objects.new(name, me)
        sc.collection.objects.link(o)
        if parent is not None:
            o.parent = parent
        o.visible_shadow = False
        o.visible_diffuse = False
        o.visible_glossy = False
        return o
    halos = []
    for nm, loc, scl, col, a in (("halo", (0.0, 8.0, 0.0), (16, 11), (0.03, 0.08, 0.26), 0.40),
                                 ("halo2", (1.6, 7.5, 1.3), (5.0, 3.8), (0.95, 0.62, 0.32), 0.20),
                                 ("halo3", (-2.0, 7.8, -0.8), (6.0, 4.5), (0.20, 0.42, 0.85), 0.20)):
        o = orb(nm, disc_h)
        o.location = loc
        o.rotation_euler = (math.radians(90), 0, 0)
        o.scale = (*scl, 1)
        o.color = (*col, a)
        halos.append((o, a))
    bokeh = []
    for k in range(28):
        o = orb(f"bokeh{k}", disc_b)
        warm = rnd.random() < 0.18
        bokeh.append({"o": o, "p": (rnd.uniform(-8.0, 8.0), rnd.uniform(6.0, 13.0), rnd.uniform(-4.0, 4.5)),
                      "r": rnd.uniform(0.12, 0.40), "ph": rnd.uniform(0, 6.28), "w": rnd.uniform(0.3, 1.0),
                      "c": (rnd.choice([(1.0, 0.70, 0.38), (1.0, 0.60, 0.30)]) if warm else
                            rnd.choice([(0.55, 0.75, 1.0), (0.70, 0.85, 1.0), (0.45, 0.62, 1.0), (0.85, 0.90, 1.0)])),
                      "k": rnd.uniform(0.12, 0.45) * (0.9 if warm else 1.0), "fall": rnd.uniform(0.05, 0.14)})
    motes = []
    for k in range(170):
        L = (1.0, 2.2, 4.6, 9.0)[k % 4]
        o = orb(f"mote{k}", disc_d, parent=None)
        motes.append({"o": o, "L": L, "p": (rnd.uniform(-2.6, 2.6) * L, rnd.uniform(-0.6, 3.2) * L, rnd.uniform(-1.6, 1.6) * L),
                      "r": rnd.uniform(0.008, 0.018) * L ** 0.85, "ph": rnd.uniform(0, 6.28), "v": rnd.uniform(0.05, 0.12)})
    glints = []
    for k in range(60):
        o = orb(f"glint{k}", disc_s, parent=None)
        o.hide_render = True
        glints.append(o)

    cd = bpy.data.cameras.new("cam")
    cd.lens = LENS
    cd.sensor_width = 36
    cd.sensor_fit = "HORIZONTAL"
    cd.dof.use_dof = True
    cd.clip_start = 0.05
    cam = bpy.data.objects.new("cam", cd)
    sc.collection.objects.link(cam)
    sc.camera = cam
    aim = bpy.data.objects.new("aim", None)
    sc.collection.objects.link(aim)
    c = cam.constraints.new("TRACK_TO")
    c.target = aim
    c.track_axis = "TRACK_NEGATIVE_Z"
    c.up_axis = "UP_Y"
    for b in [b["o"] for b in bokeh] + [m["o"] for m in motes] + glints:
        cr = b.constraints.new("COPY_ROTATION")
        cr.target = cam

    # night sky: deep blue gradient with faint stars (world)
    w = sc.world or bpy.data.worlds.new("world")
    sc.world = w
    w.use_nodes = True
    nt = w.node_tree
    bg = nt.nodes["Background"]
    tc = node(nt, "ShaderNodeTexCoord")
    sep = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    ramp = node(nt, "ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[0].color = (0.0015, 0.003, 0.008, 1)
    ramp.color_ramp.elements[1].position = 0.75
    ramp.color_ramp.elements[1].color = (0.004, 0.009, 0.024, 1)
    mr = node(nt, "ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = -1.0
    mr.inputs["From Max"].default_value = 1.0
    nt.links.new(sep.outputs["Z"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], ramp.inputs["Fac"])
    vor = node(nt, "ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 160.0
    nt.links.new(tc.outputs["Generated"], vor.inputs["Vector"])
    st = node(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    st.inputs["From Min"].default_value = 0.0
    st.inputs["From Max"].default_value = 0.09
    st.inputs["To Min"].default_value = 1.0
    st.inputs["To Max"].default_value = 0.0
    nt.links.new(vor.outputs["Distance"], st.inputs["Value"])
    sel = node(nt, "ShaderNodeMath", operation="GREATER_THAN")    # keep about 1 cell in 6
    sel.inputs[1].default_value = 0.83
    sepc = node(nt, "ShaderNodeSeparateColor")
    nt.links.new(vor.outputs["Color"], sepc.inputs[0])
    nt.links.new(sepc.outputs[0], sel.inputs[0])
    m1 = node(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(st.outputs["Result"], m1.inputs[0])
    nt.links.new(sel.outputs[0], m1.inputs[1])
    m2 = node(nt, "ShaderNodeMath", operation="MULTIPLY")
    m2.inputs[1].default_value = 0.45
    nt.links.new(m1.outputs[0], m2.inputs[0])
    mix = node(nt, "ShaderNodeMix", data_type="RGBA", blend_type="ADD")
    mix.inputs["Factor"].default_value = 1.0
    nt.links.new(ramp.outputs["Color"], mix.inputs["A"])
    sc_ = node(nt, "ShaderNodeCombineColor")
    nt.links.new(m2.outputs[0], sc_.inputs[0])
    nt.links.new(m2.outputs[0], sc_.inputs[1])
    nt.links.new(m2.outputs[0], sc_.inputs[2])
    nt.links.new(sc_.outputs[0], mix.inputs["B"])
    nt.links.new(mix.outputs["Result"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 1.0
    return {"flakes": flakes, "rig": rig, "lights": lights, "halos": halos, "bokeh": bokeh, "motes": motes,
            "glints": glints, "cam": cam, "aim": aim}


# ------------------------------------------------------------------ layout of the ladder
def slots():
    """x and z of each stage in the final view: a gentle smile-shaped arc, small on the left, big on the right."""
    sarc = [0.0]
    for i in range(NST - 1):
        sarc.append(sarc[-1] + R[i] + R[i + 1] + 0.25 + 0.06 * R[i])
    th = math.radians(ARC_DEG)
    rad = sarc[-1] / th
    X, Z = [], []
    for i in range(NST):
        ph = sarc[i] / rad - th / 2
        X.append(rad * math.sin(ph))
        Z.append(rad * (1 - math.cos(ph)))
    left = min(x - r for x, r in zip(X, R))
    right = max(x + r for x, r in zip(X, R))
    return X, Z, 0.5 * (left + right), right - left


ARC_DEG = 150.0
XS, ZS, XC, WROW = slots()
ZC = 0.5 * (max(z + r for z, r in zip(ZS, R)) + min(z - r for z, r in zip(ZS, R)))
HROW = max(z + r for z, r in zip(ZS, R)) - min(z - r for z, r in zip(ZS, R))


# ------------------------------------------------------------------ animation state
def bob(t):
    return 0.035 * math.sin(2 * math.pi * t / 3.0)


def turn_angles(t):
    """(yaw, extra tilt, in-plane spin) of the hero flake in A..C. The turn sweeps through the glint pose at T_GLINT."""
    yaw = math.radians(7) * math.sin(2 * math.pi * t / 6.5)
    tilt = math.radians(3) * math.sin(2 * math.pi * t / 4.1 + 0.5)
    spin = -0.22 * t                                        # slow drift of the in-plane angle (rad)
    if t >= TL.T_TURN0:
        x = clamp((t - TL.T_TURN0) / (TL.T_TURN1 - TL.T_TURN0))
        # yaw: rest -> glint pose (-GY) at the middle -> past it -> back near rest by the end
        yaw += GY * math.sin(math.pi * ease(x)) * (1.0 if x < 0.5 else 1.0)
        tilt += GT * math.sin(math.pi * ease(x))
        spin -= (math.pi / 3) * ease(x)                     # one sixth of a turn (looks the same, reads as a turn)
    return yaw, tilt, spin


GY, GT = math.radians(-26), math.radians(14)              # glint pose offsets (key light is aimed for this pose)


def orient(yaw, tilt, spin):
    """flake built in XY (normal +Z) -> faces the camera (-Y), the top leans back by TILT0 + tilt."""
    return (Matrix.Rotation(yaw, 4, "Z") @ Matrix.Rotation(math.radians(90) - TILT0 - tilt, 4, "X")
            @ Matrix.Rotation(spin, 4, "Z"))


def flake_states(t):
    """per stage: None (hidden) or dict(loc, rot matrix, scale)."""
    st = [None] * NST
    if t < TL.T_D0:
        k = TL.landed(t)
        s = 1.0
        if k >= 1:
            p = (t - TL.T_LAND[k - 1]) / TL.G_DUR
            s = lerp(R[k - 1] / R[k], 1.0, back_out(p, 1.0))
        yaw, tilt, spin = turn_angles(t)
        st[k] = {"loc": Vector((0.0, 0.0, bob(t) * R[k])), "rot": orient(yaw, tilt, spin), "s": s}
        return st
    # D: the big flake drifts to the right end of the row; the 14 inner stages leave its centre, largest first
    e = ease((t - TL.T_D0) / (TL.T_D1 - TL.T_D0))
    y0, t0_, s0 = turn_angles(TL.T_D0 - 1e-4)
    big_spin = s0 - 0.18 * (t - TL.T_D0)
    loc0 = Vector((0.0, 0.0, bob(TL.T_D0) * R[-1]))
    big = Vector((XS[-1], 0.0, ZS[-1]))
    st[-1] = {"loc": loc0.lerp(big, e), "rot": orient(lerp(y0, 0.0, e), lerp(t0_, 0.0, e), big_spin), "s": 1.0}
    for i in range(NST - 1):
        kk = NST - 2 - i
        t0 = TL.T_OUT[kk]
        if t < t0:
            continue
        p = clamp((t - t0) / TL.OUT_DUR)
        q = ease(p)
        start = Vector((XS[-1], -0.25 - 0.02 * i, ZS[-1]))
        end = Vector((XS[i], 0.0, ZS[i]))
        pos = start.lerp(end, q)
        pos.y += -2.0 * math.sin(math.pi * q)              # out toward the camera, then back into the arc
        pos.z += 0.6 * math.sin(math.pi * q)
        spin = 0.6 * i - 0.25 * (t - t0) - (2 * math.pi / 3) * q
        sc = lerp(0.6, 1.0, ease_out(p / 0.5))
        st[i] = {"loc": pos, "rot": orient(math.radians(4) * math.sin(0.9 * t + i), math.radians(3) * math.sin(0.7 * t + 2 * i), spin),
                 "s": sc}
        u = (t - t0 - TL.OUT_DUR) / 0.3
        if 0 <= u < 1:
            st[i]["s"] *= 1 + 0.06 * math.sin(math.pi * u) * (1 - u)
    # last big moment: every flake breathes once, the largest most
    u = (t - TL.T_FINAL) / 0.45
    if 0 <= u < 1:
        for i in range(NST):
            if st[i] is not None:
                st[i]["s"] *= 1 + (0.03 + 0.04 * i / (NST - 1)) * math.sin(math.pi * u) * (1 - u)
    return st


CAM_TAU = 0.45


def r_display(t):
    """radius the camera frames in A..C: follows each growth with a lag, so each new stage first looks bigger."""
    r = R[0]
    for j in range(NST - 1):
        if t > TL.T_LAND[j]:
            r += (R[j + 1] - R[j]) * (1 - math.exp(-(t - TL.T_LAND[j]) / CAM_TAU))
    return r


def camera_pose(t):
    """(target, distance, azimuth deg, elevation deg, fstop, rig size)."""
    def pose_abc(tt):
        r = r_display(tt)
        if tt < 6.0:
            f = lerp(0.36, 0.44, ease(tt / 6.0))           # flake diameter / frame height; slow push in
            az = lerp(-14, -6, ease(tt / 6.0))
        elif tt < TL.T_TURN1:
            x = (tt - 6.0) / (TL.T_TURN1 - 6.0)
            f, az = lerp(0.44, 0.50, ease(x)), lerp(-6, 4, ease(x))
        else:
            f, az = 0.50, 4.0
        d = 2 * r / (f * 2 * TANV)
        return Vector((0.0, 0.0, bob(tt) * r)), d, az, 5.0, 2.2, r

    if t < TL.T_D0:
        return pose_abc(t)
    tg0, d0, az0, el0, fs0, s0 = pose_abc(TL.T_D0 - 1e-3)
    d1 = max(WROW * 1.13 / (2 * TANH), HROW * 1.20 / (2 * TANV))
    x = ease((t - TL.T_D0) / (TL.T_D1 - TL.T_D0 + 0.3))
    push = 1 - 0.06 * ease((t - TL.T_D1 - 1.0) / (TL.T_FADE1 - TL.T_D1 - 1.0))
    tgt = tg0.lerp(Vector((XC, 0.0, ZC)), x)
    size1 = d1 * 2 * TANV / 4.0                          # same rig size per frame height as in A..C
    return tgt, lerp(d0, d1 * push, x), lerp(az0, 0.0, x), lerp(el0, 3.0, x), lerp(fs0, 3.0, x), lerp(s0, size1, x)


KEY_DIR = None


def key_dir():
    """direction from the flake to the key light so that the glint pose mirrors it into the camera."""
    global KEY_DIR
    if KEY_DIR is None:
        tgt, dist, az, el, _, _ = camera_pose(TL.T_GLINT)
        a, e = math.radians(az), math.radians(el)
        v = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))      # flake -> camera
        yaw, tilt, spin = turn_angles(TL.T_GLINT)
        n = (orient(yaw, tilt, spin).to_3x3() @ Vector((0, 0, 1))).normalized()
        if n.dot(v) < 0:
            n = -n
        KEY_DIR = (2 * n.dot(v) * n - v).normalized()
    return KEY_DIR


def glint_events():
    """(time, stage, tip list in flake coords, size, strength): growth sparkles, intro twinkles, the final flash."""
    ev = []
    rnd = random.Random(5)
    for j, tl in enumerate(TL.T_LAND):
        k = j + 1
        tips = FL[k]["new_tips"]
        arm = [p for p in tips if p[2] == 0] or [[R[k] * math.cos(math.pi / 2 + a * math.pi / 3),
                                                  R[k] * math.sin(math.pi / 2 + a * math.pi / 3), 0] for a in range(6)]
        rest = [p for p in tips if p[2] > 0]
        rnd.shuffle(rest)
        pick = arm[:6] + rest[:2]
        ev.append((tl, k, pick, 0.15 * R[k] ** 0.8, 0.9))
    for n, tt in enumerate(TL.T_TWINKLE):
        a = math.pi / 2 + (2 * n + 1) * math.pi / 3
        ev.append((tt, 0, [[R[0] * math.cos(a), R[0] * math.sin(a), 0]], 0.30, 1.1))
    ev.append((TL.T_GLINT, -1, [[0.0, 0.0, 0]], 0.9 * R[-1] ** 0.8, 0.7))
    ev.append((TL.T_FINAL, NST - 1, [[0.0, 0.0, 0]] + [[R[-1] * math.cos(math.pi / 2 + a * math.pi / 3),
                                                        R[-1] * math.sin(math.pi / 2 + a * math.pi / 3), 0] for a in range(6)],
               0.42, 1.3))
    return ev


GLINT_EV = glint_events()
GLINT_LIFE = 0.45


# ------------------------------------------------------------------ per frame
def apply(S, t):
    st = flake_states(t)
    for i, f in enumerate(S["flakes"]):
        s = st[i]
        f["o"].hide_render = s is None
        f["o"].hide_viewport = s is None
        if s is None:
            continue
        M = Matrix.Translation(s["loc"]) @ s["rot"]
        f["hold"].matrix_world = M
        f["o"].scale = (s["s"], s["s"], 1.0)

    tgt, dist, az, el, fstop, size = camera_pose(t)
    a, e = math.radians(az), math.radians(el)
    cam, aim = S["cam"], S["aim"]
    aim.location = tgt
    cam.location = (tgt[0] + dist * math.sin(a) * math.cos(e), tgt[1] - dist * math.cos(a) * math.cos(e),
                    tgt[2] + dist * math.sin(e))
    cam.data.dof.focus_distance = max(0.1, dist)
    cam.data.dof.aperture_fstop = fstop * size
    rig = S["rig"]
    rig.location = tgt
    rig.scale = (size, size, size)
    key = S["lights"]["key"][0]
    key.location = key_dir() * 5.0
    light_in = 0.8 + 0.2 * ease(t / 1.5)
    glow_in = 0.8 + 0.2 * ease(t / 2.0)
    for name, (o, e0) in S["lights"].items():
        o.data.energy = e0 * size * size * light_in
    for o, k in S["halos"]:
        o.color = (*o.color[:3], k * glow_in)
    for b in S["bokeh"]:
        x, y, z = b["p"]
        zz = ((z - b["fall"] * t + 4.0) % 8.5) - 4.0
        b["o"].location = (x + 0.15 * math.sin(0.3 * t + b["ph"]), y, zz)
        b["o"].scale = (b["r"],) * 3
        tw = 0.75 + 0.25 * math.sin(b["w"] * t * 2.0 + b["ph"])
        edge = clamp((4.0 - abs(zz)) / 0.8)                 # fade in and out at the wrap
        b["o"].color = (*b["c"], b["k"] * tw * glow_in * edge)
    for m_ in S["motes"]:
        x, y, z = m_["p"]
        L = m_["L"]
        zz = ((z + 1.6 * L - m_["v"] * L * t) % (3.2 * L)) - 1.6 * L      # snow falls slowly
        edge = clamp((1.6 * L - abs(zz)) / (0.3 * L))
        m_["o"].location = (x + 0.08 * L * math.sin(0.6 * t + m_["ph"]), y + 0.05 * L * math.cos(0.5 * t + m_["ph"]), zz)
        m_["o"].scale = (m_["r"],) * 3
        m_["o"].color = (0.80, 0.90, 1.0, 1.6 * (0.4 + 0.6 * (0.5 + 0.5 * math.sin(1.3 * t + m_["ph"]))) * glow_in * edge)
    # glints
    act = []
    for tt, k, tips, sz, stren in GLINT_EV:
        u = (t - tt + 0.04) / GLINT_LIFE
        if not (0 <= u < 1):
            continue
        if k == -1:
            k_ = TL.landed(t)
            M = S["flakes"][k_]["hold"].matrix_world
        else:
            if st[k] is None:
                continue
            M = S["flakes"][k]["hold"].matrix_world @ Matrix.Diagonal((st[k]["s"], st[k]["s"], 1, 1))
        for p in tips:
            act.append((M @ Vector((p[0], p[1], 0.0)), sz, stren, u, k))
    gl = S["glints"]
    for n, o in enumerate(gl):
        if n >= len(act):
            o.hide_render = True
            continue
        pos, sz, stren, u, k = act[n]
        env = (1 - u) ** 1.6 * min(1.0, u / 0.12 + 0.3)
        o.hide_render = False
        to_cam = (Vector(cam.location) - pos).normalized()
        o.location = pos + to_cam * 0.08 * sz
        s_ = sz * (0.55 + 0.45 * ease_out(u / 0.3))
        o.scale = (s_, s_, s_)
        o.color = (0.88, 0.94, 1.0, 14.0 * stren * env)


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
    cy.transmission_bounces = 8
    cy.glossy_bounces = 4
    cy.diffuse_bounces = 2
    cy.volume_bounces = 0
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
        print(f"wrote {path} {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
