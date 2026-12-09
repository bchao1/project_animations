"""Snowflake teaser: Blender (bpy 4.5) scene + per-frame animation + render. No text on screen.

Run with the bpy venv:
  LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib /home/bchao/bulk/envs/bpy45/bin/python scene.py \
      --mode preview|final --times 0,6.2,12 | --frames 0:1200 [--stride 2] [--out DIR] [--device CPU|GPU]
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
import flake as FL  # noqa: E402
import timeline as TL  # noqa: E402

LENS = 85.0
TANV = math.tan(math.atan(18.0 * 9 / 16 / LENS))
TANH = 18.0 / LENS
GRID_N = int(os.environ.get("GRID_N", "1301"))
ZSCALE = 1.6                     # thickness exaggeration (reads better through refraction)
ARM_UP = math.radians(90)        # one arm points up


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


# ------------------------------------------------------------------ state over time
def R_of(t):
    """true radius of the main flake (latent side / 64); each growth eases over one eighth into its beat."""
    R = TL.SIZES[0] / 64.0
    for j, tl in enumerate(TL.T_LAND):
        R += (TL.SIZES[j + 1] - TL.SIZES[j]) / 64.0 * ease_out((t - (tl - TL.G_DUR)) / TL.G_DUR)
    return R


def main_state(t):
    R = R_of(t)
    sharp = ease((t - 0.3) / 3.4)
    st = FL.stage(64 * R, sharp)
    # after the last growth the finest frost still finishes (steps 47..48)
    if t > TL.T_LAND[-1] - TL.G_DUR:
        fin = ease((t - TL.T_LAND[-1] + TL.G_DUR) / (TL.T_FROST1 - TL.T_LAND[-1] + TL.G_DUR))
        st["g4"] = max(st["g4"], fin)
        st["g5"] = max(st["g5"], fin)
    return st


_TS = np.arange(0, TL.DUR + 1, 1 / 600.0)
_RS = np.array([R_of(t) for t in _TS])
_RD = np.empty_like(_RS)
_RD[0] = _RS[0]
for _k in range(1, len(_TS)):
    _RD[_k] = _RD[_k - 1] + (_RS[_k] - _RD[_k - 1]) * (1 - math.exp(-(1 / 600.0) / 0.42))


def R_disp(t):
    """radius the camera frames: follows the true radius with a 0.42 s lag, so each growth reads."""
    return float(np.interp(t, _TS, _RD))


# ladder slots (left of the main flake at x = 0), centred at z = 0
LR = [n / 64.0 for n in TL.LADDER] + [4.0]


def slots():
    X = [0.0] * 5
    for i in range(3, -1, -1):
        X[i] = X[i + 1] - (LR[i + 1] + 0.45 + 0.08 * LR[i] + LR[i])
    left, right = X[0] - LR[0], X[4] + LR[4]
    return X, 0.5 * (left + right), right - left


XS, XC, WROW = slots()


def turn_of(t):
    """yaw of the main flake (deg): the slow turn in C, back to a three-quarter rest for the ladder."""
    a = 62.0 * ease((t - TL.T_TURN0) / (TL.T_TURN1 - TL.T_TURN0))
    a -= 44.0 * ease((t - TL.T_TURN1) / 1.6)
    return a + 3.0 * math.sin(2 * math.pi * t / 6.0)


def camera_pose(t):
    """(target xyz, distance, azimuth deg, elevation deg, fstop, rig size)."""
    def pose_abc(tt):
        R = R_disp(tt)
        if tt < TL.T_A1:
            fr = lerp(0.34, 0.42, ease(tt / TL.T_A1))
            az = lerp(-14, -6, ease(tt / TL.T_A1))
        elif tt < TL.T_TURN0:
            x = (tt - TL.T_A1) / (TL.T_TURN0 - TL.T_A1)
            fr, az = lerp(0.42, 0.74, ease(x)), lerp(-6, 5, ease(x))
        else:
            x = (tt - TL.T_TURN0) / (TL.T_CAM0 - TL.T_TURN0)
            fr, az = lerp(0.74, 0.70, ease(x)), lerp(5, 8, ease(x))
        d = R / (fr * TANV)
        return (0.0, 0.0, 0.0), d, az, 5.0, 2.0, R

    if t < TL.T_CAM0:
        return pose_abc(t)
    (tx0, ty0, tz0), d0, az0, el0, fs0, s0 = pose_abc(TL.T_CAM0 - 1e-3)
    d1 = WROW * 1.10 / (2 * TANH)
    x = ease((t - TL.T_CAM0) / (TL.T_CAM1 - TL.T_CAM0))
    push = 1 - 0.04 * ease((t - TL.T_CAM1) / (TL.DUR - TL.T_CAM1))
    return (lerp(tx0, XC, x), 0.0, lerp(tz0, 0.25, x)), lerp(d0, d1 * push, x), lerp(az0, 0.0, x), \
        lerp(el0, 4.0, x), lerp(fs0, 6.0, x), lerp(s0, 4.6, x)


def cam_loc(t):
    tgt, dist, az, el, _, _ = camera_pose(t)
    a, e = math.radians(az), math.radians(el)
    return Vector((tgt[0] + dist * math.sin(a) * math.cos(e), tgt[1] - dist * math.cos(a) * math.cos(e),
                   tgt[2] + dist * math.sin(e)))


def flake_matrix(x, z, yaw_deg, tilt_deg, spin_deg):
    """world matrix of a flake: plate in the XZ plane facing -Y, yaw about world Z, a small forward tilt, spin about
    its own normal."""
    return (Matrix.Translation((x, 0, z)) @ Matrix.Rotation(math.radians(yaw_deg), 4, "Z")
            @ Matrix.Rotation(math.radians(90 + tilt_deg), 4, "X") @ Matrix.Rotation(ARM_UP + math.radians(spin_deg), 4, "Z"))


def main_pose(t):
    spin = 4.0 * math.sin(2 * math.pi * t / 9.0) + 6.0 * ease((t - TL.T_TURN0) / 4.0)
    tilt = -8.0 + 2.0 * math.sin(2 * math.pi * t / 5.0)
    z = 0.03 * R_disp(t) * math.sin(2 * math.pi * t / 4.0)
    return flake_matrix(0.0, z, turn_of(t), tilt, spin)


def ladder_pose(i, t):
    """None (not yet in view) or world matrix of ladder flake i."""
    tl = TL.T_LADDER[i]
    p = (t - (tl - TL.FALL)) / TL.FALL
    if p < 0:
        return None
    e = ease_out(p)
    drop = 9.0 * (1 - e)
    sway = 0.5 * LR[i] * (1 - e) * math.sin(5.0 * p + i)
    z = drop + 0.03 * LR[i] * math.sin(2 * math.pi * t / 4.0 + 1.3 * i)
    yaw = 18.0 + 40.0 * (1 - e) + 3.0 * math.sin(2 * math.pi * t / 6.0 + i)
    spin = 25.0 * (1 - e) * (1 if i % 2 else -1) + 3.0 * math.sin(2 * math.pi * t / 7.0 + i)
    return flake_matrix(XS[i] + sway, z, yaw, -8.0, spin)


# ------------------------------------------------------------------ materials
def node(nt, kind, **kw):
    n = nt.nodes.new(kind)
    for k, v in kw.items():
        setattr(n, k, v)
    return n


def mat_ice():
    m = bpy.data.materials.new("ice")
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (0.86, 0.94, 1.0, 1)
    p.inputs["Transmission Weight"].default_value = 1.0
    p.inputs["IOR"].default_value = 1.31
    p.inputs["Roughness"].default_value = 0.025
    p.inputs["Specular IOR Level"].default_value = 0.6
    # thin parts (rims, frost needles) turn a little milky white, as real frost does
    at = node(nt, "ShaderNodeAttribute", attribute_name="thk", attribute_type="GEOMETRY")
    mr = node(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    mr.inputs["From Min"].default_value = 0.0
    mr.inputs["From Max"].default_value = 0.05
    mr.inputs["To Min"].default_value = 0.32
    mr.inputs["To Max"].default_value = 0.0
    nt.links.new(at.outputs["Fac"], mr.inputs["Value"])
    df = node(nt, "ShaderNodeBsdfPrincipled")
    df.inputs["Base Color"].default_value = (0.80, 0.90, 1.0, 1)
    df.inputs["Roughness"].default_value = 0.45
    df.inputs["Subsurface Weight"].default_value = 0.0
    mix = node(nt, "ShaderNodeMixShader")
    nt.links.new(mr.outputs["Result"], mix.inputs[0])
    nt.links.new(p.outputs[0], mix.inputs[1])
    nt.links.new(df.outputs[0], mix.inputs[2])
    out = nt.nodes["Material Output"]
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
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
    """four-point star glint on a 2x2 plane: a soft core plus two thin rays; emission = obj colour * alpha."""
    m = bpy.data.materials.new("star")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    out = nt.nodes["Material Output"]
    tc = node(nt, "ShaderNodeTexCoord")
    sep = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs[0])

    def m1(op, a, b=None, v=None):
        n = node(nt, "ShaderNodeMath", operation=op)
        if isinstance(a, float):
            n.inputs[0].default_value = a
        else:
            nt.links.new(a, n.inputs[0])
        if b is not None:
            if isinstance(b, float):
                n.inputs[1].default_value = b
            else:
                nt.links.new(b, n.inputs[1])
        return n.outputs[0]
    ax, ay = m1("ABSOLUTE", sep.outputs["X"]), m1("ABSOLUTE", sep.outputs["Y"])

    def ray(u, v):          # along u, thin in v
        along = m1("POWER", m1("MAXIMUM", m1("SUBTRACT", 1.0, u), 0.0), 3.0)
        thin = m1("POWER", m1("MAXIMUM", m1("SUBTRACT", 1.0, m1("MULTIPLY", v, 22.0)), 0.0), 2.0)
        return m1("MULTIPLY", along, thin)
    r = m1("SQRT", m1("ADD", m1("MULTIPLY", ax, ax), m1("MULTIPLY", ay, ay)))
    core = m1("POWER", m1("MAXIMUM", m1("SUBTRACT", 1.0, m1("MULTIPLY", r, 3.2)), 0.0), 2.5)
    tot = m1("ADD", m1("ADD", ray(ax, ay), ray(ay, ax)), m1("MULTIPLY", core, 1.6))
    oi = node(nt, "ShaderNodeObjectInfo")
    mul = m1("MULTIPLY", tot, oi.outputs["Alpha"])
    em = node(nt, "ShaderNodeEmission")
    nt.links.new(oi.outputs["Color"], em.inputs["Color"])
    nt.links.new(mul, em.inputs["Strength"])
    tr = node(nt, "ShaderNodeBsdfTransparent")
    add = node(nt, "ShaderNodeAddShader")
    nt.links.new(tr.outputs[0], add.inputs[0])
    nt.links.new(em.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], out.inputs["Surface"])
    return m


# ------------------------------------------------------------------ meshes
def set_mesh(me, V, F, T):
    me.clear_geometry()
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.ravel())
    me.loops.add(F.size)
    me.loops.foreach_set("vertex_index", F.ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set("loop_start", np.arange(0, F.size, 4, dtype=np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(F), bool))
    at = me.attributes.get("thk") or me.attributes.new("thk", "FLOAT", "POINT")
    at.data.foreach_set("value", T.astype(np.float32))
    me.update()


def flake_mesh(name, st, grid):
    h = grid.height(FL.wedge_height(st))
    V, F, T = FL.mesh_arrays(grid, h, ZSCALE)
    me = bpy.data.meshes.new(name)
    set_mesh(me, V, F, T)
    return me


# ------------------------------------------------------------------ scene
def build():
    sc = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    ice = mat_ice()
    grid = FL.Grid(GRID_N, 4.12)
    me = bpy.data.meshes.new("flake")
    me.materials.append(ice)
    main = bpy.data.objects.new("flake", me)
    sc.collection.objects.link(main)
    ladder = []
    for i, n in enumerate(TL.LADDER):
        r = n / 64.0
        g = FL.Grid(max(161, int(GRID_N * r / 4.0) | 1), r * 1.03 + 0.02)
        st = FL.stage(n, 1.0)
        mel = flake_mesh(f"lad{i}", st, g)
        mel.materials.append(ice)
        o = bpy.data.objects.new(f"lad{i}", mel)
        sc.collection.objects.link(o)
        ladder.append(o)

    rig = bpy.data.objects.new("rig", None)
    sc.collection.objects.link(rig)

    def area(name, loc, size, color, energy, parent=rig, aim=(0, 0, 0)):
        ld = bpy.data.lights.new(name, "AREA")
        ld.size = size
        ld.color = color
        ld.energy = energy
        ld.shape = "DISK"
        o = bpy.data.objects.new(name, ld)
        sc.collection.objects.link(o)
        if parent is not None:
            o.parent = parent
        o.location = loc
        d = Vector(aim) - Vector(loc)
        o.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        return o
    # in rig units (rig scale = flake radius): key front-left-top, cool back rims, a soft fill
    lights = {
        "key": (area("key", (-2.2, -3.0, 2.6), 1.6, (0.92, 0.96, 1.0), 110), 110),
        "rimL": (area("rimL", (-2.8, 2.4, 1.2), 1.0, (0.55, 0.75, 1.0), 260), 260),
        "rimR": (area("rimR", (2.8, 2.2, -0.6), 1.0, (0.70, 0.85, 1.0), 220), 220),
        "warm": (area("warm", (2.6, -2.0, 2.2), 0.7, (1.0, 0.82, 0.62), 60), 60),
        "fill": (area("fill", (0.5, -3.5, -1.6), 3.0, (0.30, 0.45, 0.80), 25), 25),
    }

    bpy.ops.mesh.primitive_plane_add(size=2)
    disc = bpy.context.object.data
    bpy.data.objects.remove(bpy.context.object, do_unlink=True)
    disc_b = disc.copy()
    disc_b.materials.append(mat_glow("bokeh", 0.72, 1.0))
    disc_d = disc.copy()
    disc_d.materials.append(mat_glow("dust", 0.0, 1.0, gauss=True))
    disc_h = disc.copy()
    disc_h.materials.append(mat_glow("halo", 0.0, 1.0, gauss=True))
    disc_s = disc.copy()
    disc_s.materials.append(mat_star())
    rnd = random.Random(11)

    def orb(name, me_):
        o = bpy.data.objects.new(name, me_)
        sc.collection.objects.link(o)
        o.parent = rig
        o.visible_shadow = False
        o.visible_diffuse = False
        o.visible_glossy = False
        return o
    halo = orb("halo", disc_h)                      # deep blue glow behind the flake (it refracts through the ice)
    halo.location = (0.0, 6.0, 0.0)
    halo.rotation_euler = (math.radians(90), 0, 0)
    halo.scale = (9.0, 6.5, 1)
    halo.color = (0.05, 0.16, 0.48, 0.9)
    halo2 = orb("halo2", disc_h)
    halo2.location = (0.4, 5.5, 0.4)
    halo2.rotation_euler = (math.radians(90), 0, 0)
    halo2.scale = (3.0, 2.4, 1)
    halo2.color = (0.25, 0.50, 0.95, 0.55)
    bokeh = []
    for k in range(34):
        o = orb(f"bokeh{k}", disc_b)
        warm = k % 9 == 0
        bokeh.append({"o": o, "p": (rnd.uniform(-7.5, 7.5), rnd.uniform(6.0, 11.0), rnd.uniform(-4.0, 4.0)),
                      "r": rnd.uniform(0.12, 0.38), "ph": rnd.uniform(0, 6.28), "w": rnd.uniform(0.3, 1.0),
                      "c": (1.0, 0.72, 0.45) if warm else rnd.choice([(0.55, 0.72, 1.0), (0.70, 0.85, 1.0),
                                                                        (0.40, 0.58, 1.0), (0.85, 0.92, 1.0)]),
                      "k": rnd.uniform(0.3, 0.9) * (0.7 if warm else 1.0)})
    dust = []
    for k in range(170):
        L = (1.0, 2.0, 4.0)[k % 3]
        o = bpy.data.objects.new(f"dust{k}", disc_d)
        sc.collection.objects.link(o)
        o.visible_shadow = False
        o.visible_diffuse = False
        o.visible_glossy = False
        dust.append({"o": o, "L": L, "p": (rnd.uniform(-3.0, 3.0) * L, rnd.uniform(-1.6, 3.0) * L, rnd.uniform(-1.2, 1.2) * L),
                     "r": rnd.uniform(0.010, 0.022) * L ** 0.8, "ph": rnd.uniform(0, 6.28), "v": rnd.uniform(0.03, 0.08)})
    stars = []
    for k in range(36):
        o = bpy.data.objects.new(f"star{k}", disc_s)
        sc.collection.objects.link(o)
        o.visible_shadow = False
        o.visible_diffuse = False
        o.visible_glossy = False
        o.visible_transmission = False
        stars.append(o)
    # glint lights: placed so the plate mirrors them into the camera at the two light-catch beats of the turn
    glints = []
    for k, tg in enumerate(TL.T_GLINT):
        M = main_pose(tg)
        nrm = (M.to_3x3() @ Vector((0, 0, 1))).normalized()
        c = M.translation
        v = (cam_loc(tg) - c).normalized()
        if nrm.dot(v) < 0:
            nrm = -nrm
        r = 2 * nrm.dot(v) * nrm - v
        pos = c + r * 14.0
        o = area(f"glint{k}", tuple(pos), 2.2, (0.9, 0.95, 1.0), 0.0, parent=None, aim=tuple(c))
        glints.append((o, tg))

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
    for b in bokeh:
        cr = b["o"].constraints.new("COPY_ROTATION")
        cr.target = cam
    for m_ in dust:
        cr = m_["o"].constraints.new("COPY_ROTATION")
        cr.target = cam
    for o in stars:
        cr = o.constraints.new("COPY_ROTATION")
        cr.target = cam

    w = sc.world or bpy.data.worlds.new("world")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.004, 0.008, 0.022, 1)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
    return {"main": main, "grid": grid, "ladder": ladder, "rig": rig, "lights": lights, "halo": [(halo, 0.9), (halo2, 0.55)],
            "bokeh": bokeh, "dust": dust, "stars": stars, "glints": glints, "cam": cam, "aim": aim, "key": None}


# ------------------------------------------------------------------ sparkle events
def tips_world(M, R, k_list=range(6)):
    out = []
    for k in k_list:
        a = math.radians(60 * k)
        out.append(M @ Vector((0.97 * R * math.cos(a), 0.97 * R * math.sin(a), 0.0)))
    return out


def star_events(t):
    """list of (world position, size, strength) for the glints at time t."""
    ev = []
    # growth landings: two or three tips flash briefly
    for j, tl in enumerate(TL.T_LAND):
        u = (t - tl) / 0.45
        if 0 <= u < 1:
            M = main_pose(tl)
            R = TL.SIZES[j + 1] / 64.0
            ks = [(j * 2 + 1) % 6, (j * 2 + 4) % 6] + ([j % 6] if j > 8 else [])
            for p in tips_world(M, R, ks):
                ev.append((p, 0.16 * R_disp(t) ** 0.9, 7.0 * (1 - u) ** 1.6))
    # light catches in the turn: a few glints on the frost, on the beat
    for k, tg in enumerate(TL.T_GLINT):
        u = (t - tg + 0.06) / 0.6
        if 0 <= u < 1:
            M = main_pose(t)
            rnd = random.Random(100 + k)
            for q in range(7):
                a = math.radians(rnd.uniform(0, 360))
                rr = rnd.uniform(0.6, 3.8)
                p = M @ Vector((rr * math.cos(a), rr * math.sin(a), 0.0))
                env = math.sin(math.pi * clamp(u * 1.4 - 0.06 * q))
                ev.append((p, 0.20 * 4.0, 6.0 * max(0.0, env)))
    # ladder landings and the final wave across the row (small to big)
    for i, tl in enumerate(TL.T_LADDER):
        u = (t - tl) / 0.45
        if 0 <= u < 1:
            M = ladder_pose(i, tl)
            for p in tips_world(M, LR[i], [i % 6, (i + 3) % 6]):
                ev.append((p, 0.25 * LR[i] ** 0.7, 6.0 * (1 - u) ** 1.6))
    for i in range(5):
        tw = TL.T_RESOLVE + 0.06 * i
        u = (t - tw) / 0.8
        if 0 <= u < 1:
            M = main_pose(t) if i == 4 else ladder_pose(i, t)
            if M is None:
                continue
            for p in tips_world(M, LR[i], [1, 4]):
                ev.append((p, 0.32 * LR[i] ** 0.7, 7.5 * math.sin(math.pi * u) ** 0.8))
    return ev


# ------------------------------------------------------------------ per frame
_LAST = {"key": None}


def apply(S, t):
    st = main_state(t)
    key = tuple(round(st[k], 4) for k in ("R", "sharp", "g1", "g2", "g3", "g4", "g5"))
    if key != _LAST["key"]:
        h = S["grid"].height(FL.wedge_height(st))
        V, F, T = FL.mesh_arrays(S["grid"], h, ZSCALE)
        set_mesh(S["main"].data, V, F, T)
        _LAST["key"] = key
    S["main"].matrix_world = main_pose(t)
    for i, o in enumerate(S["ladder"]):
        M = ladder_pose(i, t)
        o.hide_render = M is None
        if M is not None:
            o.matrix_world = M

    tgt, dist, az, el, fstop, size = camera_pose(t)
    a, e = math.radians(az), math.radians(el)
    cam, aim = S["cam"], S["aim"]
    aim.location = tgt
    cam.location = cam_loc(t)
    cam.data.dof.focus_distance = max(0.1, dist - 0.05 * size)
    cam.data.dof.aperture_fstop = fstop * size
    rig = S["rig"]
    rig.location = tgt
    rig.scale = (size, size, size)
    light_in = 0.30 + 0.70 * ease(t / 1.8)
    glow_in = ease((t - 0.1) / 2.0)
    for name, (o, e0) in S["lights"].items():
        o.data.energy = e0 * size * size * light_in
    for o, tg in S["glints"]:
        o.data.energy = 9000.0 * ease(1 - abs(t - tg) / 0.7)
    for o, k in S["halo"]:
        o.color = (*o.color[:3], k * (0.3 + 0.7 * glow_in))
    for b in S["bokeh"]:
        x, y, z = b["p"]
        b["o"].location = (x + 0.15 * math.sin(0.3 * t + b["ph"]), y, z + 0.12 * math.sin(0.25 * t + 2 * b["ph"]))
        b["o"].scale = (b["r"],) * 3
        tw = 0.75 + 0.25 * math.sin(b["w"] * t * 2.0 + b["ph"])
        b["o"].color = (*b["c"], 1.0 * b["k"] * tw * glow_in)
    for m_ in S["dust"]:
        x, y, z = m_["p"]
        L = m_["L"]
        zz = ((z + 1.2 * L - m_["v"] * L * t) % (2.4 * L)) - 1.2 * L        # slow snowfall, fixed in the world
        m_["o"].location = (x + 0.08 * L * math.sin(0.6 * t + m_["ph"]), y + 0.05 * L * math.cos(0.5 * t + m_["ph"]), zz)
        m_["o"].scale = (m_["r"],) * 3
        m_["o"].color = (0.78, 0.88, 1.0, 1.8 * (0.35 + 0.65 * (0.5 + 0.5 * math.sin(1.3 * t + m_["ph"]))) * glow_in)
    ev = star_events(t)
    cl = cam.location
    for k, o in enumerate(S["stars"]):
        if k < len(ev):
            p, s_, k_ = ev[k]
            o.hide_render = False
            o.location = p + (cl - p).normalized() * 0.15 * s_       # just in front of the ice
            o.scale = (s_,) * 3
            o.color = (0.85, 0.93, 1.0, k_)
        else:
            o.hide_render = True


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
    cy.max_bounces = 14
    cy.glossy_bounces = 8
    cy.transmission_bounces = 14
    cy.transparent_max_bounces = 24
    cy.caustics_reflective = False
    cy.caustics_refractive = False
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
