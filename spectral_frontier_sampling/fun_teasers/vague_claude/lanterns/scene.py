"""Paper-lantern teaser: Blender (bpy 4.5) scene + per-frame animation + render. No text on screen.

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
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import timeline as TL  # noqa: E402

TEX = os.path.join(HERE, "data", "tex")
H = TL.H
NL = TL.NL
BIG = NL - 1
ZC_K = 0.80                     # lantern centre height over the water (A..C), in lantern heights
CL = 1.10                       # gap under the lanterns in the ladder (world units)
BAIL = 0.13                     # wire bail height over the top ring (lantern heights)
LENS = 70.0
TANV = math.tan(math.atan(18.0 * 9 / 16 / LENS))
TANH = 18.0 / LENS
GLOW = 1.6                      # paper emission strength at full light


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


# ------------------------------------------------------------------ geometry
NSEG = 160


def half_mesh(name, top):
    """paper half of a lantern of height 1. top: rows 0..0.5, origin at the top ring (z = -y).
    bottom: rows 0.5..1, origin at the bottom ring (z = 1 - y). Open at the ring, open at the equator."""
    nrow = TL.NRIB * 5
    y0, y1 = (0.0, 0.5) if top else (0.5, 1.0)
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    rows = []
    for k in range(nrow + 1):
        y = y0 + (y1 - y0) * k / nrow
        r = TL.prof(y)
        z = -y if top else 1.0 - y
        ring = []
        for s in range(NSEG):
            phi = -math.pi + 2 * math.pi * s / NSEG
            ring.append(bm.verts.new((r * math.sin(phi), -r * math.cos(phi), z)))
        rows.append((y, ring))
    for k in range(nrow):
        (ya, ra), (yb, rb) = rows[k], rows[k + 1]
        for s in range(NSEG):
            s2 = (s + 1) % NSEG
            f = bm.faces.new((ra[s], rb[s], rb[s2], ra[s2]))
            u0, u1 = s / NSEG, (s + 1) / NSEG
            for lp, (uu, vv) in zip(f.loops, ((u0, 1 - ya), (u0, 1 - yb), (u1, 1 - yb), (u1, 1 - ya))):
                lp[uv].uv = (uu, vv)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return me


def tube_mesh(name, pts, rad, nseg=10):
    """tube of radius rad along a polyline (open ends)."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    rings = []
    for k, p in enumerate(pts):
        p = Vector(p)
        a = Vector(pts[max(0, k - 1)])
        b = Vector(pts[min(len(pts) - 1, k + 1)])
        tng = (b - a).normalized()
        ref = Vector((0, 1, 0)) if abs(tng.y) < 0.9 else Vector((1, 0, 0))
        n1 = tng.cross(ref).normalized()
        n2 = tng.cross(n1).normalized()
        rings.append([bm.verts.new(p + rad * (math.cos(2 * math.pi * s / nseg) * n1 + math.sin(2 * math.pi * s / nseg) * n2))
                      for s in range(nseg)])
    for ra, rb in zip(rings[:-1], rings[1:]):
        for s in range(nseg):
            bm.faces.new((ra[s], rb[s], rb[(s + 1) % nseg], ra[(s + 1) % nseg]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return me


def ring_mesh(name):
    """wooden rim ring (a flattened torus) at the paper opening, lantern units, centred on the origin."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    R, rx, rz, nu, nv = TL.RO + 0.006, 0.018, 0.026, 96, 12
    vs = []
    for i in range(nu):
        a = 2 * math.pi * i / nu
        row = []
        for j in range(nv):
            b = 2 * math.pi * j / nv
            rr = R + rx * math.cos(b)
            row.append(bm.verts.new((rr * math.cos(a), rr * math.sin(a), rz * math.sin(b))))
        vs.append(row)
    for i in range(nu):
        for j in range(nv):
            bm.faces.new((vs[i][j], vs[(i + 1) % nu][j], vs[(i + 1) % nu][(j + 1) % nv], vs[i][(j + 1) % nv]))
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


def mat_paper(name, img):
    """glowing paper: emission = texture x glow value, darker at grazing angles and on the inside."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    t = node(nt, "ShaderNodeTexImage")
    t.image = img
    t.interpolation = "Cubic"
    t.name = "tex"
    nt.links.new(t.outputs["Color"], p.inputs["Base Color"])
    nt.links.new(t.outputs["Color"], p.inputs["Emission Color"])
    lw = node(nt, "ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.35
    f1 = node(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")      # 1 - 0.5 * facing
    f1.inputs[1].default_value = -0.5
    f1.inputs[2].default_value = 1.0
    nt.links.new(lw.outputs["Facing"], f1.inputs[0])
    geo = node(nt, "ShaderNodeNewGeometry")
    f2 = node(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")      # inside: 0.55
    f2.inputs[1].default_value = -0.45
    f2.inputs[2].default_value = 1.0
    nt.links.new(geo.outputs["Backfacing"], f2.inputs[0])
    gv = node(nt, "ShaderNodeValue")
    gv.name = "glow"
    gv.outputs[0].default_value = GLOW
    m1 = node(nt, "ShaderNodeMath", operation="MULTIPLY")
    m2 = node(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(f1.outputs[0], m1.inputs[0])
    nt.links.new(f2.outputs[0], m1.inputs[1])
    nt.links.new(m1.outputs[0], m2.inputs[0])
    nt.links.new(gv.outputs[0], m2.inputs[1])
    nt.links.new(m2.outputs[0], p.inputs["Emission Strength"])
    p.inputs["Roughness"].default_value = 0.8
    p.inputs["Specular IOR Level"].default_value = 0.2
    return m


def mat_plain(name, rgb, rough, coat=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*rgb, 1)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Coat Weight"].default_value = coat
    p.inputs["Coat Roughness"].default_value = 0.08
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


def mat_water():
    m = bpy.data.materials.new("water")
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (0.004, 0.006, 0.011, 1)
    p.inputs["Roughness"].default_value = 0.035
    p.inputs["IOR"].default_value = 1.33
    p.inputs["Specular IOR Level"].default_value = 0.6
    tc = node(nt, "ShaderNodeTexCoord")
    mp = node(nt, "ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.9, 3.2, 1.0)            # long ripples across the view
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nz = node(nt, "ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 1.6
    nz.inputs["Detail"].default_value = 3.0
    nz.inputs["Roughness"].default_value = 0.5
    nt.links.new(mp.outputs["Vector"], nz.inputs["Vector"])
    bp = node(nt, "ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.10
    bp.inputs["Distance"].default_value = 0.05
    nt.links.new(nz.outputs["Fac"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], p.inputs["Normal"])
    return m


# ------------------------------------------------------------------ scene
IMG = {}


def tex(name):
    if name not in IMG:
        p = os.path.join(TEX, name)
        if not os.path.exists(p):                          # preview with a partial texture set: nearest step
            base = name[:5]
            cands = sorted(f for f in os.listdir(TEX) if f.startswith(base) and f[5:7].isdigit())
            s = name[5:7]
            if s.isdigit() and cands:
                p = os.path.join(TEX, min(cands, key=lambda f: abs(int(f[5:7]) - int(s))))
        IMG[name] = bpy.data.images.load(p, check_existing=True)
    return IMG[name]


def slots():
    w = [2 * TL.RB * h for h in H]
    X = [0.0] * NL
    for i in range(NL - 2, -1, -1):
        X[i] = X[i + 1] - (w[i + 1] / 2 + 0.10 + 0.07 * H[i] + w[i] / 2)
    left, right = X[0] - w[0] / 2, X[BIG] + w[BIG] / 2
    return X, 0.5 * (left + right), right - left


XS, XC, WROW = slots()


def hook(i):
    return Vector((XS[i], 0.0, CL + H[i] * (1.0 + BAIL)))


def string_points():
    """the hanging string, right (above the big lantern) to left, sagging between the hooks."""
    hk = [hook(i) for i in range(NL)][::-1]
    start = hk[0] + Vector((7.0, 0.0, 1.6))
    end = hk[-1] + Vector((-7.0, 0.0, -0.25))
    anchors = [start] + hk + [end]
    pts = []
    for a, b in zip(anchors[:-1], anchors[1:]):
        n = 16
        dist = (b - a).length
        for k in range(n):
            u = k / n
            p = a.lerp(b, u)
            p.z -= (0.035 * dist + 0.03) * 4 * u * (1 - u)
            pts.append(p)
    pts.append(anchors[-1])
    return pts


def build():
    sc = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    me_top, me_bot = half_mesh("paper_top", True), half_mesh("paper_bot", False)
    me_ring = ring_mesh("ring")
    bail_pts = [(TL.RO * math.cos(a), 0.0, 0.012 + BAIL * math.sin(a)) for a in [math.pi * k / 40 for k in range(41)]]
    me_bail = tube_mesh("bail", bail_pts, 0.0045)
    wood = mat_plain("wood", (0.055, 0.026, 0.016), 0.38, coat=0.6)
    wire = mat_plain("wire", (0.30, 0.22, 0.14), 0.35)
    wire.node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value = 0.8
    me_ring.materials.append(wood)
    me_bail.materials.append(wire)

    emis_disc = bpy.data.meshes.new("disc")
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=1.0)
    bm.to_mesh(emis_disc)
    bm.free()
    disc_b = emis_disc.copy()
    disc_b.materials.append(mat_glow("bokeh", 0.72, 1.0))
    disc_d = emis_disc.copy()
    disc_d.materials.append(mat_glow("dust", 0.0, 1.0, gauss=True))
    disc_h = emis_disc.copy()
    disc_h.materials.append(mat_glow("halo", 0.0, 1.0, gauss=True))

    def link(o):
        sc.collection.objects.link(o)
        return o

    def soft(o):
        o.visible_shadow = False
        o.visible_diffuse = False
        o.visible_glossy = True
        return o

    lanterns = []
    for i in range(NL):
        first = f"l{i:02d}_s{TL.BORN[i]:02d}.png" if i else "l00_s00.png"
        m = mat_paper(f"paper{i}", tex(first))
        d = {"mat": m}
        for nm, me in (("top", me_top), ("bot", me_bot)):
            if len(me.materials) == 0:
                me.materials.append(m)
            o = link(bpy.data.objects.new(f"{nm}{i}", me))
            o.material_slots[0].link = "OBJECT"
            o.material_slots[0].material = m
            d[nm] = o
        d["ring_t"] = link(bpy.data.objects.new(f"ringt{i}", me_ring))
        d["ring_b"] = link(bpy.data.objects.new(f"ringb{i}", me_ring))
        d["bail"] = link(bpy.data.objects.new(f"bail{i}", me_bail))
        d["halo"] = soft(link(bpy.data.objects.new(f"lhalo{i}", disc_h)))
        lanterns.append(d)

    # water
    bpy.ops.mesh.primitive_plane_add(size=800, location=(0, 0, 0))
    water = bpy.context.object
    water.data.materials.append(mat_water())

    # the string for the ladder (static path, drawn in with the bevel factor)
    cu = bpy.data.curves.new("string", "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = 0.032
    cu.bevel_resolution = 2
    cu.use_fill_caps = True
    cu.bevel_factor_mapping_end = "SPLINE"
    sp = cu.splines.new("POLY")
    pts = string_points()
    sp.points.add(len(pts) - 1)
    for p_, q in zip(sp.points, pts):
        p_.co = (q.x, q.y, q.z, 1.0)
    string = link(bpy.data.objects.new("string", cu))
    cu.materials.append(mat_plain("thread", (0.85, 0.62, 0.40), 0.45))

    rig = link(bpy.data.objects.new("rig", None))

    def orb(name, me):
        o = soft(link(bpy.data.objects.new(name, me)))
        o.parent = rig
        return o

    # big soft glows behind the subject (night mist, a warm far shore low on the horizon)
    halo = orb("mist", disc_h)
    halo.location = (0.0, 9.0, 1.0)
    halo.rotation_euler = (math.radians(90), 0, 0)
    halo.scale = (17, 9, 1)
    halo.color = (0.03, 0.055, 0.13, 0.55)
    halo2 = orb("shore", disc_h)
    halo2.location = (-2.5, 10.0, -0.6)
    halo2.rotation_euler = (math.radians(90), 0, 0)
    halo2.scale = (9.0, 1.6, 1)
    halo2.color = (0.75, 0.32, 0.12, 0.30)
    rnd = random.Random(12)
    bokeh = []
    for k in range(24):
        o = orb(f"bokeh{k}", disc_b)
        warm = k % 6 != 0
        bokeh.append({"o": o, "p": (rnd.uniform(-8.5, 8.5), rnd.uniform(8.0, 13.0), rnd.uniform(-0.05, 0.85)),
                      "r": rnd.uniform(0.08, 0.24), "ph": rnd.uniform(0, 6.28), "w": rnd.uniform(0.3, 1.0),
                      "c": rnd.choice([(1.0, 0.55, 0.20), (1.0, 0.66, 0.30), (0.95, 0.42, 0.16)]) if warm
                      else (0.50, 0.66, 1.0),
                      "k": rnd.uniform(0.35, 0.85) * (1.0 if warm else 0.55)})
    # fireflies, fixed in the world (three cloud sizes for the growth, one along the ladder row)
    flies = []
    for k in range(120):
        g = k % 4
        o = soft(link(bpy.data.objects.new(f"fly{k}", disc_d)))
        if g < 3:
            L = (1.0, 2.2, 4.6)[g]
            p = (rnd.uniform(-2.8, 2.8) * L, rnd.uniform(-1.2, 3.2) * L, rnd.uniform(0.12, 2.3) * L)
        else:
            L = 4.0
            p = (XC + rnd.uniform(-0.6, 0.6) * WROW, rnd.uniform(-2.0, 6.0), rnd.uniform(0.25, 6.0))
        flies.append({"o": o, "L": L, "p": p, "r": rnd.uniform(0.016, 0.030) * L ** 0.8, "ph": rnd.uniform(0, 6.28),
                      "f": rnd.uniform(0.35, 0.9), "c": rnd.choice([(1.0, 0.78, 0.30), (0.85, 1.0, 0.35),
                                                                    (1.0, 0.66, 0.22)])})
    # moonlight: a cool rim from behind left (scaled with the rig)
    ld = bpy.data.lights.new("moon", "AREA")
    ld.size = 3.0
    ld.color = (0.55, 0.68, 1.0)
    ld.shape = "DISK"
    moon = link(bpy.data.objects.new("moon", ld))
    moon.parent = rig
    moon.location = (-3.0, 3.6, 3.2)
    moon.rotation_euler = (math.radians(-50), 0, math.radians(-140))

    cd = bpy.data.cameras.new("cam")
    cd.lens = LENS
    cd.sensor_width = 36
    cd.sensor_fit = "HORIZONTAL"
    cd.dof.use_dof = True
    cd.clip_end = 2000
    cam = link(bpy.data.objects.new("cam", cd))
    sc.camera = cam
    aim = link(bpy.data.objects.new("aim", None))
    c = cam.constraints.new("TRACK_TO")
    c.target = aim
    c.track_axis = "TRACK_NEGATIVE_Z"
    c.up_axis = "UP_Y"
    for b in bokeh + flies:
        cr = b["o"].constraints.new("COPY_ROTATION")
        cr.target = cam
    for d in lanterns:
        cr = d["halo"].constraints.new("COPY_ROTATION")
        cr.target = cam

    w = sc.world or bpy.data.worlds.new("world")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.0035, 0.0055, 0.012, 1)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
    return {"lan": lanterns, "rig": rig, "moon": moon, "glows": [(halo, 0.55), (halo2, 0.30)], "bokeh": bokeh,
            "flies": flies, "cam": cam, "aim": aim, "string": string, "water": water}


# ------------------------------------------------------------------ animation state
CAM_TAU = 0.45


def h_display(t):
    """lantern height the camera frames in A..C: it follows each growth with a lag."""
    h = H[0]
    for j in range(10):
        if t > TL.T_LAND[j]:
            h += (H[j + 1] - H[j]) * (1 - math.exp(-(t - TL.T_LAND[j]) / CAM_TAU))
    return h


def zc_abc(t):
    """centre height of the floating lantern(s) in A..C: rises with the (lagged) size, a slow bob."""
    h = h_display(t)
    return ZC_K * h + 0.035 * h * math.sin(2 * math.pi * t / 3.0)


def zrow(i):
    return CL + 0.5 * H[i]


def glow_flicker(t, i):
    return 1.0 + 0.035 * math.sin(7.3 * t + 1.7 * i) + 0.02 * math.sin(13.1 * t + 0.6 * i)


def base_state(i, x, z, glow):
    return {"x": x, "z": z, "rot": 0.0, "rock": 0.0, "rock_y": 0.0, "swing": 0.0, "fold_t": 1.0, "fold_b": 1.0,
            "dz_t": 0.0, "dz_b": 0.0, "dy_t": 0.0, "tilt": 0.0, "rs": 1.0, "sq": 1.0, "alpha": 1.0, "glow": glow}


def light_in(t):
    """the candle catches at T_LIGHT: dim ember glow before, warm full glow after (a small flicker up)."""
    x = (t - TL.T_LIGHT) / 1.2
    if x < 0:
        return 0.22
    return 0.22 + 0.78 * ease_out(x) + 0.12 * math.sin(math.pi * clamp(x / 0.5)) * (x < 0.5)


def states(t):
    st = [None] * NL
    if t < TL.T_D0 + 1e-9:
        outer = TL.landed(t)
        zc = zc_abc(t)
        fly = None
        for j in range(10):
            if TL.T_GROW[j] <= t < TL.T_LAND[j]:
                fly = j + 1
        show = [outer] + ([fly] if fly is not None else [])
        for i in show:
            d = base_state(i, 0.0, zc, light_in(t) * glow_flicker(t, 0))
            if i == fly:
                p = (t - TL.T_GROW[i - 1]) / TL.G_DUR
                f = lerp(0.14, 1.0, ease_out(clamp((p - 0.12) / 0.88)) ** 1.15)
                d["fold_t"] = d["fold_b"] = f
                d["dz_t"] = 0.40 * (1 - ease_out(p / 0.45))
                d["dz_b"] = -0.14 * (1 - ease_out(p / 0.45))
                d["rs"] = 1.0 + 0.06 * (1 - ease(p))
                d["alpha"] = ease(p / 0.22)
                d["glow"] *= 0.30 + 0.70 * ease(p)
            if i == outer and outer >= 1:
                u = (t - TL.T_LAND[outer - 1]) / 0.32
                if 0 <= u < 1:
                    d["sq"] = 1 - 0.06 * math.sin(math.pi * u) * (1 - u)
                    d["glow"] *= 1 + 0.25 * math.sin(math.pi * u) * (1 - u)
            d["rock"] = math.radians(2.2) * math.sin(2 * math.pi * t / 3.0 + 0.7)
            d["rock_y"] = math.radians(2.6) * math.sin(2 * math.pi * t / 3.8)
            d["rot"] = math.radians(8) * math.sin(2 * math.pi * t / 7.0)
            if i == BIG and TL.T_TURN0 <= t < TL.T_TURN1:
                d["rot"] += 2 * math.pi * ease((t - TL.T_TURN0) / (TL.T_TURN1 - TL.T_TURN0))
            st[i] = d
    else:
        # D: the big lantern sinks to the row height, its top half lifts; the inner lanterns float out to the string
        e = ease((t - TL.T_D0) / (TL.T_D1 - TL.T_D0))
        zb = lerp(zc_abc(TL.T_D0), zrow(BIG), e)
        d = base_state(BIG, 0.0, zb, glow_flicker(t, BIG) * 0.95)
        d["rot"] = math.radians(8) * math.sin(2 * math.pi * TL.T_D0 / 7.0) * (1 - e)
        u = (t - TL.T_D1) / 0.3
        if 0 <= u < 1:
            d["sq"] = 1 - 0.05 * math.sin(math.pi * u) * (1 - u)
        op = ease((t - TL.T_LID0) / (TL.T_LID1 - TL.T_LID0)) * (1 - ease((t - TL.T_CLOSE0) / (TL.T_CLOSE1 - TL.T_CLOSE0)))
        d["dz_t"] = op * 0.42
        d["dy_t"] = op * 0.50
        d["tilt"] = -op * math.radians(24)
        st[BIG] = d
        nxt = None
        for i in range(BIG - 1, -1, -1):
            k = BIG - 1 - i
            t0 = TL.T_OUT[k]
            if t < t0:
                if nxt is None:
                    nxt = i
                    if op > 0.05:
                        st[i] = base_state(i, 0.0, zb, glow_flicker(t, i) * 0.9)
                continue
            p = clamp((t - t0) / TL.OUT_DUR)
            z0 = zb
            zup = zb + 0.55 * H[i] + 0.25
            zr = ease_out(p / 0.40) if p < 0.40 else 1.0
            q = clamp((p - 0.28) / 0.72)
            x = lerp(0.0, XS[i], ease(q))
            z = lerp(z0, zup, zr) * (1 - ease(q)) + zrow(i) * ease(q) + 0.30 * H[BIG] * math.sin(math.pi * q)
            if p >= 1:
                x, z = XS[i], zrow(i)
            s = base_state(i, x, z, glow_flicker(t, i) * 0.9)
            s["rock"] = math.radians(6) * math.sin(math.pi * q)
            s["swing"] = -math.radians(10) * math.sin(math.pi * q) * (1 if XS[i] < 0 else -1)
            tl = t - (t0 + TL.OUT_DUR)
            if tl >= 0:                                       # hangs on the string: a soft pendulum swing
                s["swing"] = math.radians(7.0) * math.exp(-tl / 0.9) * math.sin(2 * math.pi * tl / 1.1) \
                    + math.radians(1.2) * math.sin(2 * math.pi * (t - 17.0) / 3.3 + i)
            st[i] = s
        if t > TL.T_CLOSE1:                                   # the big one sways too once it is closed
            st[BIG]["swing"] = math.radians(1.0) * math.sin(2 * math.pi * (t - TL.T_CLOSE1) / 3.6)
        # the light wave, small to big, ending on the strum
        for i in range(NL):
            if st[i] is None:
                continue
            tw = TL.T_WAVE[i]
            u = t - tw
            rest = 0.50 / 0.9                                 # hanging lanterns rest dim until the wave lights them
            if t >= TL.T_OUT[BIG - 1 - i] + TL.OUT_DUR if i < BIG else t >= TL.T_CLOSE0:
                land = TL.T_OUT[BIG - 1 - i] + TL.OUT_DUR if i < BIG else TL.T_CLOSE0
                st[i]["glow"] *= lerp(1.0, rest, ease((t - land) / 0.6))
            if u >= 0:
                full = 1.0 if i < BIG else 1.22
                st[i]["glow"] *= lerp(1.0, (full / 0.9) / rest, ease(u / 0.06)) + 0.55 * math.exp(-u / 0.30) * ease(u / 0.05)
    # textures
    for i in range(NL):
        if st[i] is None:
            continue
        if i == 0:
            s = TL.step_lantern0(t) if t < TL.T_D0 else 26
            st[i]["tex"] = f"l00_s{s:02d}.png"
        elif i == BIG:
            if t < TL.T_SWAP:
                st[i]["tex"] = f"l10_s{TL.BORN[BIG]:02d}.png"
            elif TL.T_WINK0 <= t < TL.T_WINK1:
                st[i]["tex"] = "l10_final_wink.png"
            elif t >= TL.T_STRUM:
                st[i]["tex"] = "l10_final_happy.png"
            else:
                st[i]["tex"] = "l10_final_open.png"
        else:
            st[i]["tex"] = f"l{i:02d}_s{TL.BORN[i]:02d}.png"
    return st


def camera_pose(t):
    """(target xyz, distance, azimuth deg, elevation deg, fstop, rig size)."""
    def pose_abc(tt):
        h = h_display(tt)
        if tt < TL.T_A1 + 0.5:
            x = ease(tt / (TL.T_A1 + 0.5))
            f, az = lerp(0.34, 0.44, x), lerp(-22, -8, x)
        elif tt < TL.T_TURN0:
            x = (tt - TL.T_A1 - 0.5) / (TL.T_TURN0 - TL.T_A1 - 0.5)
            f, az = lerp(0.44, 0.46, x), lerp(-8, 7, ease(x))
        else:
            x = (tt - TL.T_TURN0) / (TL.T_D0 - TL.T_TURN0)
            f, az = lerp(0.46, 0.62, ease(x)), lerp(7, 0, ease(x))
        d = h / (f * 2 * TANV)
        zt = zc_abc(tt) - 0.10 * h
        return (0.0, 0.0, zt), d, az, 3.5, 2.2, h

    if t < TL.T_D0:
        return pose_abc(t)
    (tx0, ty0, tz0), d0, az0, el0, fs0, s0 = pose_abc(TL.T_D0 - 1e-3)
    d1 = WROW * 1.16 / (2 * TANH)
    fh = 2 * d1 * TANV
    zt1 = 0.9
    x = ease((t - TL.T_D0) / 1.5)
    push = 1 - 0.05 * ease((t - TL.T_D1) / (TL.T_FADE1 - TL.T_D1))
    e = ease((t - TL.T_D0) / (TL.T_D1 - TL.T_D0))
    zl = lerp(zc_abc(TL.T_D0), zrow(BIG), e) - 0.10 * H[BIG]
    tgt = (lerp(tx0, XC, x), 0.0, lerp(zl, zt1, x))
    return tgt, lerp(d0, d1 * push, x), lerp(az0, 0.0, x), lerp(el0, 3.0, x), lerp(fs0, 6.0, x), lerp(s0, fh / 2.6, x)


# ------------------------------------------------------------------ per frame
def lantern_matrix(s, i):
    hh = H[i]
    pv = Vector((0, 0, (0.5 + BAIL) * hh))
    c = Vector((s["x"], 0.0, s["z"]))
    R = (Matrix.Rotation(s["swing"], 4, "Y") @ Matrix.Rotation(s["rock"], 4, "X") @
         Matrix.Rotation(s["rock_y"], 4, "Y") @ Matrix.Rotation(s["rot"], 4, "Z"))
    S = Matrix.Diagonal((hh * s["rs"] * (2 - s["sq"]) ** 0.5, hh * s["rs"] * (2 - s["sq"]) ** 0.5, hh * s["sq"], 1))
    return Matrix.Translation(c + pv) @ R @ Matrix.Translation(-pv) @ S


def apply(S, t):
    st = states(t)
    tgt, dist, az, el, fstop, size = camera_pose(t)
    a, e = math.radians(az), math.radians(el)
    cam, aim = S["cam"], S["aim"]
    aim.location = tgt
    cam.location = (tgt[0] + dist * math.sin(a) * math.cos(e), tgt[1] - dist * math.cos(a) * math.cos(e),
                    tgt[2] + dist * math.sin(e))
    cam.data.dof.focus_distance = max(0.1, dist - 0.25 * size)
    cam.data.dof.aperture_fstop = fstop * size
    camv = Vector(cam.location)
    glow_in = 0.45 + 0.55 * ease((t - 0.1) / 2.0)
    for i, d in enumerate(S["lan"]):
        s = st[i]
        objs = ("top", "bot", "ring_t", "ring_b", "bail", "halo")
        for k in objs:
            d[k].hide_render = s is None
            d[k].hide_viewport = s is None
        if s is None:
            continue
        M = lantern_matrix(s, i)
        Ltop = Matrix.Translation((0, s["dy_t"], 0.5 + s["dz_t"])) @ Matrix.Rotation(s["tilt"], 4, "X")
        Lbot = Matrix.Translation((0, 0, -0.5 + s["dz_b"]))
        d["top"].matrix_world = M @ Ltop @ Matrix.Diagonal((1, 1, s["fold_t"], 1))
        d["bot"].matrix_world = M @ Lbot @ Matrix.Diagonal((1, 1, s["fold_b"], 1))
        d["ring_t"].matrix_world = M @ Ltop
        d["ring_b"].matrix_world = M @ Lbot
        d["bail"].matrix_world = M @ Ltop
        for k in ("ring_t", "ring_b", "bail"):
            d[k].hide_render = s["alpha"] < 0.3
        m = d["mat"]
        nt = m.node_tree
        nt.nodes["Principled BSDF"].inputs["Alpha"].default_value = s["alpha"]
        nt.nodes["glow"].outputs[0].default_value = GLOW * s["glow"]
        im = tex(s["tex"])
        if nt.nodes["tex"].image != im:
            nt.nodes["tex"].image = im
        c = Vector((s["x"], 0.0, s["z"]))
        back = (c - camv).normalized()
        d["halo"].location = c + back * 0.9 * H[i]
        d["halo"].scale = (1.45 * H[i],) * 3
        d["halo"].color = (1.0, 0.52, 0.20, 0.16 * s["glow"] * s["alpha"])
    # the string draws in from the big lantern to the left
    sx = ease((t - TL.T_STR0) / (TL.T_STR1 - TL.T_STR0))
    S["string"].hide_render = sx <= 0.0
    S["string"].data.bevel_factor_end = max(0.001, sx)
    rig = S["rig"]
    rig.location = tgt
    rig.scale = (size, size, size)
    S["moon"].data.energy = 160 * size * size
    for o, k in S["glows"]:
        o.color = (*o.color[:3], k * (0.35 + 0.65 * glow_in))
    for b in S["bokeh"]:
        x, y, z = b["p"]
        zz = z + 0.10 * math.sin(0.25 * t + 2 * b["ph"]) + (cam.location.z - tgt[2]) / size - 0.35
        b["o"].location = (x + 0.12 * math.sin(0.3 * t + b["ph"]), y, zz)
        b["o"].scale = (b["r"],) * 3
        tw = 0.75 + 0.25 * math.sin(b["w"] * t * 2.0 + b["ph"])
        wz = tgt[2] + size * zz
        b["o"].hide_render = wz < 0.05 * size
        b["o"].color = (*b["c"], 1.1 * b["k"] * tw * glow_in)
    for m_ in S["flies"]:
        x, y, z = m_["p"]
        L = m_["L"]
        m_["o"].location = (x + 0.10 * L * math.sin(0.45 * t + m_["ph"]), y + 0.06 * L * math.cos(0.33 * t + m_["ph"]),
                            max(0.05 * L, z + 0.07 * L * math.sin(0.5 * t + 2 * m_["ph"])))
        m_["o"].scale = (m_["r"],) * 3
        blink = 0.25 + 0.75 * max(0.0, math.sin(m_["f"] * 2 * math.pi * t * 0.5 + m_["ph"])) ** 2
        m_["o"].color = (*m_["c"], 2.6 * blink * (0.4 + 0.6 * glow_in))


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
            cy.denoising_use_gpu = True                       # OIDN on the GPU (on the CPU it took 6-10 s a frame)
    else:
        cy.device = "CPU"
        cy.denoiser = "OPENIMAGEDENOISE"
    cy.use_denoising = True
    if mode == "final":
        sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
        cy.samples = 112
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
    # soft bloom around the glowing paper
    sc.use_nodes = True
    nt = sc.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    rl = nt.nodes.new("CompositorNodeRLayers")
    gl = nt.nodes.new("CompositorNodeGlare")
    try:
        gl.glare_type = "BLOOM"
    except TypeError:
        gl.glare_type = "FOG_GLOW"
    for k, v in (("quality", "MEDIUM"),):
        try:
            setattr(gl, k, v)
        except (TypeError, AttributeError):
            pass
    for nm, v in (("Threshold", 1.2), ("Strength", 0.35), ("Size", 0.65), ("Saturation", 1.0)):
        if nm in gl.inputs:
            gl.inputs[nm].default_value = v
    out = nt.nodes.new("CompositorNodeComposite")
    nt.links.new(rl.outputs["Image"], gl.inputs["Image"])
    nt.links.new(gl.outputs["Image"], out.inputs["Image"])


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
