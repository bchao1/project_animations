"""3D sunflower teaser: Blender (bpy 4.5) scene + per-frame animation + render. No text on screen.

A sunflower head grows ring by ring on the golden-angle spiral. Its radius follows the real schedule OURS[14]
(see timeline.py). The seeds are one point mesh instanced by geometry nodes; each seed pops in at its birth time.

Run with the bpy venv:
  LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib /home/bchao/bulk/envs/bpy45/bin/python scene.py \
      --mode preview|final --times 0,6.2,12 | --frames 0:1230 [--stride 2] [--out DIR] [--device CPU|GPU]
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
from mathutils import Euler, Matrix, Quaternion, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import timeline as TL  # noqa: E402

R = TL.R
RF = R[-1]                                  # final head radius (4.0)
C = TL.C_SEED
NMAX = TL.NSEED[-1]
GOLD = math.radians(137.50776)
TILT = math.radians(15)                     # the head faces the camera, tilted up by 15 degrees
HEAD_ROT = Euler((math.pi / 2 - TILT, 0, 0))
LENS = 70.0
TANV = 18.0 * 9 / 16 / LENS                 # tan(half vertical fov), 36 mm sensor, 16:9
PET_L = (0.68 * RF, 0.58 * RF)              # petal length: outer row, inner row
NPET = 21                                   # petals per row (two rows)
NBRACT = 18
BEE_S = 1.2


# ------------------------------------------------------------------ helpers
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def ease_out(x):
    x = clamp(x)
    return 1 - (1 - x) ** 3


def back_out(x, s=1.6):
    x = clamp(x) - 1
    return 1 + (s + 1) * x ** 3 + s * x ** 2


def lerp(a, b, x):
    return a + (b - a) * x


def node(nt, kind, **kw):
    n = nt.nodes.new(kind)
    for k, v in kw.items():
        setattr(n, k, v)
    return n


def math_n(nt, op, a=None, b=None, clamp_=False):
    """math node; a, b are sockets or numbers."""
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    n.use_clamp = clamp_
    for i, v in enumerate((a, b)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            n.inputs[i].default_value = v
        else:
            nt.links.new(v, n.inputs[i])
    return n.outputs[0]


def mix_rgb(nt, fac, a, b):
    n = nt.nodes.new("ShaderNodeMix")
    n.data_type = "RGBA"
    ins = {s.name: s for s in n.inputs if s.type in ("RGBA", "VALUE") and s.enabled}
    if isinstance(fac, (int, float)):
        ins["Factor"].default_value = fac
    else:
        nt.links.new(fac, ins["Factor"])
    for key, v in (("A", a), ("B", b)):
        s = [x for x in n.inputs if x.name == key and x.type == "RGBA"][0]
        if isinstance(v, tuple):
            s.default_value = (*v, 1.0)
        else:
            nt.links.new(v, s)
    return [x for x in n.outputs if x.type == "RGBA"][0]


# ------------------------------------------------------------------ geometry
def lathe(name, prof, nseg=96, mat_split=1):
    """surface of revolution of [(r, z)] around local z; faces of the first mat_split profile segments get material 0,
    the rest material 1."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    rows = []
    for (r, z) in prof:
        if r < 1e-6:
            rows.append([bm.verts.new((0, 0, z))])
        else:
            rows.append([bm.verts.new((r * math.cos(2 * math.pi * s / nseg), r * math.sin(2 * math.pi * s / nseg), z))
                         for s in range(nseg)])
    for k in range(len(rows) - 1):
        a, b = rows[k], rows[k + 1]
        for s in range(nseg):
            s2 = (s + 1) % nseg
            if len(a) == 1:
                f = bm.faces.new((a[0], b[s], b[s2]))
            elif len(b) == 1:
                f = bm.faces.new((a[s], b[0], a[s2]))
            else:
                f = bm.faces.new((a[s], b[s], b[s2], a[s2]))
            f.material_index = 0 if k < mat_split else 1
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return me


def blade(name, width=0.30, cup=0.10, curve=0.08, nu=28, nv=10, tip=0.85, base_w=0.25):
    """a petal / leaf blade along +x from x = 0 (hinge) to x = 1. width profile pointed at the tip, cupped across."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    grid = []
    for i in range(nu + 1):
        u = i / nu
        w = width * (math.sin(math.pi * clamp(u ** tip, 0, 1)) ** 0.75) * (1 - 0.15 * u) + base_w * width * (1 - u) ** 6
        row = []
        for j in range(nv + 1):
            v = -1 + 2 * j / nv
            row.append(bm.verts.new((u, v * w, cup * v * v * (0.3 + u) + curve * u * u)))
        grid.append(row)
    for i in range(nu):
        for j in range(nv):
            bm.faces.new((grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    sol = None
    return me


def uv_sphere(name, r=1.0, seg=24, ring=12):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=ring, radius=r)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return me


def link(name, me, parent=None, mat=None):
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    if parent is not None:
        o.parent = parent
    if mat is not None and me is not None and len(me.materials) == 0:
        me.materials.append(mat)
    return o


# ------------------------------------------------------------------ materials
def mat_principled(name, rgb, rough=0.5, coat=0.0, sheen=0.0, alpha=1.0, trans=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*rgb, 1)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Coat Weight"].default_value = coat
    p.inputs["Coat Roughness"].default_value = 0.08
    p.inputs["Sheen Weight"].default_value = sheen
    p.inputs["Alpha"].default_value = alpha
    p.inputs["Transmission Weight"].default_value = trans
    return m


def mat_translucent(name, rgb, rough=0.5, tr=0.35, objcol=False, sheen=0.3):
    """principled mixed with a translucent BSDF, so back light glows through (petals, leaves). objcol: base colour
    times object colour (per-petal tint)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    out = nt.nodes["Material Output"]
    p = nt.nodes["Principled BSDF"]
    p.inputs["Roughness"].default_value = rough
    p.inputs["Sheen Weight"].default_value = sheen
    tl = node(nt, "ShaderNodeBsdfTranslucent")
    if objcol:
        oi = node(nt, "ShaderNodeObjectInfo")
        mul = node(nt, "ShaderNodeMix")
        mul.data_type = "RGBA"
        mul.blend_type = "MULTIPLY"
        [s for s in mul.inputs if s.name == "Factor"][0].default_value = 1.0
        [s for s in mul.inputs if s.name == "A" and s.type == "RGBA"][0].default_value = (*rgb, 1)
        nt.links.new(oi.outputs["Color"], [s for s in mul.inputs if s.name == "B" and s.type == "RGBA"][0])
        col = [s for s in mul.outputs if s.type == "RGBA"][0]
        nt.links.new(col, p.inputs["Base Color"])
        nt.links.new(col, tl.inputs["Color"])
    else:
        p.inputs["Base Color"].default_value = (*rgb, 1)
        tl.inputs["Color"].default_value = (*rgb, 1)
    mx = node(nt, "ShaderNodeMixShader")
    mx.inputs[0].default_value = tr
    nt.links.new(p.outputs[0], mx.inputs[1])
    nt.links.new(tl.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], out.inputs["Surface"])
    return m


def mat_emit_objcolor(name, strength):
    """emission colour = object colour rgb * object alpha * strength."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    out = nt.nodes["Material Output"]
    oi = node(nt, "ShaderNodeObjectInfo")
    em = node(nt, "ShaderNodeEmission")
    s = math_n(nt, "MULTIPLY", oi.outputs["Alpha"], strength)
    nt.links.new(oi.outputs["Color"], em.inputs["Color"])
    nt.links.new(s, em.inputs["Strength"])
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    return m


def mat_glow(name, edge0, edge1, gauss=False):
    """additive soft disc on a 2x2 plane: emission = obj colour * obj alpha * falloff(radius), plus transparent."""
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
        fall = math_n(nt, "POWER", fall, 2.2)
    oi = node(nt, "ShaderNodeObjectInfo")
    s = math_n(nt, "MULTIPLY", oi.outputs["Alpha"], fall)
    em = node(nt, "ShaderNodeEmission")
    nt.links.new(oi.outputs["Color"], em.inputs["Color"])
    nt.links.new(s, em.inputs["Strength"])
    tr = node(nt, "ShaderNodeBsdfTransparent")
    add = node(nt, "ShaderNodeAddShader")
    nt.links.new(tr.outputs[0], add.inputs[0])
    nt.links.new(em.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], out.inputs["Surface"])
    return m


def mat_seed():
    """seed colour from the instancer attribute col; warm emission when a seed pops in and for the ladder."""
    m = bpy.data.materials.new("seed")
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Roughness"].default_value = 0.38
    p.inputs["Coat Weight"].default_value = 0.35
    p.inputs["Coat Roughness"].default_value = 0.12
    p.inputs["Sheen Weight"].default_value = 0.25

    def attr(nm):
        a = node(nt, "ShaderNodeAttribute", attribute_type="INSTANCER", attribute_name=nm)
        return a
    col = attr("col")
    nt.links.new(col.outputs["Color"], p.inputs["Base Color"])
    tb = attr("tb").outputs["Fac"]
    bd = attr("band").outputs["Fac"]
    vals = {}
    for nm in ("time", "lad_a", "lad_m", "flash"):
        v = node(nt, "ShaderNodeValue")
        v.name = nm
        v.outputs[0].default_value = 0.0
        vals[nm] = v.outputs[0]
    # pop glow: exp(-max(time - tb, 0) / 0.22) * (time > tb)
    age = math_n(nt, "SUBTRACT", vals["time"], tb)
    agec = math_n(nt, "MAXIMUM", age, 0.0)
    pg = math_n(nt, "EXPONENT", math_n(nt, "MULTIPLY", agec, -1 / 0.22))
    pg = math_n(nt, "MULTIPLY", pg, math_n(nt, "GREATER_THAN", age, 0.0))
    pg = math_n(nt, "MULTIPLY", pg, 1.1)
    # ladder: band k lights at lad_a = 0.25 k; flash then a steady glow, times lad_m
    la = math_n(nt, "SUBTRACT", vals["lad_a"], math_n(nt, "MULTIPLY", bd, TL.EIGHTH))
    lit = math_n(nt, "GREATER_THAN", la, -1e-4)
    fl = math_n(nt, "EXPONENT", math_n(nt, "MULTIPLY", math_n(nt, "MAXIMUM", la, 0.0), -1 / 0.30))
    lad = math_n(nt, "ADD", math_n(nt, "MULTIPLY", lit, 0.16), math_n(nt, "MULTIPLY", math_n(nt, "MULTIPLY", fl, lit), 2.0))
    lad = math_n(nt, "MULTIPLY", lad, vals["lad_m"])
    tot = math_n(nt, "ADD", math_n(nt, "ADD", pg, lad), vals["flash"])
    p.inputs["Emission Color"].default_value = (1.0, 0.42, 0.04, 1)
    nt.links.new(tot, p.inputs["Emission Strength"])
    return m


def mat_bee_body():
    m = bpy.data.materials.new("bee_body")
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    tc = node(nt, "ShaderNodeTexCoord")
    sep = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs[0])
    x = sep.outputs["X"]
    w = math_n(nt, "SINE", math_n(nt, "MULTIPLY", math_n(nt, "ADD", x, 0.10), 2 * math.pi / 0.50))
    stripe = math_n(nt, "MULTIPLY", math_n(nt, "GREATER_THAN", w, 0.35), math_n(nt, "LESS_THAN", x, 0.22))
    tail = math_n(nt, "LESS_THAN", x, -0.86)
    sm = math_n(nt, "MAXIMUM", stripe, tail)
    col = mix_rgb(nt, sm, (0.95, 0.62, 0.08), (0.03, 0.022, 0.018))
    nt.links.new(col, p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.62
    p.inputs["Sheen Weight"].default_value = 1.0
    p.inputs["Sheen Roughness"].default_value = 0.35
    p.inputs["Sheen Tint"].default_value = (1.0, 0.85, 0.55, 1)
    return m


def mat_receptacle_face():
    """the disc under the seeds: dark brown with fine noise."""
    m = bpy.data.materials.new("recep_face")
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (0.035, 0.018, 0.008, 1)
    p.inputs["Roughness"].default_value = 0.7
    return m


# ------------------------------------------------------------------ seeds (geometry nodes)
def seed_points():
    n = np.arange(NMAX)
    r = C * np.sqrt(n + 0.5)
    th = n * GOLD
    rng = np.random.default_rng(3)
    pts = np.stack([r * np.cos(th), r * np.sin(th), np.zeros(NMAX)], 1)
    rr = r / RF
    sz = (1.02 - 0.22 * rr) * rng.uniform(0.94, 1.04, NMAX)          # the newest seeds at the rim are smaller
    tb = np.array([TL.seed_birth(int(k)) for k in n])
    bd = np.array([TL.band(int(k)) for k in n], float)
    # colour by stage: the bud is green, then deep brown, the outer rings chestnut with golden tips
    stops = [(0.0, (0.16, 0.22, 0.035)), (0.2, (0.10, 0.12, 0.02)), (0.32, (0.045, 0.025, 0.010)),
             (0.65, (0.060, 0.030, 0.012)), (0.86, (0.10, 0.045, 0.012)), (1.0, (0.19, 0.085, 0.014))]
    xs = [s[0] for s in stops]
    col = np.stack([np.interp(rr, xs, [s[1][c] for s in stops]) for c in range(3)], 1)
    col *= rng.uniform(0.80, 1.18, (NMAX, 1))
    col = np.concatenate([col, np.ones((NMAX, 1))], 1)
    me = bpy.data.meshes.new("seedpts")
    me.vertices.add(NMAX)
    me.vertices.foreach_set("co", pts.ravel().astype(np.float32))
    for nm, arr in (("tb", tb), ("sz", sz), ("ang", th), ("band", bd)):
        a = me.attributes.new(nm, "FLOAT", "POINT")
        a.data.foreach_set("value", arr.astype(np.float32))
    a = me.attributes.new("col", "FLOAT_COLOR", "POINT")
    a.data.foreach_set("color", col.ravel().astype(np.float32))
    me.update()
    return me


def seed_gn(proto):
    ng = bpy.data.node_groups.new("seedGN", "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Time", in_out="INPUT", socket_type="NodeSocketFloat")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nt = ng
    gi = node(nt, "NodeGroupInput")
    go = node(nt, "NodeGroupOutput")

    def named(nm):
        a = node(nt, "GeometryNodeInputNamedAttribute")
        a.data_type = "FLOAT"
        a.inputs["Name"].default_value = nm
        return a.outputs["Attribute"]
    tb, sz, ang = named("tb"), named("sz"), named("ang")
    tm = gi.outputs["Time"]
    age = math_n(nt, "SUBTRACT", tm, tb)
    sel = math_n(nt, "GREATER_THAN", age, 0.0)
    a = math_n(nt, "MULTIPLY", age, 1 / 0.30, clamp_=True)
    b = math_n(nt, "SUBTRACT", a, 1.0)
    b2 = math_n(nt, "MULTIPLY", b, b)
    b3 = math_n(nt, "MULTIPLY", b2, b)
    k = 1.9
    pop = math_n(nt, "ADD", math_n(nt, "ADD", math_n(nt, "MULTIPLY", b3, k + 1), math_n(nt, "MULTIPLY", b2, k)), 1.0)
    scl = math_n(nt, "MULTIPLY", math_n(nt, "MULTIPLY", pop, sz), C)
    # lift while popping
    lift = math_n(nt, "MULTIPLY", math_n(nt, "SINE", math_n(nt, "MULTIPLY", a, math.pi)), 0.9 * C)
    off = node(nt, "ShaderNodeCombineXYZ")
    nt.links.new(lift, off.inputs["Z"])
    sp = node(nt, "GeometryNodeSetPosition")
    nt.links.new(gi.outputs["Geometry"], sp.inputs["Geometry"])
    nt.links.new(off.outputs[0], sp.inputs["Offset"])
    rot = node(nt, "ShaderNodeCombineXYZ")
    nt.links.new(ang, rot.inputs["Z"])
    e2r = node(nt, "FunctionNodeEulerToRotation")
    nt.links.new(rot.outputs[0], e2r.inputs[0])
    oi = node(nt, "GeometryNodeObjectInfo")
    oi.inputs["Object"].default_value = proto
    oi.inputs["As Instance"].default_value = True
    iop = node(nt, "GeometryNodeInstanceOnPoints")
    nt.links.new(sp.outputs["Geometry"], iop.inputs["Points"])
    nt.links.new(sel, iop.inputs["Selection"])
    nt.links.new(oi.outputs["Geometry"], iop.inputs["Instance"])
    nt.links.new(e2r.outputs[0], iop.inputs["Rotation"])
    nt.links.new(scl, iop.inputs["Scale"])
    nt.links.new(iop.outputs["Instances"], go.inputs["Geometry"])
    return ng


# ------------------------------------------------------------------ scene
def build():
    sc = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    rnd = random.Random(7)

    head = bpy.data.objects.new("head", None)
    sc.collection.objects.link(head)
    head.rotation_euler = HEAD_ROT

    # seeds: one prototype (a rounded, slightly pointed seed), instanced on the spiral points
    me_seed = uv_sphere("seed", 1.0, 14, 8)
    for v in me_seed.vertices:
        x, y, z = v.co
        v.co = (x * 0.98 * (1 + 0.12 * x), y * 0.80, z * 0.46 if z > 0 else z * 0.30)
    m_seed = mat_seed()
    me_seed.materials.append(m_seed)
    proto = link("seed_proto", me_seed)
    proto.hide_render = True
    proto.hide_viewport = True
    proto.location = (0, 0, -500)
    seeds = link("seeds", seed_points(), head)
    mod = seeds.modifiers.new("gn", "NODES")
    mod.node_group = seed_gn(proto)
    time_id = mod.node_group.interface.items_tree["Time"].identifier

    # receptacle (the head behind the seeds): brown face, green back. Built at radius 1, scaled each frame
    m_face = mat_receptacle_face()
    m_back = mat_translucent("back", (0.10, 0.22, 0.035), rough=0.6, tr=0.15)
    prof = [(0, 0.0), (0.9, 0.0), (1.0, -0.02), (1.05, -0.07), (1.06, -0.13), (1.0, -0.22), (0.86, -0.33),
            (0.62, -0.42), (0.32, -0.47), (0, -0.49)]
    me_rec = lathe("recep", prof, 128, mat_split=2)
    me_rec.materials.append(m_face)
    me_rec.materials.append(m_back)
    recep = link("recep", me_rec, head)

    # bracts (green, pointed) and petals (two rows), built at length 1 and scaled each frame
    m_bract = mat_translucent("bract", (0.07, 0.20, 0.03), rough=0.55, tr=0.35)
    me_bract = blade("bract", width=0.30, cup=0.09, curve=0.10, tip=0.75)
    me_bract.materials.append(m_bract)
    bracts = []
    for k in range(NBRACT):
        o = link(f"bract{k}", me_bract, head)
        bracts.append({"o": o, "phi": 2 * math.pi * (k + 0.5 * (k % 2)) / NBRACT, "row": k % 2,
                       "tw": rnd.uniform(-0.15, 0.15), "l": rnd.uniform(0.9, 1.08)})
    m_pet = mat_translucent("petal", (1.0, 0.60, 0.0), rough=0.45, tr=0.38, objcol=True, sheen=0.0)
    me_pet = blade("petal", width=0.17, cup=0.05, curve=0.05, nu=30, nv=8, tip=0.9, base_w=0.1)
    me_pet.materials.append(m_pet)
    petals = []
    for row in range(2):
        for k in range(NPET):
            o = link(f"pet{row}_{k}", me_pet, head)
            phi = 2 * math.pi * (k + 0.5 * row) / NPET + 0.05 * rnd.uniform(-1, 1)
            tint = rnd.uniform(0.88, 1.06)
            o.color = (tint, tint * rnd.uniform(0.92, 1.05), tint, 1)
            petals.append({"o": o, "phi": phi, "row": row, "tw": rnd.uniform(-0.12, 0.12), "l": rnd.uniform(0.92, 1.06),
                           "tilt": rnd.uniform(-0.05, 0.08),
                           "delay": ((phi / (2 * math.pi)) % 1.0) * (TL.T_PET1 - TL.T_PET0 - TL.PET_DUR * 0.5) + 0.12 * row})

    # stem and two leaves, built at the final scale (head radius RF) and scaled with the head about its centre
    cu = bpy.data.curves.new("stem", "CURVE")
    cu.dimensions = "3D"
    sp = cu.splines.new("BEZIER")
    pts = [(0, 0.55, -1.2), (0, 2.2, -3.6), (0.15, 2.4, -12.0), (0.4, 1.6, -40.0)]
    sp.bezier_points.add(len(pts) - 1)
    for bp, p_ in zip(sp.bezier_points, pts):
        bp.co = p_
        bp.handle_left_type = bp.handle_right_type = "AUTO"
    cu.bevel_depth = 0.30
    cu.bevel_resolution = 4
    cu.resolution_u = 24
    m_stem = mat_principled("stem", (0.09, 0.20, 0.035), rough=0.5, sheen=0.6)
    cu.materials.append(m_stem)
    stem = link("stem", cu)
    m_leaf = mat_translucent("leaf", (0.05, 0.14, 0.02), rough=0.5, tr=0.2)
    me_leaf = blade("leaf", width=0.42, cup=0.12, curve=-0.10, nu=30, nv=12, tip=0.7, base_w=0.3)
    me_leaf.materials.append(m_leaf)
    leaves = []
    for k, (z, side, ln) in enumerate(((-9.5, 1, 5.2), (-15.0, -1, 5.8))):
        o = link(f"leaf{k}", me_leaf, stem)
        o.location = (0.15 * side, 2.3, z)
        o.rotation_euler = Euler((0, math.radians(28), math.radians(180 if side < 0 else 0) + 0.5 * side))
        o.scale = (ln, ln, ln)
        leaves.append(o)

    # the bee: a round fuzzy body, big glossy eyes, little wings and antennae
    bee = bpy.data.objects.new("bee", None)
    sc.collection.objects.link(bee)
    m_body = mat_bee_body()
    m_eye = mat_principled("eye", (0.004, 0.004, 0.006), rough=0.08, coat=1.0)
    m_white = mat_emit_objcolor("white", 1.0)
    m_cheek = mat_principled("cheek", (0.9, 0.32, 0.30), rough=0.6)
    m_wing = mat_principled("wing", (0.92, 0.96, 1.0), rough=0.12, alpha=0.30)
    m_dark = mat_principled("dark", (0.02, 0.016, 0.014), rough=0.5)
    sph = uv_sphere("bsph", 1.0, 32, 16)
    body = link("bee_body", sph.copy(), bee, m_body)
    body.scale = (0.33, 0.29, 0.28)
    parts = [body]
    for s in (-1, 1):
        e = link(f"eye{s}", sph.copy(), bee, m_eye)
        e.location = (0.255, 0.105 * s, 0.055)
        e.scale = (0.06, 0.068, 0.078)
        hl = link(f"hl{s}", sph.copy(), bee, m_white)
        hl.location = (0.305, 0.095 * s + 0.018, 0.09)
        hl.scale = (0.016,) * 3
        hl.color = (1, 1, 1, 6.0)
        ck = link(f"ck{s}", sph.copy(), bee, m_cheek)
        ck.location = (0.262, 0.185 * s, -0.04)
        ck.scale = (0.02, 0.04, 0.026)
        a1 = link(f"ant{s}", sph.copy(), bee, m_dark)
        a1.location = (0.24, 0.075 * s, 0.30)
        a1.rotation_euler = (0.35 * s, -0.55, 0)
        a1.scale = (0.012, 0.012, 0.075)
        a2 = link(f"antb{s}", sph.copy(), bee, m_dark)
        a2.location = (0.285, 0.105 * s, 0.37)
        a2.scale = (0.026,) * 3
        parts += [e, hl, ck, a1, a2]
    st_ = link("sting", sph.copy(), bee, m_dark)
    st_.location = (-0.33, 0, -0.02)
    st_.scale = (0.05, 0.016, 0.016)
    wings = []
    for s in (-1, 1):
        hinge = bpy.data.objects.new(f"hinge{s}", None)
        sc.collection.objects.link(hinge)
        hinge.parent = bee
        hinge.location = (-0.02, 0.09 * s, 0.22)
        w_ = link(f"wing{s}", sph.copy(), hinge, m_wing)
        w_.location = (-0.07, 0.15 * s, 0.03)
        w_.rotation_euler = (0, 0, -0.35 * s)
        w_.scale = (0.20, 0.11, 0.012)
        wings.append((hinge, s))
    for o in parts + [st_]:
        o.visible_shadow = True

    # rig: lights, backdrop glows, field flowers, bokeh; follows the camera target and scales with the framing
    rig = bpy.data.objects.new("rig", None)
    sc.collection.objects.link(rig)

    def area(name, loc, size, color, energy, aim=(0, 0, 0)):
        ld = bpy.data.lights.new(name, "AREA")
        ld.size = size
        ld.color = color
        ld.energy = energy
        ld.shape = "DISK"
        o = bpy.data.objects.new(name, ld)
        sc.collection.objects.link(o)
        o.parent = rig
        o.location = loc
        d = Vector(aim) - Vector(loc)
        o.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        return o
    lights = {
        "key": (area("key", (-2.6, -3.0, 2.3), 2.6, (1.0, 0.80, 0.58), 230), 230),
        "fill": (area("fill", (2.8, -2.6, -0.5), 3.0, (0.62, 0.55, 0.72), 45), 45),
        "rim": (area("rim", (1.8, 3.0, 1.6), 1.4, (1.0, 0.62, 0.30), 420), 420),
        "rim2": (area("rim2", (-2.2, 2.6, 1.1), 1.1, (1.0, 0.48, 0.38), 180), 180),
    }
    sd = bpy.data.lights.new("sun", "SUN")
    sd.energy = 2.2
    sd.angle = math.radians(4)
    sd.color = (1.0, 0.66, 0.36)
    sun = bpy.data.objects.new("sun", sd)
    sc.collection.objects.link(sun)
    sun.rotation_euler = Euler((math.radians(-72), 0, math.radians(18)))

    emis = mat_emit_objcolor("emit", 1.0)
    sph_l = uv_sphere("sph_l", 1.0, 12, 6)
    sph_l.materials.append(emis)
    bpy.ops.mesh.primitive_plane_add(size=2)
    disc = bpy.context.object.data
    bpy.data.objects.remove(bpy.context.object, do_unlink=True)
    disc_b = disc.copy()
    disc_b.materials.append(mat_glow("bokeh", 0.70, 1.0))
    disc_d = disc.copy()
    disc_d.materials.append(mat_glow("dust", 0.0, 1.0, gauss=True))
    disc_h = disc.copy()
    disc_h.materials.append(mat_glow("halo", 0.0, 1.0, gauss=True))

    def orb(name, me, parent=rig):
        o = bpy.data.objects.new(name, me)
        sc.collection.objects.link(o)
        o.parent = parent
        o.visible_shadow = False
        o.visible_diffuse = False
        o.visible_glossy = False
        o.visible_transmission = False
        return o
    halos = []
    for nm, loc, scl, col in (("sky", (0.0, 22.0, 2.5), (34, 13, 1), (0.62, 0.20, 0.03, 0.26)),
                              ("dusk", (-3.0, 22.5, 11.0), (30, 7, 1), (0.05, 0.05, 0.16, 0.35)),
                              ("horizon", (0.0, 21.5, -0.6), (42, 2.8, 1), (1.0, 0.30, 0.05, 0.45)),
                              ("sun_glow", (2.6, 21.0, 0.4), (9, 6, 1), (1.0, 0.40, 0.08, 1.2)),
                              ("sun_core", (2.6, 20.8, 0.2), (2.6, 2.2, 1), (1.0, 0.72, 0.36, 2.2))):
        o = orb(nm, disc_h)
        o.location = loc
        o.rotation_euler = (math.radians(90), 0, 0)
        o.scale = scl
        o.color = col
        halos.append((o, col[3]))
    bokeh = []
    for k in range(34):
        o = orb(f"bokeh{k}", disc_b)
        bokeh.append({"o": o, "p": (rnd.uniform(-9.5, 9.5), rnd.uniform(8.0, 15.0), rnd.uniform(-4.5, 2.5)),
                      "r": rnd.uniform(0.16, 0.50), "ph": rnd.uniform(0, 6.28), "w": rnd.uniform(0.3, 1.0),
                      "c": rnd.choice([(1.0, 0.60, 0.18), (1.0, 0.72, 0.30), (0.95, 0.48, 0.14), (0.75, 0.55, 0.20)]),
                      "k": rnd.uniform(0.3, 1.0)})
    # far sunflowers of the field (simple: a dark disc and one ring of petals), out of focus, backlit
    me_fdisc = lathe("fdisc", [(0, 0.0), (1.0, -0.05), (0.8, -0.3), (0, -0.35)], 48, mat_split=1)
    me_fdisc.materials.append(m_face)
    me_fdisc.materials.append(m_back)
    field = []
    for k, (x, y, z, s) in enumerate(((-8.5, 13.0, -2.2, 0.55), (-4.6, 15.5, -1.4, 0.42), (5.4, 12.0, -2.6, 0.62),
                                      (9.6, 16.0, -1.2, 0.48), (-11.5, 17.5, -0.6, 0.45), (1.2, 18.5, -1.0, 0.36),
                                      (12.5, 12.5, -3.4, 0.6))):
        f = bpy.data.objects.new(f"field{k}", None)
        sc.collection.objects.link(f)
        f.parent = rig
        f.location = (x, y, z)
        f.rotation_euler = Euler((math.pi / 2 - TILT + rnd.uniform(-0.2, 0.2), 0, rnd.uniform(-0.4, 0.4)))
        f.scale = (s,) * 3
        d = link(f"fd{k}", me_fdisc, f)
        for j in range(16):
            ph = 2 * math.pi * j / 16
            pp = link(f"fp{k}_{j}", me_pet, f)
            pp.location = (0.95 * math.cos(ph), 0.95 * math.sin(ph), -0.05)
            pp.rotation_euler = Euler((0, math.radians(-8), ph))
            pp.scale = (0.75, 0.9, 0.75)
            pp.color = (0.9, 0.85, 0.9, 1)
        # a stem down out of frame
        st = link(f"fs{k}", sph_l.copy(), f)
        st.data.materials.clear()
        st.data.materials.append(m_stem)
        st.location = (0, -7.0, -0.6)
        st.scale = (0.09, 7.0, 0.09)
        field.append(f)

    # pollen motes fixed in the world (three cloud sizes) and sparkles for the landings and dew glints
    dust = []
    for k in range(150):
        L = (1.0, 2.6, 6.5)[k % 3]
        o = orb(f"dust{k}", disc_d, None)
        dust.append({"o": o, "L": L, "p": (rnd.uniform(-2.8, 2.8) * L, rnd.uniform(-1.6, 2.5) * L, rnd.uniform(-1.6, 1.6) * L),
                     "r": rnd.uniform(0.010, 0.022) * L ** 0.8, "ph": rnd.uniform(0, 6.28), "v": rnd.uniform(0.03, 0.08)})
    spark = []
    for k in range(56):
        o = link(f"spark{k}", sph_l, head)
        o.visible_shadow = False
        spark.append({"o": o, "a": 2 * math.pi * (k % 28) / 28 + rnd.uniform(-0.1, 0.1), "s": rnd.uniform(0.7, 1.35),
                      "z": rnd.uniform(-0.3, 1.0), "r": rnd.uniform(0.010, 0.02), "pr": math.sqrt(rnd.uniform(0.02, 1.0))})
    # dew drops on the bud (clear glossy beads) that glint on the intro beats
    m_dew = mat_principled("dew", (1, 1, 1), rough=0.02, trans=1.0)
    dew = []
    for k, (rr, ph) in enumerate(((0.35, 0.6), (0.72, 2.2), (0.55, 3.9), (0.82, 5.1), (0.15, 4.4))):
        o = link(f"dew{k}", uv_sphere(f"dewm{k}", 1.0, 16, 8), head, m_dew)
        o.location = (rr * math.cos(ph), rr * math.sin(ph), 0.07)
        o.scale = (0.045, 0.045, 0.035)
        dew.append(o)
    glints = []
    for k in range(4):
        o = link(f"glint{k}", sph_l, head)
        o.visible_shadow = False
        glints.append(o)

    # camera
    cd = bpy.data.cameras.new("cam")
    cd.lens = LENS
    cd.sensor_width = 36
    cd.sensor_fit = "HORIZONTAL"
    cd.dof.use_dof = True
    cd.dof.aperture_blades = 0
    cd.clip_end = 2000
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
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.010, 0.008, 0.016, 1)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
    return {"head": head, "seeds": seeds, "mod": mod, "time_id": time_id, "mseed": m_seed, "recep": recep,
            "bracts": bracts, "petals": petals, "stem": stem, "bee": bee, "wings": wings, "rig": rig, "lights": lights,
            "halos": halos, "bokeh": bokeh, "dust": dust, "spark": spark, "dew": dew, "glints": glints, "cam": cam,
            "aim": aim, "sun": sun}


# ------------------------------------------------------------------ animation state
def n_front(t):
    """continuous seed count that has popped in by time t."""
    n = TL.NSEED[0]
    for j in range(11):
        u = clamp((t - (TL.T_LAND[j] - TL.RIPPLE)) / TL.RIPPLE)
        n += (TL.NSEED[j + 1] - TL.NSEED[j]) * u
    return n


def r_head(t):
    """radius of the receptacle: it leads the newest ring a little and bounces when a ring lands."""
    r = C * math.sqrt(n_front(t)) + 0.6 * C
    for j, tl in enumerate(TL.T_LAND):
        u = (t - tl) / 0.35
        if 0 <= u < 1:
            r *= 1 + 0.012 * math.sin(math.pi * u) * (1 - u)
    return r


CAM_TAU = 0.45


def r_display(t):
    """head radius the camera frames: it follows each growth with a lag."""
    r = R[0]
    for j in range(11):
        if t > TL.T_LAND[j]:
            r += (R[j + 1] - R[j]) * (1 - math.exp(-(t - TL.T_LAND[j]) / CAM_TAU))
    return r


def petal_open(t):
    return ease((t - TL.T_PET0) / (TL.T_PET1 - TL.T_PET0))


def head_matrix(t):
    sway = Euler((0.012 * math.sin(2 * math.pi * t / 4.1), 0.010 * math.sin(2 * math.pi * t / 5.3 + 1.0),
                  0.014 * math.sin(2 * math.pi * t / 6.7)))
    dip = 0.0
    u = (t - TL.T_BEE_LAND) / 0.5
    if 0 <= u < 1:
        dip = 0.025 * math.sin(math.pi * u) * (1 - u)        # the head nods when the bee lands
    m = HEAD_ROT.to_matrix() @ sway.to_matrix() @ Euler((dip, 0, 0)).to_matrix()
    return m.to_4x4()


def head_point(t, p):
    return head_matrix(t) @ Vector(p)


HF_END = 21.0
HF0 = 2 * R[0] / 0.36                        # frame height at t = 0 (rig size 1)


def camera_pose(t):
    """(target, distance, azimuth deg, elevation deg, fstop, frame height)."""
    def pose_ac(tt):
        if tt < TL.T_A1:
            x = ease(tt / TL.T_A1)
            f, az, el = lerp(0.36, 0.42, x), lerp(-16, -6, x), lerp(6, 7.5, x)
            q = r_display(tt) * 1.08
        elif tt < TL.T_LAND[-1] + 0.4:
            x = (tt - TL.T_A1) / (TL.T_LAND[-1] + 0.4 - TL.T_A1)
            f, az, el = lerp(0.42, 0.47, x), lerp(-6, 7, ease(x)), 7.5
            q = r_display(tt) * 1.05
        else:
            x = ease((tt - TL.T_LAND[-1] - 0.4) / (TL.T_FACE0 - TL.T_LAND[-1] - 0.4))
            f, az, el = 0.47, lerp(7, 3, x), lerp(7.5, 9.0, x)
            q = r_display(tt) * 1.05 + 0.62 * RF * petal_open(tt) * 0.92
            f = lerp(0.47, 0.80, petal_open(tt))
        hf = 2 * q / f
        return Vector((0, 0, 0)), hf / (2 * TANV), az, el, 0.13, hf

    def pose_face(tt):
        hf = 2 * RF / 0.80 * (1 - 0.04 * ease((tt - TL.T_FACE1) / (TL.T_PULL0 - TL.T_FACE1)))
        return Vector((0, 0, 0)), hf / (2 * TANV), 0.0, math.degrees(TILT), 0.16, hf

    def pose_end(tt):
        hf = HF_END * (1 - 0.03 * ease((tt - TL.T_PULL1) / (TL.DUR - TL.T_PULL1)))
        tgt = Vector((0, 0, -0.20 * HF_END))
        return tgt, hf / (2 * TANV), -10.0 + 2.0 * ease((tt - TL.T_PULL1) / (TL.DUR - TL.T_PULL1)), -1.5, 0.30, hf

    def blend(p0, p1, x):
        return (p0[0].lerp(p1[0], x), lerp(p0[1], p1[1], x), lerp(p0[2], p1[2], x), lerp(p0[3], p1[3], x),
                lerp(p0[4], p1[4], x), lerp(p0[5], p1[5], x))
    if t < TL.T_FACE0:
        return pose_ac(t)
    if t < TL.T_PULL0:
        x = ease((t - TL.T_FACE0) / (TL.T_FACE1 - TL.T_FACE0))
        return blend(pose_ac(TL.T_FACE0 - 1e-3), pose_face(t), x)
    x = ease((t - TL.T_PULL0) / (TL.T_PULL1 - TL.T_PULL0))
    p0, p1 = pose_face(t), pose_end(t)
    # pull back in log space of the distance so the move feels even
    tgt, d0, az, el, fs, hf = blend(p0, p1, x)
    d = math.exp(lerp(math.log(p0[1]), math.log(p1[1]), x))
    hf = math.exp(lerp(math.log(p0[5]), math.log(p1[5]), x))
    return tgt, d, az, el, fs, hf


# bee flight: Catmull-Rom through (t, world point) keys; heading from the velocity, facing the camera when it hovers
BEE_A = [(0.6, (-6.5, -2.2, 1.4)), (1.5, (-2.6, -1.9, 0.9)), (2.5, (-1.75, -1.6, 0.3)), (3.5, (-0.1, -1.9, 1.5)),
         (4.5, (1.75, -1.6, 0.45)), (5.0, (1.9, -1.4, 1.1)), (5.7, (4.6, -0.6, 2.6)), (6.3, (8.5, 0.5, 4.5))]
LAND_LOCAL = (1.25, 1.05, 0.10)              # where the bee sits on the face (head local)
BEE_C = [(11.6, (14.0, -4.0, 9.0)), (12.2, (7.0, -4.2, 5.0)), (12.7, (2.4, -2.6, 2.6))]


def catmull(keys, t):
    ts = [k[0] for k in keys]
    if t <= ts[0]:
        return Vector(keys[0][1])
    if t >= ts[-1]:
        return Vector(keys[-1][1])
    i = max(j for j in range(len(ts) - 1) if ts[j] <= t)
    p = [Vector(keys[max(0, min(len(keys) - 1, i + d))][1]) for d in (-1, 0, 1, 2)]
    u = (t - ts[i]) / (ts[i + 1] - ts[i])
    return 0.5 * ((2 * p[1]) + (-p[0] + p[2]) * u + (2 * p[0] - 5 * p[1] + 4 * p[2] - p[3]) * u * u +
                  (-p[0] + 3 * p[1] - 3 * p[2] + p[3]) * u ** 3)


def bee_state(t):
    """(visible, world matrix, wing flap angle)."""
    flap = math.radians(38) + math.radians(36) * math.sin(2 * math.pi * 13.0 * t)
    if t < BEE_A[0][0] or BEE_A[-1][0] < t < BEE_C[0][0]:
        return False, None, flap
    land = head_point(t, LAND_LOCAL)
    if t < BEE_A[-1][0] + 1e-6:
        keys = BEE_A
    else:
        keys = BEE_C + [(TL.T_BEE_LAND, tuple(head_point(TL.T_BEE_LAND, LAND_LOCAL)))]
    if t < TL.T_BEE_LAND or t < BEE_A[-1][0] + 1e-6:
        p = catmull(keys, t)
        v = catmull(keys, t + 0.02) - catmull(keys, t - 0.02)
        sp = v.length / 0.04
        p.z += 0.06 * math.sin(2 * math.pi * t / 0.9) * clamp(1 - sp / 6)
        yaw_v = math.atan2(v.y, v.x)
        look = (Vector((0, 0, 0)) - p)
        yaw_l = math.atan2(look.y, look.x) * 0.3 + math.radians(-90) * 0.7       # mostly toward us, a bit to the bud
        k = clamp(sp / 4.0)
        dyaw = (yaw_v - yaw_l + math.pi) % (2 * math.pi) - math.pi
        yaw = yaw_l + dyaw * k
        pitch = -0.25 * clamp(v.z / 0.04 / 4) * k
        roll = 0.15 * math.sin(2 * math.pi * t / 1.3)
        q_fly = Euler((roll, pitch, yaw)).to_quaternion()
        if t > TL.T_BEE_LAND - 0.35 and keys is not BEE_A:
            # line up with the face for the touchdown
            x = ease((t - (TL.T_BEE_LAND - 0.35)) / 0.35)
            q_land = head_matrix(t).to_quaternion() @ Euler((0, 0, math.radians(-130))).to_quaternion()
            q_fly = q_fly.slerp(q_land, x)
        m = Matrix.Translation(p) @ q_fly.to_matrix().to_4x4()
        return True, m, flap
    # sitting on the face: wings rest, a flutter on the last strum
    hm = head_matrix(t)
    m = Matrix.Translation(head_point(t, LAND_LOCAL)) @ (hm.to_quaternion() @ Euler((0, 0, math.radians(-130))).to_quaternion()).to_matrix().to_4x4()
    u = (t - TL.T_BEE_LAND) / 0.6
    a = math.radians(14) + (flap - math.radians(14)) * clamp(1 - u)
    v = (t - TL.T_HIT) / 0.8
    if 0 <= v < 1:
        a = math.radians(14) + (flap - math.radians(14)) * math.sin(math.pi * v)
    return True, m, a


# ------------------------------------------------------------------ per frame
def apply(S, t):
    hm = head_matrix(t)
    S["head"].matrix_world = hm
    S["mod"][S["time_id"]] = float(t)
    S["seeds"].update_tag()
    nt = S["mseed"].node_tree
    nt.nodes["time"].outputs[0].default_value = t
    lad_m = ease((t - TL.T_BAND[0] + 0.3) / 0.3) * (1 - 0.75 * ease((t - TL.T_PULL0) / (TL.T_PULL1 - TL.T_PULL0)))
    nt.nodes["lad_a"].outputs[0].default_value = t - TL.T_BAND[0] if t >= TL.T_BAND[0] - 0.3 else -100.0
    nt.nodes["lad_m"].outputs[0].default_value = lad_m if t >= TL.T_BAND[0] - 0.3 else 0.0
    u = (t - TL.T_HIT) / 0.9
    nt.nodes["flash"].outputs[0].default_value = 1.4 * math.sin(math.pi * u) * (1 - u) if 0 <= u < 1 else 0.0

    rh = r_head(t)
    S["recep"].location = (0, 0, -0.025)
    S["recep"].scale = (rh, rh, 0.55 * rh + 0.25)
    # bracts: curled forward around the bud, they open back as the head grows
    grow = clamp((rh - R[0]) / (RF - R[0]))
    for b in S["bracts"]:
        o = b["o"]
        ln = (0.55 + 0.32 * rh) * b["l"] * (0.85 if b["row"] else 1.0)
        th = math.radians(lerp(58, -28, ease(grow ** 0.8)) + (12 if b["row"] else 0))
        loc = Vector((rh * 0.93 * math.cos(b["phi"]), rh * 0.93 * math.sin(b["phi"]), -0.10 * rh - 0.02))
        m = Matrix.Translation(loc) @ Matrix.Rotation(b["phi"], 4, "Z") @ Matrix.Rotation(-th, 4, "Y") @ \
            Matrix.Rotation(b["tw"], 4, "X") @ Matrix.Diagonal((ln, ln * 1.1, ln, 1))
        o.matrix_basis = m
    # petals: hidden behind the head until the reveal, then they swing forward and open in a wave around the rim
    for p in S["petals"]:
        o = p["o"]
        t0 = TL.T_PET0 + p["delay"]
        x = (t - t0) / TL.PET_DUR
        if x <= 0:
            o.hide_render = True
            continue
        o.hide_render = False
        e = back_out(x, 1.3)
        th = math.radians(lerp(-115, 10 + 10 * p["row"], e)) + p["tilt"]
        ln = PET_L[p["row"]] * p["l"] * lerp(0.35, 1.0, ease_out(x))
        wob = 0.0
        v = (t - TL.T_HIT) / 0.7
        if 0 <= v < 1:
            wob = math.radians(6) * math.sin(math.pi * v) * (1 - v)
        loc = Vector((rh * 0.96 * math.cos(p["phi"]), rh * 0.96 * math.sin(p["phi"]), -0.09 - 0.05 * p["row"]))
        m = Matrix.Translation(loc) @ Matrix.Rotation(p["phi"], 4, "Z") @ Matrix.Rotation(-(th + wob), 4, "Y") @ \
            Matrix.Rotation(p["tw"], 4, "X") @ Matrix.Diagonal((ln, ln * 1.15, ln, 1))
        o.matrix_basis = m
    # the stem and leaves grow with the head (scaled about the head centre)
    s = rh / RF
    S["stem"].scale = (s, s, s)
    # bee
    vis, bm, a = bee_state(t)
    for o in [S["bee"]] + list(S["bee"].children_recursive):
        o.hide_render = not vis
    if vis:
        S["bee"].matrix_world = bm @ Matrix.Diagonal((BEE_S, BEE_S, BEE_S, 1))
        for hinge, sgn in S["wings"]:
            hinge.rotation_euler = (sgn * a, 0, 0)

    # camera, rig, lights
    tgt, dist, az, el, fstop, hf = camera_pose(t)
    size = hf / HF0
    a_, e_ = math.radians(az), math.radians(el)
    cam, aim = S["cam"], S["aim"]
    aim.location = tgt
    cam.location = (tgt[0] + dist * math.sin(a_) * math.cos(e_), tgt[1] - dist * math.cos(a_) * math.cos(e_),
                    tgt[2] + dist * math.sin(e_))
    focus = (Vector(cam.location) - Vector((0, 0, 0))).length - 0.1 * RF * s
    if vis and t < 7.0:                      # intro: split the focus between the bud and the bee when it is close
        db = (Vector(cam.location) - bm.to_translation()).length
        w_ = clamp(1.6 - abs(bm.to_translation().x) / 1.5) * 0.55
        focus = lerp(focus, db, w_)
    cam.data.dof.focus_distance = max(0.1, focus)
    cam.data.dof.aperture_fstop = fstop / size        # constant blur as the shot scales
    rig = S["rig"]
    rig.location = tgt
    rig.scale = (size, size, size)
    light_in = 0.62 + 0.38 * ease(t / 1.4)
    glow_in = 0.55 + 0.45 * ease(t / 2.0)
    for name, (o, e0) in S["lights"].items():
        o.data.energy = e0 * size * size * light_in
    S["sun"].data.energy = 2.2 * light_in
    for o, k in S["halos"]:
        o.color = (*o.color[:3], k * glow_in)
    for b in S["bokeh"]:
        x, y, z = b["p"]
        b["o"].location = (x + 0.15 * math.sin(0.3 * t + b["ph"]), y, z + 0.12 * math.sin(0.25 * t + 2 * b["ph"]))
        b["o"].scale = (b["r"],) * 3
        tw = 0.75 + 0.25 * math.sin(b["w"] * t * 2.0 + b["ph"])
        b["o"].color = (*b["c"], 0.9 * b["k"] * tw * glow_in)
    for m_ in S["dust"]:
        x, y, z = m_["p"]
        L = m_["L"]
        zz = ((z + 1.6 * L + m_["v"] * L * t) % (3.2 * L)) - 1.6 * L
        m_["o"].location = (x + 0.08 * L * math.sin(0.7 * t + m_["ph"]), y + 0.05 * L * math.cos(0.5 * t + m_["ph"]), zz)
        m_["o"].scale = (m_["r"],) * 3
        m_["o"].color = (1.0, 0.80, 0.45, 2.0 * (0.35 + 0.65 * (0.5 + 0.5 * math.sin(1.3 * t + m_["ph"]))) * glow_in)
    # sparkles: a ring of glints around the rim on each landing, and pollen on the last strum
    bursts = [(tl, R[j + 1], 0.55) for j, tl in enumerate(TL.T_LAND)] + [(TL.T_HIT, RF * 1.0, 1.0)]
    active = [b for b in bursts if 0 <= t - b[0] < b[2]][:2]
    for k, sp in enumerate(S["spark"]):
        bi = k // 28
        o = sp["o"]
        if bi < len(active):
            tb, rr, dur = active[bi]
            u = (t - tb) / dur
            o.hide_render = False
            if dur < 1:
                r = rr * (1.0 + 0.10 * ease_out(u) * sp["s"])
                o.location = (r * math.cos(sp["a"]), r * math.sin(sp["a"]), 0.04 + 0.075 * rr * sp["z"] * ease_out(u))
            else:                                 # a pollen puff rising off the whole face
                r = rr * sp["pr"] * (1 + 0.25 * ease_out(u))
                o.location = (r * math.cos(sp["a"] * 3.1), r * math.sin(sp["a"] * 3.1), 0.1 + 1.6 * sp["s"] * ease_out(u))
            s_ = sp["r"] * (0.9 + 0.35 * rr) * (1 - u) ** 0.7
            o.scale = (s_,) * 3
            o.color = (1.0, 0.62, 0.22, 22.0 * (1 - u) ** 1.5)
        else:
            o.hide_render = True
    # dew: visible on the bud, gone when the head has grown past it; glints on beats 3, 5, 7, 9 of the intro
    for k, o in enumerate(S["dew"]):
        o.hide_render = t > TL.T_LAND[1]
    for k, o in enumerate(S["glints"]):
        tg = 1.5 + 1.0 * k
        u = (t - tg) / 0.45
        if 0 <= u < 1:
            o.hide_render = False
            o.location = S["dew"][k].location + Vector((0.015, 0.015, 0.04))
            o.scale = (0.03 * (1 - u) ** 0.5,) * 3
            o.color = (1.0, 0.92, 0.75, 60.0 * math.sin(math.pi * u) ** 2)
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
    import time as _time
    for t, path in jobs:
        if os.path.exists(path) and a.frames:
            continue
        t0 = _time.time()
        apply(S, t)
        sc.render.filepath = path + ".tmp.png"
        bpy.ops.render.render(write_still=True)
        os.replace(path + ".tmp.png", path)
        print(f"wrote {path} {_time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
