"""Hermit crab teaser: Blender (bpy 4.5) scene + per-frame animation + render. No text on screen.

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
import bmesh
import numpy as np
from mathutils import Euler, Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import shell_geom as G  # noqa: E402
import timeline as TL  # noqa: E402

TEX = os.path.join(HERE, "data", "tex")
H = TL.H
NSH = TL.NSH
LENS = 70.0
TANV = math.tan(math.atan(18.0 * 9 / 16 / LENS))
TANH = 18.0 / LENS
OPEN_C, OPEN_N, OPEN_R = G.opening()
FWD = Vector((OPEN_N[0], OPEN_N[1], 0.0)).normalized()          # crab faces out of the opening
YAW = math.atan2(FWD.x, -FWD.y)                                  # crab local -y = forward
RIGHT = Vector((-FWD.y, FWD.x, 0.0))                              # direction of travel (+x side)
SUN_DIR = Vector((-0.42, -1.0, -0.075)).normalized()              # light travels this way (sun low, behind right)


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
    return x ** 3


def back_out(x, s=1.4):
    x = clamp(x) - 1
    return 1 + (s + 1) * x ** 3 + s * x ** 2


def lerp(a, b, x):
    return a + (b - a) * x


def vlerp(a, b, x):
    return Vector(a).lerp(Vector(b), x)


def node(nt, kind, **kw):
    n = nt.nodes.new(kind)
    for k, v in kw.items():
        setattr(n, k, v)
    return n


# ------------------------------------------------------------------ geometry
def shell_mesh():
    V, U = G.grid()
    nt, nph = V.shape[:2]
    me = bpy.data.meshes.new("shell")
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new("UVMap")
    vs = [[bm.verts.new(tuple(V[i, j])) for j in range(nph)] for i in range(nt)]
    for i in range(nt - 1):
        for j in range(nph):
            j2 = (j + 1) % nph
            f = bm.faces.new((vs[i][j], vs[i + 1][j], vs[i + 1][j2], vs[i][j2]))
            uu = (U[i, j, 0], U[i + 1, j, 0])
            vv0, vv1 = j / nph, (j + 1) / nph
            for lp, uv in zip(f.loops, ((uu[0], vv0), (uu[1], vv0), (uu[1], vv1), (uu[0], vv1))):
                lp[uvl].uv = uv
    tip = bm.verts.new(tuple(V[0].mean(0)))
    for j in range(nph):
        j2 = (j + 1) % nph
        f = bm.faces.new((tip, vs[0][j2], vs[0][j]))
        for lp in f.loops:
            lp[uvl].uv = (0.0, j / nph)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    # outward normals: the tube surface normal should point away from the tube centre
    for p in me.polygons:
        p.use_smooth = True
    return me


def ellipsoid(name, r, seg=48, ring=24):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1, segments=seg, ring_count=ring)
    o = bpy.context.object
    o.name = name
    o.scale = r
    bpy.ops.object.transform_apply(scale=True)
    bpy.ops.object.shade_smooth()
    me = o.data
    bpy.data.objects.remove(o, do_unlink=True)
    return me


def capsule_mesh(name, r0, r1, seg=24):
    """tapered capsule along +z from 0 to 1 (radii r0 at 0 and r1 at 1, in units of length 1)."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    rows = []
    prof = []
    for k in range(7):                                  # bottom cap
        a = -math.pi / 2 + (math.pi / 2) * k / 6
        prof.append((r0 * math.cos(a), r0 * math.sin(a)))
    for k in range(1, 7):                               # top cap
        a = (math.pi / 2) * k / 6
        prof.append((r1 * math.cos(a), 1 + r1 * math.sin(a)))
    for rr, z in prof:
        ring = [bm.verts.new((max(rr, 1e-4) * math.cos(2 * math.pi * s / seg), max(rr, 1e-4) * math.sin(2 * math.pi * s / seg), z))
                for s in range(seg)]
        rows.append(ring)
    for a, b in zip(rows, rows[1:]):
        for s in range(seg):
            s2 = (s + 1) % seg
            bm.faces.new((a[s], a[s2], b[s2], b[s]))
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return me


def cone_mesh(name, r0, length, bend=0.0, seg=20, rows=10):
    """curved tapered finger along +z (tip at z = length), bent toward -x by `bend`."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    R = []
    for k in range(rows + 1):
        f = k / rows
        z = length * f
        x = -bend * f * f
        r = r0 * (1 - f) ** 0.8 + 0.004
        R.append([bm.verts.new((x + r * math.cos(2 * math.pi * s / seg), r * 0.8 * math.sin(2 * math.pi * s / seg), z)) for s in range(seg)])
    for a, b in zip(R, R[1:]):
        for s in range(seg):
            s2 = (s + 1) % seg
            bm.faces.new((a[s], a[s2], b[s2], b[s]))
    c0 = bm.verts.new((0, 0, 0))
    for s in range(seg):
        bm.faces.new((c0, R[0][(s + 1) % seg], R[0][s]))
    c1 = bm.verts.new((-bend, 0, length + 0.002))
    for s in range(seg):
        bm.faces.new((c1, R[-1][s], R[-1][(s + 1) % seg]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return me


def abdomen_mesh():
    """soft curled abdomen: a short fat log-spiral tube that curls to the crab's right, behind the body (+y)."""
    me = bpy.data.meshes.new("abdomen")
    bm = bmesh.new()
    nt, nph = 40, 28
    rows = []
    for i in range(nt + 1):
        f = i / nt
        a = 1.9 * f                                     # curl angle
        rad = 0.17 * (1 - 0.7 * f) + 0.012
        rc = 0.13
        c = (rc * (math.cos(a) - 1) * -1.0, 0.05 + rc * math.sin(a) + 0.12 * f, -0.05 - 0.10 * f)
        tdir = Vector((rc * math.sin(a), rc * math.cos(a) + 0.12, -0.10)).normalized()
        n1 = tdir.cross(Vector((0, 0, 1))).normalized()
        n2 = n1.cross(tdir).normalized()
        rows.append([bm.verts.new(Vector(c) + rad * (math.cos(2 * math.pi * s / nph) * n1 + 0.85 * math.sin(2 * math.pi * s / nph) * n2))
                     for s in range(nph)])
    for a, b in zip(rows, rows[1:]):
        for s in range(nph):
            s2 = (s + 1) % nph
            bm.faces.new((a[s], a[s2], b[s2], b[s]))
    end = bm.verts.new(sum((v.co for v in rows[-1]), Vector()) / nph)
    for s in range(nph):
        bm.faces.new((end, rows[-1][s], rows[-1][(s + 1) % nph]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return me


# ------------------------------------------------------------------ materials
def mat_principled(name, rgb, rough, coat=0.0, sss=0.0, sss_r=(0.1, 0.05, 0.03), spec=0.5):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*rgb, 1)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Coat Weight"].default_value = coat
    p.inputs["Coat Roughness"].default_value = 0.06
    p.inputs["Specular IOR Level"].default_value = spec
    if sss:
        p.inputs["Subsurface Weight"].default_value = sss
        p.inputs["Subsurface Radius"].default_value = sss_r
        p.inputs["Subsurface Scale"].default_value = 0.05
    return m


def mat_shell(name, img):
    """outside: painted texture, glossy; inside (back faces): pink nacre with thin-film sheen; lip (rim) cream."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    out = nt.nodes["Material Output"]
    p = nt.nodes["Principled BSDF"]
    t = node(nt, "ShaderNodeTexImage")
    t.image = img
    t.interpolation = "Cubic"
    t.extension = "EXTEND"
    nt.links.new(t.outputs["Color"], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.30
    p.inputs["Coat Weight"].default_value = 0.6
    p.inputs["Coat Roughness"].default_value = 0.08
    p.inputs["Subsurface Weight"].default_value = 0.12
    p.inputs["Subsurface Radius"].default_value = (0.12, 0.07, 0.05)
    p.inputs["Subsurface Scale"].default_value = 0.03
    inner = node(nt, "ShaderNodeBsdfPrincipled")
    inner.inputs["Base Color"].default_value = (0.93, 0.62, 0.58, 1)
    inner.inputs["Roughness"].default_value = 0.18
    inner.inputs["Coat Weight"].default_value = 1.0
    inner.inputs["Coat Roughness"].default_value = 0.04
    try:
        inner.inputs["Thin Film Thickness"].default_value = 420.0
    except KeyError:
        pass
    geo = node(nt, "ShaderNodeNewGeometry")
    mix = node(nt, "ShaderNodeMixShader")
    nt.links.new(geo.outputs["Backfacing"], mix.inputs[0])
    nt.links.new(p.outputs[0], mix.inputs[1])
    nt.links.new(inner.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return m


def mat_emit_objcolor(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    oi = node(nt, "ShaderNodeObjectInfo")
    em = node(nt, "ShaderNodeEmission")
    nt.links.new(oi.outputs["Color"], em.inputs["Color"])
    nt.links.new(oi.outputs["Alpha"], em.inputs["Strength"])
    nt.links.new(em.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    return m


def mat_glow(name, edge0, edge1, gauss=False):
    """additive soft disc on a 2x2 plane (camera-facing bokeh): emission = obj colour * obj alpha * falloff."""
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


def mat_banded(name, c0, c1, scale, rough=0.4):
    """leg bands: wave texture along object z."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    tc = node(nt, "ShaderNodeTexCoord")
    w = node(nt, "ShaderNodeTexWave", wave_type="BANDS", bands_direction="Z")
    w.inputs["Scale"].default_value = scale
    w.inputs["Distortion"].default_value = 0.0
    nt.links.new(tc.outputs["Object"], w.inputs["Vector"])
    ramp = node(nt, "ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.45
    ramp.color_ramp.elements[1].position = 0.62
    ramp.color_ramp.elements[0].color = (*c0, 1)
    ramp.color_ramp.elements[1].color = (*c1, 1)
    nt.links.new(w.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = rough
    p.inputs["Coat Weight"].default_value = 0.35
    p.inputs["Subsurface Weight"].default_value = 0.15
    p.inputs["Subsurface Radius"].default_value = (0.1, 0.04, 0.02)
    p.inputs["Subsurface Scale"].default_value = 0.02
    return m


def mat_sand():
    """wet sand at low tide: ripples and grain (bump, fixed in the world), wet glossy patches, sea far away."""
    m = bpy.data.materials.new("sand")
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    tc = node(nt, "ShaderNodeTexCoord")
    # wetness: large soft noise patches, wetter toward the sea (+y)
    nz = node(nt, "ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 0.09
    nz.inputs["Detail"].default_value = 3.0
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    sep = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs[0])
    yr = node(nt, "ShaderNodeMapRange")
    yr.inputs["From Min"].default_value = -10.0
    yr.inputs["From Max"].default_value = 60.0
    yr.inputs["To Min"].default_value = -0.15
    yr.inputs["To Max"].default_value = 0.35
    nt.links.new(sep.outputs["Y"], yr.inputs["Value"])
    add = node(nt, "ShaderNodeMath", operation="ADD")
    nt.links.new(nz.outputs["Fac"], add.inputs[0])
    nt.links.new(yr.outputs["Result"], add.inputs[1])
    wet = node(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    wet.inputs["From Min"].default_value = 0.46
    wet.inputs["From Max"].default_value = 0.62
    nt.links.new(add.outputs[0], wet.inputs["Value"])
    # sea: far away (y > 120) the ground turns into calm water
    sea = node(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    sea.inputs["From Min"].default_value = 110.0
    sea.inputs["From Max"].default_value = 140.0
    nt.links.new(sep.outputs["Y"], sea.inputs["Value"])
    wet2 = node(nt, "ShaderNodeMath", operation="MAXIMUM")
    nt.links.new(wet.outputs["Result"], wet2.inputs[0])
    nt.links.new(sea.outputs["Result"], wet2.inputs[1])
    # colour
    grain = node(nt, "ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = 60.0
    grain.inputs["Detail"].default_value = 2.0
    nt.links.new(tc.outputs["Object"], grain.inputs["Vector"])
    cr = node(nt, "ShaderNodeValToRGB")
    cr.color_ramp.elements[0].color = (0.52, 0.38, 0.26, 1)
    cr.color_ramp.elements[1].color = (0.70, 0.54, 0.38, 1)
    nt.links.new(grain.outputs["Fac"], cr.inputs["Fac"])
    mixc = node(nt, "ShaderNodeMix", data_type="RGBA")
    nt.links.new(wet2.outputs[0], mixc.inputs["Factor"])
    nt.links.new(cr.outputs["Color"], mixc.inputs[6])
    mixc.inputs[7].default_value = (0.24, 0.16, 0.11, 1)
    mixs = node(nt, "ShaderNodeMix", data_type="RGBA")
    nt.links.new(sea.outputs["Result"], mixs.inputs["Factor"])
    nt.links.new(mixc.outputs[2], mixs.inputs[6])
    mixs.inputs[7].default_value = (0.05, 0.06, 0.08, 1)
    nt.links.new(mixs.outputs[2], p.inputs["Base Color"])
    rough = node(nt, "ShaderNodeMapRange")
    rough.inputs["To Min"].default_value = 0.62
    rough.inputs["To Max"].default_value = 0.07
    nt.links.new(wet2.outputs[0], rough.inputs["Value"])
    nt.links.new(rough.outputs["Result"], p.inputs["Roughness"])
    # bump: ripples (parallel to the shore, wavelength about 0.7 units) + grain; flatter where wet
    wv = node(nt, "ShaderNodeTexWave", wave_type="BANDS", bands_direction="Y")
    wv.inputs["Scale"].default_value = 0.09
    wv.inputs["Distortion"].default_value = 6.0
    wv.inputs["Detail"].default_value = 2.0
    wv.inputs["Detail Scale"].default_value = 1.5
    nt.links.new(tc.outputs["Object"], wv.inputs["Vector"])
    bsum = node(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
    nt.links.new(grain.outputs["Fac"], bsum.inputs[0])
    bsum.inputs[1].default_value = 0.25
    nt.links.new(wv.outputs["Fac"], bsum.inputs[2])
    bump = node(nt, "ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.02
    sbr = node(nt, "ShaderNodeMapRange")
    sbr.inputs["To Min"].default_value = 0.35
    sbr.inputs["To Max"].default_value = 0.04
    nt.links.new(wet2.outputs[0], sbr.inputs["Value"])
    nt.links.new(sbr.outputs["Result"], bump.inputs["Strength"])
    nt.links.new(bsum.outputs[0], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], p.inputs["Normal"])
    return m


def world_sky(w):
    """golden-hour sky: a warm horizon band, pink above, dusk violet high up, a sun glow low behind on the right."""
    w.use_nodes = True
    nt = w.node_tree
    bg = nt.nodes["Background"]
    tc = node(nt, "ShaderNodeTexCoord")
    sep = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    ramp = node(nt, "ShaderNodeValToRGB")
    els = ramp.color_ramp.elements
    els[0].position, els[0].color = 0.0, (0.30, 0.14, 0.08, 1)
    els[1].position, els[1].color = 0.5, (1.00, 0.52, 0.24, 1)
    for pos, col in ((0.52, (1.0, 0.60, 0.36, 1)), (0.58, (0.95, 0.50, 0.42, 1)), (0.70, (0.52, 0.34, 0.46, 1)),
                     (1.0, (0.16, 0.14, 0.30, 1))):
        e = els.new(pos)
        e.color = col
    mr = node(nt, "ShaderNodeMapRange")                 # z in [-1, 1] -> [0, 1]
    mr.inputs["From Min"].default_value = -1.0
    mr.inputs["From Max"].default_value = 1.0
    nt.links.new(sep.outputs["Z"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], ramp.inputs["Fac"])
    dot = node(nt, "ShaderNodeVectorMath", operation="DOT_PRODUCT")
    nt.links.new(tc.outputs["Generated"], dot.inputs[0])
    dot.inputs[1].default_value = tuple(-SUN_DIR)
    mx = node(nt, "ShaderNodeMath", operation="MAXIMUM")
    nt.links.new(dot.outputs["Value"], mx.inputs[0])
    mx.inputs[1].default_value = 0.0
    p1 = node(nt, "ShaderNodeMath", operation="POWER")
    nt.links.new(mx.outputs[0], p1.inputs[0])
    p1.inputs[1].default_value = 6.0
    p2 = node(nt, "ShaderNodeMath", operation="POWER")
    nt.links.new(mx.outputs[0], p2.inputs[0])
    p2.inputs[1].default_value = 300.0
    s = node(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
    nt.links.new(p2.outputs[0], s.inputs[0])
    s.inputs[1].default_value = 14.0
    nt.links.new(p1.outputs[0], s.inputs[2])
    sc = node(nt, "ShaderNodeVectorMath", operation="SCALE")
    sc.inputs[0].default_value = (1.0, 0.62, 0.30)
    nt.links.new(s.outputs[0], sc.inputs["Scale"])
    addc = node(nt, "ShaderNodeVectorMath", operation="ADD")
    nt.links.new(ramp.outputs["Color"], addc.inputs[0])
    nt.links.new(sc.outputs[0], addc.inputs[1])
    nt.links.new(addc.outputs[0], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 1.0
    return bg


# ------------------------------------------------------------------ scene
IMG = {}


def tex(name):
    if name not in IMG:
        IMG[name] = bpy.data.images.load(os.path.join(TEX, name), check_existing=True)
    return IMG[name]


def shell_tex(i, t):
    if i == 0:
        return f"s00_p{TL.paint_step0(t):02d}.png"
    if i == NSH - 1:
        return "s09_final.png"
    return f"s{i:02d}_p{TL.BORN[i]:02d}.png"


def row_x():
    X = [0.0] * NSH
    w = [G.EXTENT[0] * h for h in H]
    for i in range(1, NSH):
        X[i] = X[i - 1] + w[i - 1] / 2 + 0.16 + 0.22 * H[i - 1] + w[i] / 2
    left, right = X[0] - w[0] / 2, X[-1] + w[-1] / 2
    return X, 0.5 * (left + right), right - left


XS, XC, WROW = row_x()


def build():
    sc = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    rnd = random.Random(11)
    col = sc.collection

    def obj(name, me, parent=None, mat=None):
        o = bpy.data.objects.new(name, me)
        col.objects.link(o)
        if parent is not None:
            o.parent = parent
        if mat is not None:
            o.data.materials.clear()
            o.data.materials.append(mat)
        return o

    # shells
    me_sh = shell_mesh()
    lip = mat_principled("lip", (0.95, 0.86, 0.74), 0.25, coat=0.5)
    shells = []
    for i in range(NSH):
        m = mat_shell(f"shell{i}", tex(shell_tex(i, 0.0 if i else 0.0)))
        o = bpy.data.objects.new(f"shell{i}", me_sh)
        col.objects.link(o)
        if not o.data.materials:
            o.data.materials.append(m)
            o.data.materials.append(lip)
        o.material_slots[0].link = "OBJECT"
        o.material_slots[0].material = m
        o.material_slots[1].link = "OBJECT"
        o.material_slots[1].material = lip
        sol = o.modifiers.new("solid", "SOLIDIFY")
        sol.thickness = 0.012
        sol.offset = -1
        sol.use_rim = True
        sol.material_offset_rim = 1
        o.location = (XS[i], 0.0, 0.0)
        o.scale = (H[i],) * 3
        shells.append({"o": o, "mat": m})

    # crab (built at size 1: it fits the first shell; local -y = forward, z up, root = body centre)
    root = bpy.data.objects.new("crab", None)
    col.objects.link(root)
    body_pivot = bpy.data.objects.new("bodyp", None)
    col.objects.link(body_pivot)
    body_pivot.parent = root
    red = mat_principled("carapace", (0.80, 0.20, 0.07), 0.38, coat=0.45, sss=0.25, sss_r=(0.12, 0.04, 0.02))
    cream = mat_principled("cream", (0.96, 0.80, 0.62), 0.45, coat=0.2, sss=0.2)
    eye_m = mat_principled("eye", (0.012, 0.010, 0.012), 0.06, coat=1.0)
    hi_m = mat_emit_objcolor("eyehi")
    peach = mat_principled("abdomen", (0.96, 0.66, 0.52), 0.48, coat=0.15, sss=0.45, sss_r=(0.2, 0.08, 0.05))
    legm = mat_banded("legs", (0.84, 0.26, 0.08), (0.97, 0.84, 0.66), 2.2)
    clawm = mat_principled("claw", (0.86, 0.30, 0.10), 0.34, coat=0.55, sss=0.2, sss_r=(0.12, 0.04, 0.02))
    tipm = mat_principled("tip", (0.97, 0.88, 0.74), 0.3, coat=0.5)

    body = obj("body", ellipsoid("body_me", (0.25, 0.20, 0.165)), body_pivot, red)
    body.location = (0, 0.03, 0)
    face = obj("face", ellipsoid("face_me", (0.20, 0.08, 0.10)), body_pivot, cream)
    face.location = (0, -0.115, -0.045)
    abd = obj("abdomen", abdomen_mesh(), body_pivot, peach)
    eyes = []
    for sgn in (-1, 1):
        piv = bpy.data.objects.new(f"stalkp{sgn}", None)
        col.objects.link(piv)
        piv.parent = body_pivot
        piv.location = (0.075 * sgn, -0.13, 0.09)
        st = obj(f"stalk{sgn}", capsule_mesh(f"stalk_me{sgn}", 0.10, 0.08), piv, red)
        st.scale = (0.24, 0.24, 0.22)                    # radius 0.024, length 0.22
        ey = obj(f"eye{sgn}", ellipsoid(f"eye_me{sgn}", (0.050, 0.050, 0.056)), piv, eye_m)
        ey.location = (0, 0, 0.24)
        hl = obj(f"hi{sgn}", ellipsoid(f"hi_me{sgn}", (0.013, 0.013, 0.013), 12, 6), ey, hi_m)
        hl.location = (0.016 * sgn - 0.004, -0.040, 0.022)
        hl.color = (1, 0.97, 0.92, 6.0)
        hl.visible_shadow = False
        eyes.append({"piv": piv, "eye": ey, "sgn": sgn})
    # antennae (thin curves)
    ants = []
    for sgn in (-1, 1):
        cu = bpy.data.curves.new(f"ant{sgn}", "CURVE")
        cu.dimensions = "3D"
        cu.bevel_depth = 0.0045
        cu.bevel_resolution = 3
        sp = cu.splines.new("BEZIER")
        sp.bezier_points.add(1)
        a, b = sp.bezier_points
        a.co = (0.035 * sgn, -0.17, 0.02)
        a.handle_left = (0.035 * sgn, -0.12, 0.0)
        a.handle_right = (0.06 * sgn, -0.26, 0.12)
        b.co = (0.22 * sgn, -0.30, 0.34)
        b.handle_left = (0.15 * sgn, -0.33, 0.22)
        b.handle_right = (0.28 * sgn, -0.28, 0.40)
        o = obj(f"ant{sgn}", cu, body_pivot, red)
        ants.append(o)
    # claws: shoulder pivot -> arm capsule, palm, fixed finger, moving finger. Big claw on the crab's right (-x).
    claws = []
    for sgn, k in ((-1, 1.0), (1, 0.66)):
        sh = bpy.data.objects.new(f"shoulder{sgn}", None)
        col.objects.link(sh)
        sh.parent = body_pivot
        sh.location = (0.15 * sgn, -0.12, -0.06)
        arm = obj(f"arm{sgn}", capsule_mesh(f"arm_me{sgn}", 0.32, 0.26), sh, clawm)
        arm.scale = (0.11 * k, 0.11 * k, 0.13 * k)
        arm.rotation_euler = (math.radians(100), 0, math.radians(-20 * sgn))
        palm_p = bpy.data.objects.new(f"palmp{sgn}", None)
        col.objects.link(palm_p)
        palm_p.parent = sh
        palm_p.location = (0.035 * sgn * k, -0.13 * k, -0.02 * k)
        palm = obj(f"palm{sgn}", ellipsoid(f"palm_me{sgn}", (0.085 * k, 0.11 * k, 0.07 * k)), palm_p, clawm)
        palm.rotation_euler = (math.radians(-8), 0, math.radians(-14 * sgn))
        f1 = obj(f"fix{sgn}", cone_mesh(f"fix_me{sgn}", 0.034 * k, 0.12 * k, bend=0.03 * k * sgn), palm_p, tipm)
        f1.location = (0.03 * sgn * k, -0.08 * k, -0.02 * k)
        f1.rotation_euler = (math.radians(95), 0, math.radians(-10 * sgn))
        f2p = bpy.data.objects.new(f"dacp{sgn}", None)
        col.objects.link(f2p)
        f2p.parent = palm_p
        f2p.location = (-0.03 * sgn * k, -0.08 * k, 0.025 * k)
        f2 = obj(f"dac{sgn}", cone_mesh(f"dac_me{sgn}", 0.030 * k, 0.12 * k, bend=-0.03 * k * sgn), f2p, tipm)
        f2.rotation_euler = (math.radians(85), 0, math.radians(-6 * sgn))
        claws.append({"sh": sh, "palm": palm_p, "dac": f2p, "sgn": sgn, "k": k})
    # walking legs: 2 per side, two segments each; posed every frame by a 2-bone solve
    seg_me = capsule_mesh("seg_me", 1.0, 0.8)
    legs = []
    for sgn in (-1, 1):
        for k, (hy, ph) in enumerate(((-0.03, 0.0), (0.07, math.pi))):
            a = obj(f"femur{sgn}{k}", seg_me, None, legm)
            b = obj(f"tibia{sgn}{k}", seg_me, None, legm)
            legs.append({"a": a, "b": b, "hip": Vector((0.20 * sgn, hy, -0.05)), "sgn": sgn, "k": k,
                         "rest": Vector((0.43 * sgn, hy - 0.10 + 0.10 * k, -0.30)), "ph": ph + (sgn > 0) * math.pi,
                         "l1": 0.20, "l2": 0.26})

    # sand
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 0, 0))
    sand = bpy.context.object
    sand.name = "sand"
    sand.scale = (1200, 1200, 1)
    sand.data.materials.append(mat_sand())
    # pebbles fixed in the world (scale reference)
    pm = [mat_principled(f"pebble{k}", c, r, coat=cc) for k, (c, r, cc) in
          enumerate((((0.30, 0.25, 0.22), 0.25, 0.4), ((0.55, 0.48, 0.42), 0.35, 0.3), ((0.18, 0.15, 0.14), 0.2, 0.5),
                     ((0.70, 0.60, 0.52), 0.3, 0.2)))]
    peb = []
    for k in range(70):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=1)
        o = bpy.context.object
        o.name = f"peb{k}"
        bpy.ops.object.shade_smooth()
        while True:
            x = rnd.uniform(-8, 40)
            y = rnd.choice([rnd.uniform(-9, -1.2), rnd.uniform(2.2, 30)])
            if y > 0 or x < XS[-1] + 6:
                break
        r = rnd.uniform(0.02, 0.09) * (1 + 0.04 * abs(y))
        o.location = (x, y, r * 0.25)
        o.scale = (r * rnd.uniform(1.0, 1.6), r * rnd.uniform(0.8, 1.3), r * rnd.uniform(0.45, 0.7))
        o.rotation_euler = (0, 0, rnd.uniform(0, 6.28))
        o.data.materials.append(rnd.choice(pm))
        peb.append(o)

    rig = bpy.data.objects.new("rig", None)
    col.objects.link(rig)

    def area(name, loc, size, color, energy):
        ld = bpy.data.lights.new(name, "AREA")
        ld.size = size
        ld.color = color
        ld.energy = energy
        ld.shape = "DISK"
        o = bpy.data.objects.new(name, ld)
        col.objects.link(o)
        o.parent = rig
        o.location = loc
        c = o.constraints.new("TRACK_TO")
        c.target = rig
        c.track_axis = "TRACK_NEGATIVE_Z"
        c.up_axis = "UP_Y"
        return o
    lights = {
        "key": (area("key", (-2.2, -3.0, 1.6), 2.4, (1.0, 0.78, 0.58), 130), 130),
        "fill": (area("fill", (2.6, -2.4, 0.5), 3.0, (0.75, 0.62, 0.80), 35), 35),
        "rim": (area("rim", (1.6, 3.0, 1.2), 1.4, (1.0, 0.62, 0.30), 260), 260),
    }
    sd = bpy.data.lights.new("sun", "SUN")
    sd.energy = 4.0
    sd.angle = math.radians(2.5)
    sd.color = (1.0, 0.60, 0.30)
    sun = bpy.data.objects.new("sun", sd)
    col.objects.link(sun)
    sun.rotation_euler = SUN_DIR.to_track_quat("-Z", "Y").to_euler()

    # bokeh: glints on the far sea and haze, camera-facing soft discs (children of the rig)
    bpy.ops.mesh.primitive_plane_add(size=2)
    disc = bpy.context.object.data
    bpy.data.objects.remove(bpy.context.object, do_unlink=True)
    disc_b = disc.copy()
    disc_b.materials.append(mat_glow("bokeh", 0.70, 1.0))
    disc_h = disc.copy()
    disc_h.materials.append(mat_glow("halo", 0.0, 1.0, gauss=True))
    sph = ellipsoid("sph", (1, 1, 1), 12, 6)
    sph.materials.append(mat_emit_objcolor("emit"))

    def orb(name, me):
        o = bpy.data.objects.new(name, me)
        col.objects.link(o)
        o.parent = rig
        o.visible_shadow = False
        o.visible_diffuse = False
        o.visible_glossy = False
        return o
    bokeh = []
    for k in range(34):
        o = orb(f"bokeh{k}", disc_b)
        bokeh.append({"o": o, "p": (rnd.uniform(-6.5, 7.5), rnd.uniform(7.0, 11.0), rnd.uniform(-0.15, 0.55)),
                      "r": rnd.uniform(0.10, 0.30), "ph": rnd.uniform(0, 6.28), "w": rnd.uniform(0.5, 1.4),
                      "c": rnd.choice([(1.0, 0.62, 0.28), (1.0, 0.74, 0.42), (1.0, 0.52, 0.30), (0.95, 0.60, 0.55)]),
                      "k": rnd.uniform(0.3, 1.0)})
    halo = orb("halo", disc_h)
    halo.location = (3.2, 10.0, 0.8)
    halo.scale = (6.0, 3.2, 1)
    halo.color = (1.0, 0.55, 0.25, 0.35)
    # glints on the wet sand, fixed in the world
    glints = []
    for k in range(90):
        o = bpy.data.objects.new(f"glint{k}", sph)
        col.objects.link(o)
        o.visible_shadow = False
        x, y = rnd.uniform(-6, 38), rnd.uniform(-5, 12)
        if -1.0 < y < 1.6 and x < XS[-1] + 3:
            y += 3.0
        glints.append({"o": o, "p": (x, y, 0.004), "r": rnd.uniform(0.004, 0.010), "ph": rnd.uniform(0, 6.28),
                       "w": rnd.uniform(1.5, 4.0)})
    # sand puffs at each landing and the shell glints in C
    grains = []
    gm = mat_principled("grain", (0.62, 0.47, 0.33), 0.6)
    for k in range(36):
        o = obj(f"grain{k}", sph, None, None)
        o.data = sph
        o.material_slots  # noqa
        grains.append({"o": o, "a": rnd.uniform(0, 6.28), "v": rnd.uniform(0.6, 1.2), "up": rnd.uniform(0.5, 1.2),
                       "r": rnd.uniform(0.006, 0.012)})
    gsph = ellipsoid("gsph", (1, 1, 1), 10, 5)
    gsph.materials.append(gm)
    for g_ in grains:
        g_["o"].data = gsph
    stars = []
    for k in range(NSH):
        o = orb(f"star{k}", disc_h)
        o.parent = None
        stars.append(o)

    # camera
    cd = bpy.data.cameras.new("cam")
    cd.lens = LENS
    cd.sensor_width = 36
    cd.sensor_fit = "HORIZONTAL"
    cd.dof.use_dof = True
    cd.clip_start = 0.01
    cd.clip_end = 3000
    cam = bpy.data.objects.new("cam", cd)
    col.objects.link(cam)
    sc.camera = cam
    aim = bpy.data.objects.new("aim", None)
    col.objects.link(aim)
    c = cam.constraints.new("TRACK_TO")
    c.target = aim
    c.track_axis = "TRACK_NEGATIVE_Z"
    c.up_axis = "UP_Y"
    for b in bokeh + [{"o": halo}] + [{"o": s} for s in stars]:
        cr = b["o"].constraints.new("COPY_ROTATION")
        cr.target = cam

    w = sc.world or bpy.data.worlds.new("world")
    sc.world = w
    world_sky(w)
    return {"shells": shells, "root": root, "bodyp": body_pivot, "abd": abd, "eyes": eyes, "ants": ants,
            "claws": claws, "legs": legs, "rig": rig, "lights": lights, "bokeh": bokeh, "halo": halo,
            "glints": glints, "grains": grains, "stars": stars, "cam": cam, "aim": aim, "sun": sun}


# ------------------------------------------------------------------ animation state
def open_pos(i):
    """opening centre and outward normal of shell i (world)."""
    c = Vector(OPEN_C) * H[i] + Vector((XS[i], 0, 0))
    return c


def seat(i, cs):
    """crab root position when it sits in shell i at size cs: body centre a bit outside the opening, pushed out more
    when the crab is too big for the shell."""
    over = max(0.0, cs / H[i] - 1.0)
    c = open_pos(i)
    p = c + FWD * (0.02 * cs + 0.55 * over * H[i]) + Vector((0, 0, 0.35 * over * 0.30 * H[i]))
    return p


def walk_pos(i, cs):
    """crab root standing on the sand in front of shell i."""
    c = open_pos(i)
    return Vector((c.x, c.y, 0.0)) + FWD * (0.30 * cs) + Vector((0, 0, 0.31 * cs))


def crab_state(t):
    """dict: pos, yaw, size, squash (sx, sz), out (abdomen shown), walk phase/amount, eye params, claw params."""
    cs = TL.crab_size(t)
    i = TL.home(t)
    j = TL.moving(t)
    st = {"size": cs, "yaw": YAW, "sq": (1.0, 1.0), "abd": False, "walk": 0.0, "wph": 0.0, "eye_up": 1.0,
          "blink": 0.0, "look": 0.0, "claw_open": 0.15, "claw_lift": 0.0, "lean": 0.0, "hide": 0.0, "shell_rock": {}}
    if j is None:
        st["pos"] = seat(i, cs)
    else:
        t0 = TL.T_OUT[j]
        p = (t - t0) / (TL.LAND - TL.OUT)               # 0..1 over the move (0.5 s)
        a, b = seat(j, cs), seat(j + 1, cs)
        wa, wb = walk_pos(j, cs), walk_pos(j + 1, cs)
        if p < 0.16:
            st["pos"] = vlerp(a, wa, ease_out(p / 0.16))
        elif p < 0.84:
            q = (p - 0.16) / 0.68
            pos = vlerp(wa, wb, ease(q))
            pos.z += 0.10 * cs * abs(math.sin(math.pi * q * 3))   # three little skips
            st["pos"] = pos
            st["walk"] = math.sin(math.pi * q) ** 0.5
            st["wph"] = q * 6 * math.pi
            st["lean"] = 0.18 * math.sin(math.pi * q)
        else:
            st["pos"] = vlerp(wb, b, ease_in((p - 0.84) / 0.16) * 0.6 + 0.4 * ((p - 0.84) / 0.16))
        st["abd"] = True
        st["claw_open"] = 0.5
        st["eye_up"] = 1.0
    # A: hidden at first, eyes pop out at T_EYES, body peeks out at T_PEEK
    if t < TL.T_PEEK + 0.35:
        h = 1 - back_out((t - TL.T_PEEK) / 0.35, 1.2)
        st["hide"] = clamp(h, 0.0, 1.0) if t >= TL.T_PEEK else 1.0
        st["eye_up"] = clamp(back_out((t - TL.T_EYES) / 0.3, 1.8), 0.0, 1.3) if t >= TL.T_EYES else 0.0
    # tells: the old shell rocks, the crab squeezes (an eighth before it pops out)
    for jj, t0 in enumerate(TL.T_MOVE):
        u = (t - t0) / (TL.OUT - TL.TELL)
        if 0 <= u < 1:
            w = math.sin(math.pi * u)
            st["sq"] = (1 + 0.07 * w * math.sin(4 * math.pi * u), 1 - 0.07 * w * math.sin(4 * math.pi * u))
            st["shell_rock"][jj] = math.radians(7) * w * math.sin(4 * math.pi * u)
            st["eye_up"] = 1 - 0.25 * w
    # landings: the new shell squashes a little and the crab settles
    for jj, tl in enumerate(TL.T_LAND):
        u = (t - tl) / 0.25
        if 0 <= u < 1:
            st["shell_rock"][jj + 1] = st["shell_rock"].get(jj + 1, 0.0) - math.radians(4) * math.sin(math.pi * u) * (1 - u)
            st["sq"] = (1 + 0.06 * math.sin(math.pi * u) * (1 - u), 1 - 0.06 * math.sin(math.pi * u) * (1 - u))
    # blinks (A, after every second landing, at the end)
    blinks = list(TL.T_BLINK) + [tl + 0.12 for tl in TL.T_LAND[1::2]] + [16.0, 17.75, 18.6]
    for tb in blinks:
        u = (t - tb) / 0.16
        if 0 <= u < 1:
            st["blink"] = math.sin(math.pi * u)
    # A: looks to the right (at the next shell), back at the camera
    st["look"] = 0.45 * ease((t - TL.T_LOOK) / 0.25) * (1 - ease((t - 3.6) / 0.3))
    # C: the end; the big claw waves on the resolve
    u = (t - TL.T_WAVE) / 0.9
    if 0 <= u < 1:
        st["claw_lift"] = math.sin(math.pi * u) ** 0.7
        st["claw_open"] = 0.15 + 0.5 * abs(math.sin(3 * math.pi * u))
        st["eye_up"] = 1 + 0.12 * math.sin(math.pi * u)
    # idle life: small breathing and a little claw fidget
    st["breath"] = 0.015 * math.sin(2 * math.pi * t / 1.0)
    return st


def h_display(t):
    """size the camera frames: follows the crab with a 0.45 s lag."""
    keys = [(0.0, TL.crab_size(0.0))]
    h = TL.crab_size(0.0)
    tau = 0.45
    # exact lag filter on the piecewise-linear crab size: sample it (cheap: 0.02 s steps)
    n = int(t / 0.02)
    for k in range(1, n + 1):
        tk = k * 0.02
        h += (TL.crab_size(tk) - h) * (1 - math.exp(-0.02 / tau))
    del keys
    return h


def crab_x_lag(t, tau=0.35):
    x = walk_pos(0, TL.crab_size(0)).x
    n = int(t / 0.02)
    for k in range(1, n + 1):
        tk = k * 0.02
        x += (crab_state(tk)["pos"].x - x) * (1 - math.exp(-0.02 / tau))
    return x


_XL = {}


def camera_pose(t):
    """(target, distance, azimuth deg, elevation deg, fstop scale, rig size)."""
    def pose_b(tt):
        h = h_display(tt)
        key = round(tt, 4)
        if key not in _XL:
            _XL[key] = crab_x_lag(tt)
        xc = _XL[key]
        if tt < TL.T_MOVE[0]:
            # A: close on the tiny shell, then widen a bit to show the next shell on the right
            wfr = lerp(2.2, 3.3, ease((tt - 2.6) / 1.4))
            dx = lerp(0.15, 0.62, ease((tt - 2.6) / 1.4))
            az = lerp(-16, -10, ease(tt / 4.0))
        else:
            wfr, dx, az = 3.3, 0.62, -10 + 4 * ease((tt - 4.0) / 9.0)
        d = wfr * h / (2 * TANH)
        tgt = (xc + dx * h, 0.0, 0.42 * h)
        return tgt, d, az, 3.0, 1.0, h

    if t < TL.T_PULL0:
        return pose_b(t)
    tgt0, d0, az0, el0, fs0, s0 = pose_b(TL.T_PULL0)
    x = ease((t - TL.T_PULL0) / (TL.T_PULL1 - TL.T_PULL0))
    d1 = WROW * 1.10 / (2 * TANH)
    push = 1 - 0.04 * ease((t - TL.T_PULL1) / (TL.DUR - TL.T_PULL1))
    tgt1 = (XC + 0.3, 0.0, 0.42 * H[-1])
    tgt = tuple(lerp(a, b, x) for a, b in zip(tgt0, tgt1))
    return tgt, lerp(d0, d1 * push, x), lerp(az0, -4.0, x), lerp(el0, 4.5, x), lerp(fs0, 2.2, x), lerp(s0, 2.4, x)


def solve_leg(hip, tip, l1, l2, out):
    """2-bone solve: knee raised up and outward (direction `out`)."""
    d = tip - hip
    L = max(1e-6, min(d.length, l1 + l2 - 1e-4))
    dn = d.normalized()
    a = (l1 * l1 - l2 * l2 + L * L) / (2 * L)
    hgt = math.sqrt(max(0.0, l1 * l1 - a * a))
    up = (out + Vector((0, 0, 1.4))).normalized()
    perp = (up - dn * up.dot(dn)).normalized()
    knee = hip + dn * a + perp * hgt
    return knee, hip + dn * L


def place_seg(o, p0, p1, rad):
    v = p1 - p0
    L = max(1e-6, v.length)
    o.location = p0
    o.rotation_euler = v.to_track_quat("Z", "Y").to_euler()
    o.scale = (rad, rad, L)


# ------------------------------------------------------------------ per frame
def apply(S, t):
    st = crab_state(t)
    cs = st["size"]
    hide = st["hide"]
    # shells
    for i, sh in enumerate(S["shells"]):
        o = sh["o"]
        rock = st["shell_rock"].get(i, 0.0)
        cx, cy = XS[i], 0.0
        o.rotation_euler = (0.0, rock, 0.0)
        o.location = (cx + 0.0, cy, abs(math.sin(rock)) * 0.15 * H[i])
        name = shell_tex(i, t)
        im = tex(name)
        tn = [n for n in sh["mat"].node_tree.nodes if n.type == "TEX_IMAGE"][0]
        if tn.image != im:
            tn.image = im
    # crab root
    root = S["root"]
    pos = st["pos"].copy()
    if hide > 0:
        pos = pos - FWD * (0.30 * cs * hide)
    root.location = pos
    root.rotation_euler = (st["lean"] * 0.0, -st["lean"], st["yaw"])
    sx, sz = st["sq"]
    br = st["breath"]
    root.scale = (cs * sx * (1 + br), cs * sx * (1 + br), cs * sz * (1 - br))
    hidden = hide > 0.98
    for o in [S["bodyp"]] + list(S["bodyp"].children_recursive):
        o.hide_render = hidden
    S["abd"].hide_render = hidden or not st["abd"]
    # eyes
    for e in S["eyes"]:
        up = st["eye_up"]
        e["piv"].scale = (1, 1, max(0.02, up))
        e["piv"].rotation_euler = (math.radians(-8), math.radians(-12 * e["sgn"] - 30 * st["look"]), 0)
        bl = st["blink"]
        e["eye"].scale = (1, 1, max(0.1, 1 - 0.9 * bl) / max(0.02, up))
    # claws
    for c in S["claws"]:
        big = c["sgn"] < 0
        lift = st["claw_lift"] if big else 0.0
        c["sh"].rotation_euler = (math.radians(-55 * lift), 0, math.radians(c["sgn"] * 25 * lift))
        c["dac"].rotation_euler = (math.radians(-30 * st["claw_open"]), 0, 0)
        c["sh"].hide_render = hidden
    # legs (posed in crab-local space, then to world)
    M = root.matrix_world.copy() if False else (Matrix.Translation(root.location) @ Euler(root.rotation_euler).to_matrix().to_4x4()
                                                 @ Matrix.Diagonal((*root.scale, 1.0)))
    for L in S["legs"]:
        sgn = L["sgn"]
        rest = L["rest"].copy()
        ph = st["wph"] + L["ph"]
        wk = st["walk"]
        rest.x += 0.07 * wk * math.sin(ph)
        rest.z += 0.09 * wk * max(0.0, math.cos(ph))
        if hide > 0:
            rest = rest.lerp(L["hip"] + Vector((0.05 * sgn, 0.12, 0.0)), hide)
        # keep tips on the sand when the crab sits high in a shell
        knee, tip = solve_leg(L["hip"], rest, L["l1"], L["l2"], Vector((sgn, 0, 0)))
        h0, k0, t0 = M @ L["hip"], M @ knee, M @ tip
        place_seg(L["a"], h0, k0, 0.030 * cs)
        place_seg(L["b"], k0, t0, 0.024 * cs)
        L["a"].hide_render = hidden
        L["b"].hide_render = hidden

    # camera + rig
    tgt, dist, az, el, fsk, size = camera_pose(t)
    a, e = math.radians(az), math.radians(el)
    cam, aim = S["cam"], S["aim"]
    aim.location = tgt
    cam.location = (tgt[0] + dist * math.sin(a) * math.cos(e), tgt[1] - dist * math.cos(a) * math.cos(e),
                    tgt[2] + dist * math.sin(e))
    fd = (Vector(cam.location) - Vector(pos)).length if t < TL.T_PULL0 + 0.5 else dist
    if TL.T_PULL0 <= t:
        x = ease((t - TL.T_PULL0) / (TL.T_PULL1 - TL.T_PULL0))
        fd = lerp((Vector(cam.location) - Vector(pos)).length, dist, x)
    cam.data.dof.focus_distance = max(0.05, fd)
    cam.data.dof.aperture_fstop = 2.0 * fsk * size
    rig = S["rig"]
    rig.location = tgt
    rig.scale = (size, size, size)
    light_in = 0.25 + 0.75 * ease(t / 1.4)
    for name, (o, e0) in S["lights"].items():
        o.data.energy = e0 * size * size * light_in
    S["sun"].data.energy = 4.0 * light_in
    for b in S["bokeh"]:
        x, y, z = b["p"]
        b["o"].location = (x + 0.12 * math.sin(0.3 * t + b["ph"]), y, z)
        b["o"].scale = (b["r"],) * 3
        tw = 0.6 + 0.4 * math.sin(b["w"] * t * 2.0 + b["ph"])
        b["o"].color = (*b["c"], 1.2 * b["k"] * tw * light_in)
    for g_ in S["glints"]:
        x, y, z = g_["p"]
        g_["o"].location = (x, y, z)
        g_["o"].scale = (g_["r"],) * 3
        tw = max(0.0, math.sin(g_["w"] * t + g_["ph"])) ** 6
        g_["o"].color = (1.0, 0.78, 0.5, 40.0 * tw * light_in)
    # sand puffs at landings
    act = [(tl, j + 1) for j, tl in enumerate(TL.T_LAND) if 0 <= t - tl < 0.5]
    for k, g_ in enumerate(S["grains"]):
        if act:
            tl, i = act[0]
            u = (t - tl) / 0.5
            c = open_pos(i)
            R = 0.25 * H[i] * g_["v"] * ease_out(u) + 0.12 * H[i]
            base = Vector((c.x, c.y, 0)) + FWD * 0.12 * H[i]
            p = base + Vector((R * math.cos(g_["a"]), 0.6 * R * math.sin(g_["a"]), 0))
            p.z = 0.18 * H[i] * g_["up"] * math.sin(math.pi * min(1, u * 1.1))
            g_["o"].location = p
            g_["o"].scale = (g_["r"] * H[i] * (1 - 0.6 * u),) * 3
            g_["o"].hide_render = False
        else:
            g_["o"].hide_render = True
    # C: a glint runs along the row of left-behind shells
    for k, o in enumerate(S["stars"]):
        u = (t - TL.T_GLINT[k]) / 0.6
        if 0 <= u < 1:
            o.hide_render = False
            # top of the shell, slightly toward the camera
            o.location = (XS[k] + 0.10 * H[k], -0.25 * H[k], 0.80 * H[k])
            s_ = 0.22 * H[k] * (0.4 + 0.6 * math.sin(math.pi * u))
            o.scale = (s_, s_, 1)
            o.color = (1.0, 0.82, 0.55, 2.2 * math.sin(math.pi * u) ** 1.5)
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
        cy.samples = 24
    sc.render.resolution_percentage = 100
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.02
    cy.max_bounces = 8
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
