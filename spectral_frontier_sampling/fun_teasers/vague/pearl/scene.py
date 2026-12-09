"""Pearl teaser: Blender (bpy 4.5) scene + per-frame animation + render. No text on screen.

Run with the bpy venv:
  LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib /home/bchao/bulk/envs/bpy45/bin/python scene.py \
      --mode preview|final --times 0,6.2,12 | --frames 0:1230 [--stride N] [--out DIR] [--device CPU|GPU]
Frames go to DIR/f_0000.png (stills: DIR/still_<mode>_<t>.png).

Underwater, caustic light from above. A pearl grows inside a slightly open oyster, one nacre layer per beat. Its area
follows the real latent side OURS[58] (timeline.py). Its luster goes from a dull rough bead to a mirror whose
reflection is the real x0-hat of the koi pond at that step (convex-mirror mapping of the image). At the end the oyster
opens wide, the pearl glows, an eighth of it lifts away and the nested layers light up from the grain outwards.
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
LENS = 60.0
TANV = 18.0 * 9 / 16 / LENS          # tan(half vertical fov), 36 mm sensor, 16:9
TANH = 18.0 / LENS
R = TL.RADII
D_BOT, D_TOP = 0.26, 0.11            # cup depth of the bottom and top valves
CY = -0.10                           # valve centre (y); the hinge is at the back (+y)
AX, AY = 0.92, 1.08
Y_HINGE = CY + AY
SAND_Z = -0.27
SHELL_T = 0.035
PEARL_Y = CY - 0.02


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


def math_node(nt, op, a=None, b=None, clamp_=False):
    n = node(nt, "ShaderNodeMath", operation=op)
    n.use_clamp = clamp_
    for i, v in enumerate((a, b)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            n.inputs[i].default_value = v
        else:
            nt.links.new(v, n.inputs[i])
    return n.outputs[0]


def value(nt, name, v):
    n = node(nt, "ShaderNodeValue")
    n.name = name
    n.outputs[0].default_value = v
    return n.outputs[0]


def new_mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    return m, m.node_tree


# ------------------------------------------------------------------ geometry
def valve_outline(phi):
    """outline point (x, y) of a valve at angle phi (y = toward the hinge)."""
    s = math.sin(phi)
    pinch = 1 - 0.42 * max(0.0, s) ** 2.5
    wob = 1 + 0.035 * math.sin(9 * phi + 0.4) + 0.02 * math.sin(17 * phi + 1.3)
    return AX * math.cos(phi) * pinch * wob, AY * s * (1 + 0.01 * math.sin(13 * phi))


def valve_mesh(name, depth, up, seed):
    """cupped valve (open surface): bowl of the given depth; up=False opens upward (bottom valve)."""
    NS, NP = 40, 180
    rnd = random.Random(seed)
    ph = [rnd.uniform(0, 6.28) for _ in range(4)]
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    ctr = bm.verts.new((0, CY, (1 if up else -1) * depth))
    rings = []
    for i in range(1, NS + 1):
        s = i / NS
        ring = []
        for j in range(NP):
            phi = 2 * math.pi * j / NP
            ox, oy = valve_outline(phi)
            bowl = (1 - s * s) ** 0.85
            frill = (0.022 * math.sin(11 * phi + ph[0]) + 0.012 * math.sin(23 * phi + ph[1])) * s ** 5
            z = (1 if up else -1) * depth * bowl + frill
            ring.append(bm.verts.new((s * ox, CY + s * oy, z)))
        rings.append(ring)
    for j in range(NP):
        j2 = (j + 1) % NP
        f = bm.faces.new((ctr, rings[0][j], rings[0][j2]))
    for i in range(NS - 1):
        for j in range(NP):
            j2 = (j + 1) % NP
            bm.faces.new((rings[i][j], rings[i + 1][j], rings[i + 1][j2], rings[i][j2]))
    bm.normal_update()
    # bottom valve: normals up (inside, toward the pearl); top valve: normals down
    fz = sum(f.normal.z for f in bm.faces) / len(bm.faces)
    if (fz > 0) == up:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
    for f in bm.faces:
        for lp in f.loops:
            lp[uv].uv = (lp.vert.co.x * 0.5 + 0.5, (lp.vert.co.y - CY) * 0.5 + 0.5)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return me


NSEG, NRING = 128, 64                 # UV sphere grid; the octant boundaries fall on grid lines


def sphere_pt(i, j):
    """ring i (0 = north pole .. NRING = south pole), segment j (azimuth 2 pi j / NSEG)."""
    th = math.pi * i / NRING
    phi = 2 * math.pi * j / NSEG
    return (math.sin(th) * math.cos(phi), math.sin(th) * math.sin(phi), math.cos(th))


def in_octant(i, j):
    """face (i, j) lies in x > 0, y < 0, z > 0 (azimuth -90..0 deg, upper half)."""
    jj = j % NSEG
    return i < NRING // 2 and jj >= 3 * NSEG // 4


def sphere_mesh(name, part):
    """part: 'full' | 'cut' (all but the octant) | 'wedge' (only the octant)."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    V = {}

    def v(i, j):
        j %= NSEG
        if i == 0:
            j = 0
        if i == NRING:
            j = 0
        if (i, j) not in V:
            V[(i, j)] = bm.verts.new(sphere_pt(i, j))
        return V[(i, j)]
    for i in range(NRING):
        for j in range(NSEG):
            o = in_octant(i, j)
            if (part == "cut" and o) or (part == "wedge" and not o):
                continue
            if i == 0:
                bm.faces.new((v(0, 0), v(1, j), v(1, j + 1)))
            elif i == NRING - 1:
                bm.faces.new((v(i, j), v(NRING, 0), v(i, j + 1)))
            else:
                bm.faces.new((v(i, j), v(i + 1, j), v(i + 1, j + 1), v(i, j + 1)))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if part != "full":                    # open surface: force outward normals
        for f in bm.faces:
            c = f.calc_center_median()
            if f.normal.dot(c) < 0:
                f.normal_flip()
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return me


def cut_faces_mesh(name, flip):
    """the three quarter discs that close the octant (normals into the octant, or out of it when flip)."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    c = bm.verts.new((0, 0, 0))
    q = NSEG // 4
    arcs = []
    # plane z = 0: equator, azimuth -90..0
    arcs.append(([sphere_pt(NRING // 2, 3 * q + k) for k in range(q + 1)], (0, 0, 1)))
    # plane y = 0: meridian at azimuth 0, equator .. pole (x > 0, z > 0)
    arcs.append(([sphere_pt(i, 0) for i in range(NRING // 2, -1, -1)], (0, -1, 0)))
    # plane x = 0: meridian at azimuth -90 (y < 0, z > 0)
    arcs.append(([sphere_pt(i, 3 * q) for i in range(NRING // 2, -1, -1)], (1, 0, 0)))
    for pts, nrm in arcs:
        vs = [bm.verts.new(p) for p in pts]
        for a, b in zip(vs, vs[1:]):
            f = bm.faces.new((c, a, b))
            f.normal_update()
            want = tuple(-x for x in nrm) if flip else nrm
            if sum(f.normal[k] * want[k] for k in range(3)) < 0:
                f.normal_flip()
    bm.to_mesh(me)
    bm.free()
    return me


# ------------------------------------------------------------------ materials
def mat_nacre(name):
    """inside of the shell: white mother-of-pearl with thin-film colours."""
    m, nt = new_mat(name)
    p = nt.nodes["Principled BSDF"]
    tc = node(nt, "ShaderNodeTexCoord")
    nz = node(nt, "ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 3.0
    nz.inputs["Detail"].default_value = 4.0
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    nt.links.new(math_node(nt, "MULTIPLY_ADD", nz.outputs["Fac"], 420.0), p.inputs["Thin Film Thickness"])
    nt.nodes[-1].inputs[2].default_value = 120.0
    ramp = node(nt, "ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.72, 0.70, 0.78, 1)
    ramp.color_ramp.elements[1].color = (0.93, 0.86, 0.84, 1)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.16
    p.inputs["Thin Film IOR"].default_value = 1.5
    p.inputs["Coat Weight"].default_value = 0.4
    p.inputs["Coat Roughness"].default_value = 0.05
    return m


def mat_shell_out(name):
    """rough outside of the shell: grey-brown, concentric growth ridges round the hinge, a little green."""
    m, nt = new_mat(name)
    p = nt.nodes["Principled BSDF"]
    tc = node(nt, "ShaderNodeTexCoord")
    mp = node(nt, "ShaderNodeMapping")
    mp.inputs["Location"].default_value = (0, -Y_HINGE, 0)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    wv = node(nt, "ShaderNodeTexWave", wave_type="RINGS", rings_direction="SPHERICAL")
    wv.inputs["Scale"].default_value = 5.0
    wv.inputs["Distortion"].default_value = 6.0
    wv.inputs["Detail"].default_value = 4.0
    nt.links.new(mp.outputs["Vector"], wv.inputs["Vector"])
    nz = node(nt, "ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 9.0
    nz.inputs["Detail"].default_value = 8.0
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    h = math_node(nt, "ADD", math_node(nt, "MULTIPLY", wv.outputs["Fac"], 0.6), nz.outputs["Fac"])
    ramp = node(nt, "ShaderNodeValToRGB")
    e = ramp.color_ramp.elements
    e[0].position, e[0].color = 0.35, (0.10, 0.085, 0.075, 1)
    e[1].position, e[1].color = 1.05, (0.42, 0.37, 0.32, 1)
    el = e.new(0.75)
    el.color = (0.24, 0.25, 0.19, 1)
    nt.links.new(math_node(nt, "MULTIPLY", h, 0.7), ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], p.inputs["Base Color"])
    bp = node(nt, "ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.9
    bp.inputs["Distance"].default_value = 0.03
    nt.links.new(h, bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], p.inputs["Normal"])
    p.inputs["Roughness"].default_value = 0.78
    return m


def mat_pearl(name):
    """pearl: satin nacre with thin-film orient; luster values driven per frame.
    rough / bump / tone: dull bead -> mirror. refl: weight of the convex-mirror image (real x0-hat). glow: end."""
    m, nt = new_mat(name)
    p = nt.nodes["Principled BSDF"]
    out = nt.nodes["Material Output"]
    tc = node(nt, "ShaderNodeTexCoord")
    v_rough = value(nt, "rough", 0.5)
    v_bump = value(nt, "bump", 1.0)
    v_tone = value(nt, "tone", 0.0)
    v_refl = value(nt, "refl", 0.0)
    v_glow = value(nt, "glow", 0.0)
    # base colour: tan grain -> cream white
    mix = node(nt, "ShaderNodeMix", data_type="RGBA")
    mix.inputs[6].default_value = (0.42, 0.33, 0.25, 1)
    mix.inputs[7].default_value = (0.90, 0.86, 0.82, 1)
    nt.links.new(v_tone, mix.inputs[0])
    nt.links.new(mix.outputs[2], p.inputs["Base Color"])
    nt.links.new(v_rough, p.inputs["Roughness"])
    nz = node(nt, "ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 7.0
    nz.inputs["Detail"].default_value = 10.0
    nz.inputs["Roughness"].default_value = 0.65
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    bp = node(nt, "ShaderNodeBump")
    bp.inputs["Distance"].default_value = 0.08
    nt.links.new(v_bump, bp.inputs["Strength"])
    nt.links.new(nz.outputs["Fac"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], p.inputs["Normal"])
    nt.links.new(math_node(nt, "MULTIPLY_ADD", nz.outputs["Fac"], 260.0), p.inputs["Thin Film Thickness"])
    nt.nodes[-1].inputs[2].default_value = 260.0
    p.inputs["Thin Film IOR"].default_value = 1.45
    p.inputs["Sheen Weight"].default_value = 0.35
    p.inputs["Sheen Tint"].default_value = (1.0, 0.85, 0.9, 1)
    p.inputs["Specular IOR Level"].default_value = 0.6
    # convex-mirror reflection: camera-space normal -> image uv
    vt = node(nt, "ShaderNodeVectorTransform", vector_type="NORMAL", convert_from="WORLD", convert_to="CAMERA")
    nt.links.new(tc.outputs["Normal"], vt.inputs["Vector"])
    sep = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(vt.outputs["Vector"], sep.inputs[0])
    u = math_node(nt, "MULTIPLY_ADD", sep.outputs["X"], 0.5)
    nt.nodes[-1].inputs[2].default_value = 0.5
    vv = math_node(nt, "MULTIPLY_ADD", sep.outputs["Y"], 0.5)
    nt.nodes[-1].inputs[2].default_value = 0.5
    cx = node(nt, "ShaderNodeCombineXYZ")
    nt.links.new(u, cx.inputs["X"])
    nt.links.new(vv, cx.inputs["Y"])
    im = node(nt, "ShaderNodeTexImage", interpolation="Cubic", extension="EXTEND")
    im.name = "refl_img"
    nt.links.new(cx.outputs[0], im.inputs["Vector"])
    rr = math_node(nt, "SQRT", math_node(nt, "ADD", math_node(nt, "MULTIPLY", sep.outputs["X"], sep.outputs["X"]),
                                         math_node(nt, "MULTIPLY", sep.outputs["Y"], sep.outputs["Y"])))
    mr = node(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    mr.inputs["From Min"].default_value = 0.62
    mr.inputs["From Max"].default_value = 0.97
    mr.inputs["To Min"].default_value = 1.0
    mr.inputs["To Max"].default_value = 0.0
    nt.links.new(rr, mr.inputs["Value"])
    fac = math_node(nt, "MULTIPLY", mr.outputs["Result"], v_refl)
    em = node(nt, "ShaderNodeEmission")
    # the image as a reflection: brightened, slightly tinted by the nacre
    gain = node(nt, "ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
    gain.inputs[0].default_value = 1.0
    gain.inputs[7].default_value = (1.0, 0.95, 0.93, 1)
    nt.links.new(im.outputs["Color"], gain.inputs[6])
    nt.links.new(gain.outputs[2], em.inputs["Color"])
    em.inputs["Strength"].default_value = 1.6
    ms = node(nt, "ShaderNodeMixShader")
    nt.links.new(fac, ms.inputs[0])
    nt.links.new(p.outputs[0], ms.inputs[1])
    nt.links.new(em.outputs[0], ms.inputs[2])
    # the glow (end): warm white, a bit stronger at the rim
    lw = node(nt, "ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.4
    eg = node(nt, "ShaderNodeEmission")
    eg.inputs["Color"].default_value = (1.0, 0.86, 0.72, 1)
    nt.links.new(math_node(nt, "MULTIPLY", math_node(nt, "ADD", lw.outputs["Facing"], 0.35), v_glow), eg.inputs["Strength"])
    add = node(nt, "ShaderNodeAddShader")
    nt.links.new(ms.outputs[0], add.inputs[0])
    nt.links.new(eg.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], out.inputs["Surface"])
    return m


RING_B = [radius / TL.R_MAX for radius in R]           # outer radius of each ring (unit = the full pearl)
RING_COL = [(0.46, 0.34, 0.24), (0.93, 0.89, 0.84), (0.95, 0.84, 0.82), (0.86, 0.88, 0.92), (0.95, 0.90, 0.80),
            (0.93, 0.86, 0.88), (0.88, 0.92, 0.90), (0.97, 0.92, 0.86)]
RING_GLOW = [(1.0, 0.62, 0.32), (1.0, 0.86, 0.70), (1.0, 0.70, 0.75), (0.70, 0.85, 1.0), (1.0, 0.90, 0.62),
             (0.95, 0.72, 0.95), (0.70, 1.0, 0.88), (1.0, 0.92, 0.80)]


def mat_rings(name):
    """cut face: concentric nacre rings at the real radii, a thin dark growth line at each boundary, per-ring glow."""
    m, nt = new_mat(name)
    p = nt.nodes["Principled BSDF"]
    out = nt.nodes["Material Output"]
    tc = node(nt, "ShaderNodeTexCoord")
    rho = node(nt, "ShaderNodeVectorMath", operation="LENGTH")
    nt.links.new(tc.outputs["Object"], rho.inputs[0])
    rho = rho.outputs["Value"]
    col, emc, lines = None, None, None
    lo = 0.0
    for i, hi in enumerate(RING_B):
        msk = math_node(nt, "MULTIPLY", math_node(nt, "GREATER_THAN", rho, lo), math_node(nt, "LESS_THAN", rho, hi + (0.01 if i == 7 else 0)))
        c = node(nt, "ShaderNodeVectorMath", operation="SCALE")
        c.inputs[0].default_value = RING_COL[i]
        nt.links.new(msk, c.inputs["Scale"])
        col = c.outputs[0] if col is None else _vadd(nt, col, c.outputs[0])
        g = value(nt, f"ring{i}", 0.0)
        e = node(nt, "ShaderNodeVectorMath", operation="SCALE")
        e.inputs[0].default_value = RING_GLOW[i]
        nt.links.new(math_node(nt, "MULTIPLY", msk, g), e.inputs["Scale"])
        emc = e.outputs[0] if emc is None else _vadd(nt, emc, e.outputs[0])
        if i < 7:
            d = math_node(nt, "ABSOLUTE", math_node(nt, "SUBTRACT", rho, hi))
            ln = math_node(nt, "SUBTRACT", 1.0, math_node(nt, "MINIMUM", math_node(nt, "DIVIDE", d, 0.007), 1.0))
            lines = ln if lines is None else math_node(nt, "MAXIMUM", lines, ln)
        lo = hi
    # fine growth striations inside each ring
    st = math_node(nt, "SINE", math_node(nt, "MULTIPLY", rho, 260.0))
    st = math_node(nt, "MULTIPLY_ADD", st, 0.04)
    nt.nodes[-1].inputs[2].default_value = 0.96
    dark = math_node(nt, "MULTIPLY", math_node(nt, "SUBTRACT", 1.0, math_node(nt, "MULTIPLY", lines, 0.55)), st)
    bc = node(nt, "ShaderNodeVectorMath", operation="SCALE")
    nt.links.new(col, bc.inputs[0])
    nt.links.new(dark, bc.inputs["Scale"])
    nt.links.new(bc.outputs[0], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.28
    p.inputs["Sheen Weight"].default_value = 0.3
    p.inputs["Thin Film Thickness"].default_value = 300.0
    p.inputs["Thin Film IOR"].default_value = 1.4
    p.inputs["Emission Strength"].default_value = 1.0
    nt.links.new(emc, p.inputs["Emission Color"])
    nt.links.new(p.outputs[0], out.inputs["Surface"])
    return m


def _vadd(nt, a, b):
    n = node(nt, "ShaderNodeVectorMath", operation="ADD")
    nt.links.new(a, n.inputs[0])
    nt.links.new(b, n.inputs[1])
    return n.outputs[0]


def mat_skin(name):
    """the new nacre layer as it wraps on: a clear iridescent skin, opacity = object alpha."""
    m, nt = new_mat(name)
    p = nt.nodes["Principled BSDF"]
    out = nt.nodes["Material Output"]
    p.inputs["Base Color"].default_value = (0.95, 0.92, 0.9, 1)
    p.inputs["Roughness"].default_value = 0.08
    p.inputs["Thin Film Thickness"].default_value = 520.0
    p.inputs["Thin Film IOR"].default_value = 1.45
    oi = node(nt, "ShaderNodeObjectInfo")
    lw = node(nt, "ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.3
    em = node(nt, "ShaderNodeEmission")
    em.inputs["Color"].default_value = (0.85, 0.95, 1.0, 1)
    nt.links.new(math_node(nt, "MULTIPLY", lw.outputs["Fresnel"], 2.0), em.inputs["Strength"])
    add = node(nt, "ShaderNodeAddShader")
    nt.links.new(p.outputs[0], add.inputs[0])
    nt.links.new(em.outputs[0], add.inputs[1])
    tr = node(nt, "ShaderNodeBsdfTransparent")
    ms = node(nt, "ShaderNodeMixShader")
    nt.links.new(math_node(nt, "MULTIPLY", oi.outputs["Alpha"], math_node(nt, "ADD", lw.outputs["Fresnel"], 0.25, )), ms.inputs[0])
    nt.links.new(tr.outputs[0], ms.inputs[1])
    nt.links.new(add.outputs[0], ms.inputs[2])
    nt.links.new(ms.outputs[0], out.inputs["Surface"])
    return m


def mat_glow(name, edge0, edge1, gauss=False):
    """additive soft disc on a 2x2 plane: emission = obj colour rgb * obj alpha * falloff(radius), plus transparent."""
    m, nt = new_mat(name)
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
        fall = math_node(nt, "POWER", fall, 2.2)
    oi = node(nt, "ShaderNodeObjectInfo")
    em = node(nt, "ShaderNodeEmission")
    nt.links.new(oi.outputs["Color"], em.inputs["Color"])
    nt.links.new(math_node(nt, "MULTIPLY", oi.outputs["Alpha"], fall), em.inputs["Strength"])
    tr = node(nt, "ShaderNodeBsdfTransparent")
    add = node(nt, "ShaderNodeAddShader")
    nt.links.new(tr.outputs[0], add.inputs[0])
    nt.links.new(em.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], out.inputs["Surface"])
    return m


def mat_bubble(name):
    """camera-facing bubble: bright thin rim + a small highlight, transparent inside; strength = obj alpha."""
    m, nt = new_mat(name)
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    out = nt.nodes["Material Output"]
    tc = node(nt, "ShaderNodeTexCoord")
    ln = node(nt, "ShaderNodeVectorMath", operation="LENGTH")
    nt.links.new(tc.outputs["Object"], ln.inputs[0])
    r = ln.outputs["Value"]
    rim = math_node(nt, "MULTIPLY", math_node(nt, "SUBTRACT", 1.0, math_node(nt, "MINIMUM", math_node(nt, "DIVIDE", math_node(nt, "ABSOLUTE", math_node(nt, "SUBTRACT", r, 0.86)), 0.12), 1.0)), 1.0)
    rim = math_node(nt, "POWER", rim, 1.6)
    hl = node(nt, "ShaderNodeVectorMath", operation="DISTANCE")
    hl.inputs[1].default_value = (-0.38, 0.38, 0.0)
    nt.links.new(tc.outputs["Object"], hl.inputs[0])
    spot = math_node(nt, "POWER", math_node(nt, "SUBTRACT", 1.0, math_node(nt, "MINIMUM", math_node(nt, "DIVIDE", hl.outputs["Value"], 0.22), 1.0)), 2.0)
    body = math_node(nt, "MULTIPLY", math_node(nt, "SUBTRACT", 1.0, math_node(nt, "MINIMUM", r, 1.0)), 0.08)
    tot = math_node(nt, "ADD", math_node(nt, "ADD", rim, math_node(nt, "MULTIPLY", spot, 2.5)), body)
    oi = node(nt, "ShaderNodeObjectInfo")
    em = node(nt, "ShaderNodeEmission")
    nt.links.new(oi.outputs["Color"], em.inputs["Color"])
    nt.links.new(math_node(nt, "MULTIPLY", oi.outputs["Alpha"], tot), em.inputs["Strength"])
    tr = node(nt, "ShaderNodeBsdfTransparent")
    add = node(nt, "ShaderNodeAddShader")
    nt.links.new(tr.outputs[0], add.inputs[0])
    nt.links.new(em.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], out.inputs["Surface"])
    return m


def mat_sand(name):
    m, nt = new_mat(name)
    p = nt.nodes["Principled BSDF"]
    tc = node(nt, "ShaderNodeTexCoord")
    nz = node(nt, "ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 0.35
    nz.inputs["Detail"].default_value = 3.0
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    wv = node(nt, "ShaderNodeTexWave", wave_type="BANDS")
    wv.inputs["Scale"].default_value = 0.55
    wv.inputs["Distortion"].default_value = 7.0
    wv.inputs["Detail"].default_value = 2.0
    nt.links.new(tc.outputs["Object"], wv.inputs["Vector"])
    gr = node(nt, "ShaderNodeTexNoise")
    gr.inputs["Scale"].default_value = 60.0
    gr.inputs["Detail"].default_value = 2.0
    nt.links.new(tc.outputs["Object"], gr.inputs["Vector"])
    h = math_node(nt, "ADD", math_node(nt, "MULTIPLY", wv.outputs["Fac"], 0.7), math_node(nt, "MULTIPLY", gr.outputs["Fac"], 0.25))
    bp = node(nt, "ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.5
    bp.inputs["Distance"].default_value = 0.05
    nt.links.new(h, bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], p.inputs["Normal"])
    ramp = node(nt, "ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.30, 0.27, 0.22, 1)
    ramp.color_ramp.elements[1].color = (0.62, 0.56, 0.45, 1)
    nt.links.new(math_node(nt, "ADD", math_node(nt, "MULTIPLY", nz.outputs["Fac"], 0.8), math_node(nt, "MULTIPLY", gr.outputs["Fac"], 0.3)), ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.9
    return m


def mat_plain(name, rgb, rough):
    m, nt = new_mat(name)
    p = nt.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*rgb, 1)
    p.inputs["Roughness"].default_value = rough
    return m


# ------------------------------------------------------------------ scene
IMG = {}


def tex(name):
    if name not in IMG:
        IMG[name] = bpy.data.images.load(os.path.join(TEX, name), check_existing=True)
    return IMG[name]


def link(o):
    bpy.context.scene.collection.objects.link(o)
    return o


def obj(name, me, mats=()):
    o = link(bpy.data.objects.new(name, me))
    for m in mats:
        o.data.materials.append(m)
    return o


def caustic_light(name, loc, target, size_deg, energy, color):
    ld = bpy.data.lights.new(name, "SPOT")
    ld.energy = energy
    ld.color = color
    ld.spot_size = math.radians(size_deg)
    ld.spot_blend = 0.6
    ld.shadow_soft_size = 0.05
    ld.use_nodes = True
    nt = ld.node_tree
    em = nt.nodes["Emission"]
    tc = node(nt, "ShaderNodeTexCoord")
    sep = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Normal"], sep.inputs[0])
    az = math_node(nt, "MAXIMUM", math_node(nt, "ABSOLUTE", sep.outputs["Z"]), 0.05)
    cx = node(nt, "ShaderNodeCombineXYZ")
    nt.links.new(math_node(nt, "DIVIDE", sep.outputs["X"], az), cx.inputs["X"])
    nt.links.new(math_node(nt, "DIVIDE", sep.outputs["Y"], az), cx.inputs["Y"])
    w = value(nt, "time", 0.0)
    acc = None
    for k, (sc, spd, wt) in enumerate(((9.0, 0.55, 0.6), (15.0, 0.8, 0.4))):
        vo = node(nt, "ShaderNodeTexVoronoi", voronoi_dimensions="4D", feature="DISTANCE_TO_EDGE")
        vo.inputs["Scale"].default_value = sc
        nt.links.new(cx.outputs[0], vo.inputs["Vector"])
        nt.links.new(math_node(nt, "MULTIPLY_ADD", w, spd), vo.inputs["W"])
        nt.nodes[-1].inputs[2].default_value = 3.1 * k
        c = math_node(nt, "POWER", math_node(nt, "SUBTRACT", 1.0, math_node(nt, "MINIMUM", math_node(nt, "DIVIDE", vo.outputs["Distance"], 0.09), 1.0)), 2.2)
        c = math_node(nt, "MULTIPLY", c, wt)
        acc = c if acc is None else math_node(nt, "ADD", acc, c)
    nt.links.new(math_node(nt, "MULTIPLY_ADD", acc, 2.4), em.inputs["Strength"])
    nt.nodes[-1].inputs[2].default_value = 0.22
    o = link(bpy.data.objects.new(name, ld))
    o.location = loc
    aim = link(bpy.data.objects.new(name + "_aim", None))
    aim.location = target
    c = o.constraints.new("TRACK_TO")
    c.target = aim
    c.track_axis = "TRACK_NEGATIVE_Z"
    c.up_axis = "UP_Y"
    return o


def area(name, loc, target, size, color, energy):
    ld = bpy.data.lights.new(name, "AREA")
    ld.size = size
    ld.shape = "DISK"
    ld.color = color
    ld.energy = energy
    o = link(bpy.data.objects.new(name, ld))
    o.location = loc
    aim = link(bpy.data.objects.new(name + "_aim", None))
    aim.location = target
    c = o.constraints.new("TRACK_TO")
    c.target = aim
    c.track_axis = "TRACK_NEGATIVE_Z"
    c.up_axis = "UP_Y"
    return o


def build():
    sc = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    rnd = random.Random(5)
    nacre, shell_out = mat_nacre("nacre"), mat_shell_out("shell_out")

    # --- oyster: bottom valve (cup, on the sand), top valve on a hinge empty
    bot = obj("valve_bot", valve_mesh("valve_bot", D_BOT, False, 1), (nacre, shell_out))
    hinge = link(bpy.data.objects.new("hinge", None))
    hinge.location = (0, Y_HINGE, 0.0)
    top = obj("valve_top", valve_mesh("valve_top", D_TOP, True, 2), (nacre, shell_out))
    top.parent = hinge
    top.location = (0, -Y_HINGE, 0.0)
    for o in (bot, top):
        s = o.modifiers.new("solid", "SOLIDIFY")
        s.thickness = SHELL_T
        s.offset = -1
        s.use_rim = True
        s.material_offset = 1
        s.material_offset_rim = 1
        s.use_even_offset = True
    bot.rotation_euler = (math.radians(-2.0), math.radians(1.5), 0)

    # --- pearl: full sphere (A..E), cut sphere + cut faces + wedge (F), the new-layer skin
    pearl_m, ring_m, skin_m = mat_pearl("pearl"), mat_rings("rings"), mat_skin("skin")
    pearl = obj("pearl", sphere_mesh("pearl_full", "full"), (pearl_m,))
    pcut = obj("pearl_cut", sphere_mesh("pearl_cut", "cut"), (pearl_m,))
    pcf = obj("pearl_cutfaces", cut_faces_mesh("cutfaces", False), (ring_m,))
    wedge = obj("wedge", sphere_mesh("wedge", "wedge"), (pearl_m,))
    wcf = obj("wedge_cutfaces", cut_faces_mesh("wcutfaces", True), (ring_m,))
    skin = obj("skin", sphere_mesh("skin", "full"), (skin_m,))
    skin.visible_shadow = False

    # --- sand + pebbles + little shells
    bpy.ops.mesh.primitive_plane_add(size=90, location=(0, 8, SAND_Z))
    sand = bpy.context.object
    sand.data.materials.append(mat_sand("sand"))
    peb_m = [mat_plain("peb0", (0.20, 0.19, 0.18), 0.7), mat_plain("peb1", (0.38, 0.34, 0.30), 0.6),
             mat_plain("peb2", (0.55, 0.50, 0.46), 0.5)]
    for k in range(26):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=1)
        o = bpy.context.object
        for p in o.data.polygons:
            p.use_smooth = True
        o.data.materials.append(peb_m[k % 3])
        a = rnd.uniform(0, 2 * math.pi)
        d = rnd.uniform(1.5, 6.5)
        rr = rnd.uniform(0.04, 0.16) * (0.6 + 0.12 * d)
        o.location = (d * math.cos(a) * 1.3, CY + d * math.sin(a) + 1.0, SAND_Z + 0.25 * rr)
        o.scale = (rr * rnd.uniform(0.9, 1.5), rr, rr * rnd.uniform(0.45, 0.7))
        o.rotation_euler = (rnd.uniform(-0.2, 0.2), rnd.uniform(-0.2, 0.2), rnd.uniform(0, 6.28))

    # --- water volume (shafts from the caustic light) and the world
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 4, 7))
    vol = bpy.context.object
    vol.scale = (60, 60, 15)
    vm, vnt = new_mat("water")
    vnt.nodes.remove(vnt.nodes["Principled BSDF"])
    pv = node(vnt, "ShaderNodeVolumePrincipled")
    pv.inputs["Color"].default_value = (0.55, 0.85, 0.92, 1)
    pv.inputs["Density"].default_value = 0.035
    pv.inputs["Anisotropy"].default_value = 0.55
    pv.inputs["Absorption Color"].default_value = (0.35, 0.72, 0.82, 1)
    vnt.links.new(pv.outputs[0], vnt.nodes["Material Output"].inputs["Volume"])
    vol.data.materials.append(vm)
    vol.visible_shadow = False

    w = sc.world or bpy.data.worlds.new("world")
    sc.world = w
    w.use_nodes = True
    wn = w.node_tree
    bg = wn.nodes["Background"]
    tc = node(wn, "ShaderNodeTexCoord")
    sep = node(wn, "ShaderNodeSeparateXYZ")
    wn.links.new(tc.outputs["Generated"], sep.inputs[0])
    ramp = node(wn, "ShaderNodeValToRGB")
    e = ramp.color_ramp.elements
    e[0].position, e[0].color = 0.30, (0.002, 0.010, 0.018, 1)
    e[1].position, e[1].color = 0.75, (0.030, 0.120, 0.170, 1)
    wn.links.new(math_node(wn, "MULTIPLY_ADD", sep.outputs["Z"], 0.5), ramp.inputs["Fac"])
    wn.nodes[-1].inputs[2].default_value = 0.5
    wn.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 1.0

    # --- lights
    sun = caustic_light("sun", (0.0, -9.0, 12.0), (0.0, CY, 0.0), 40, 26000, (0.80, 0.95, 1.0))
    sun2 = caustic_light("sun2", (3.0, 6.0, 13.0), (0.0, CY, 0.0), 45, 9000, (0.70, 0.92, 1.0))
    key = area("key", (-1.7, -2.6, 1.3), (0, PEARL_Y, 0.0), 0.7, (1.0, 0.86, 0.72), 70)
    rim = area("rim", (1.9, 1.2, 1.5), (0, PEARL_Y, 0.0), 0.6, (1.0, 0.72, 0.60), 60)
    fill = area("fill", (0.0, -4.0, 6.0), (0, 0, 0), 6.0, (0.40, 0.70, 0.85), 400)
    pl = bpy.data.lights.new("core", "POINT")
    pl.energy = 0.0
    pl.color = (1.0, 0.84, 0.66)
    pl.shadow_soft_size = 0.1
    core = link(bpy.data.objects.new("core", pl))

    # --- bokeh (far glints), marine snow (fixed in the world), bubbles, sparkles, halo
    bpy.ops.mesh.primitive_plane_add(size=2)
    disc = bpy.context.object.data
    bpy.data.objects.remove(bpy.context.object, do_unlink=True)
    disc_b = disc.copy()
    disc_b.materials.append(mat_glow("bokeh", 0.70, 1.0))
    disc_d = disc.copy()
    disc_d.materials.append(mat_glow("dust", 0.0, 1.0, gauss=True))
    disc_u = disc.copy()
    disc_u.materials.append(mat_bubble("bubble"))

    def card(name, me):
        o = link(bpy.data.objects.new(name, me))
        o.visible_shadow = False
        o.visible_diffuse = False
        o.visible_glossy = False
        return o
    halo = card("halo", disc_d)
    halo.color = (1.0, 0.78, 0.55, 0.0)
    bokeh = []
    for k in range(26):
        o = card(f"bokeh{k}", disc_b)
        bokeh.append({"o": o, "p": (rnd.uniform(-9, 9), rnd.uniform(7.0, 15.0), rnd.uniform(-0.5, 6.5)),
                      "r": rnd.uniform(0.12, 0.38), "ph": rnd.uniform(0, 6.28), "w": rnd.uniform(0.3, 1.0),
                      "c": rnd.choice([(0.55, 0.85, 1.0), (0.70, 0.95, 1.0), (0.45, 0.75, 0.95), (1.0, 0.85, 0.65)]),
                      "k": rnd.uniform(0.25, 0.7)})
    snow = []
    for k in range(160):
        L = (0.6, 1.4, 3.0)[k % 3]
        o = card(f"snow{k}", disc_d)
        snow.append({"o": o, "p": (rnd.uniform(-2.6, 2.6) * L, CY + rnd.uniform(-2.0, 2.5) * L, rnd.uniform(0.0, 2.4) * L),
                     "L": L, "r": rnd.uniform(0.006, 0.014) * L ** 0.8, "ph": rnd.uniform(0, 6.28),
                     "v": rnd.uniform(0.01, 0.03)})
    bubbles = []
    for k in range(40):
        bubbles.append({"o": card(f"bub{k}", disc_u)})
    spark_m = mat_glow("spark", 0.0, 1.0, gauss=True)
    disc_s = disc.copy()
    disc_s.materials.append(spark_m)
    spark = []
    for k in range(40):
        o = card(f"spark{k}", disc_s)
        spark.append({"o": o, "a": rnd.uniform(0, 6.28), "s": rnd.uniform(0.75, 1.4), "e": rnd.uniform(-0.6, 0.9),
                      "r": rnd.uniform(0.6, 1.2)})

    # --- camera
    cd = bpy.data.cameras.new("cam")
    cd.lens = LENS
    cd.sensor_width = 36
    cd.sensor_fit = "HORIZONTAL"
    cd.dof.use_dof = True
    cam = link(bpy.data.objects.new("cam", cd))
    sc.camera = cam
    aim = link(bpy.data.objects.new("aim", None))
    c = cam.constraints.new("TRACK_TO")
    c.target = aim
    c.track_axis = "TRACK_NEGATIVE_Z"
    c.up_axis = "UP_Y"
    for b in bokeh + snow + bubbles + spark + [{"o": halo}]:
        cr = b["o"].constraints.new("COPY_ROTATION")
        cr.target = cam
    return {"pearl": pearl, "pcut": pcut, "pcf": pcf, "wedge": wedge, "wcf": wcf, "skin": skin, "pearl_m": pearl_m,
            "ring_m": ring_m, "hinge": hinge, "sun": sun, "sun2": sun2, "core": core, "halo": halo, "bokeh": bokeh,
            "snow": snow, "bubbles": bubbles, "spark": spark, "cam": cam, "aim": aim, "key": key, "rim": rim}


# ------------------------------------------------------------------ animation state
def pearl_state(t):
    """(radius, squash, skin radius or None, skin alpha)."""
    n = TL.landed(t)
    r, sq, skin_r, skin_a = R[n], 1.0, None, 0.0
    for j in range(len(TL.T_LAND)):
        if TL.T_GROW[j] <= t < TL.T_LAND[j]:
            p = (t - TL.T_GROW[j]) / TL.G_DUR
            r_old, r_new = R[j], R[j + 1]
            skin_r = r_new * (1.16 - 0.16 * ease_out(p))
            skin_a = ease(p / 0.35) * (1 - ease((p - 0.82) / 0.18))
            r = lerp(r_old, r_new, ease((p - 0.45) / 0.55))
            skin_r = max(skin_r, r * 1.004)
    if n >= 1:
        u = (t - TL.T_LAND[n - 1]) / 0.32
        if 0 <= u < 1:
            sq = 1 - 0.07 * math.sin(math.pi * u) * (1 - u)
    return r, sq, skin_r, skin_a


def r_display(t):
    """radius the camera frames: follows each landing with a 0.45 s lag."""
    h = R[0]
    for j, tl in enumerate(TL.T_LAND):
        if t > tl:
            h += (R[j + 1] - R[j]) * (1 - math.exp(-(t - tl) / 0.45))
    return h


def theta_need(r):
    """top-valve angle (deg) that clears a pearl of radius r resting in the cup."""
    top = -D_BOT + 2 * r + 0.07
    dy = PEARL_Y - Y_HINGE
    for a10 in range(0, 900):
        a = math.radians(a10 / 10)
        if -dy * math.sin(a) + D_TOP * math.cos(a) >= top:
            return a10 / 10
    return 90.0


TH = [max(15.0, theta_need(r)) for r in R]


def theta(t):
    """top valve opening (deg): opens a little just before each layer needs room, breathes, then opens wide."""
    th = TH[0]
    for j in range(1, len(R)):
        t0 = TL.T_GROW[j - 1] - 0.30
        th += (TH[j] - TH[j - 1]) * ease((t - t0) / 0.30)
    th += 1.2 * math.sin(2 * math.pi * t / 4.0)
    wide = ease_out((t - TL.T_OPEN0) / (TL.T_OPEN1 - TL.T_OPEN0))
    return lerp(th, 68.0, wide)


def pearl_center(t, r, sq):
    return (0.0, PEARL_Y, -D_BOT + 0.004 + r * sq)


def camera_pose(t):
    """(target, distance, azimuth deg, elevation deg, fstop)."""
    rd = r_display(t)
    # framing: fraction of the frame height the pearl diameter fills
    if t < 3.6:
        f = lerp(0.07, 0.20, ease(t / 3.6))
        az = lerp(-26, -12, ease(t / 3.6))
        el = lerp(30, 13, ease(t / 3.6))
    elif t < 11.0:
        x = (t - 3.6) / (11.0 - 3.6)
        f = lerp(0.20, 0.30, ease(x))
        az = lerp(-12, 10, ease(x))
        el = lerp(13, 15, x)
    elif t < TL.T_OPEN0:                                   # push in: the reflection comes into focus
        x = (t - 11.0) / (TL.T_OPEN0 - 11.0)
        f = lerp(0.30, 0.50, ease(x))
        az = lerp(10, 4, ease(x))
        el = lerp(15, 12, ease(x))
    elif t < TL.T_CUT0:                                     # pull back and up as the oyster opens wide
        x = (t - TL.T_OPEN0) / (TL.T_CUT0 - TL.T_OPEN0)
        f = lerp(0.50, 0.22, ease(x))
        az = lerp(4, 14, ease(x))
        el = lerp(12, 22, ease(x))
    else:                                                  # the cut-away: come round to see the rings
        x = (t - TL.T_CUT0) / 1.6
        f = lerp(0.22, 0.24, ease(x))
        az = lerp(14, 30, ease(x)) + 2.0 * ease((t - 17.0) / 3.5)
        el = lerp(22, 26, ease(x))
    Hf = 2 * rd / f
    d = Hf / (2 * TANV)
    r, sq, _, _ = pearl_state(t)
    c = pearl_center(t, rd, 1.0)
    lift = 0.04 + 0.125 * ease((t - TL.T_OPEN0) / (TL.T_CUT0 - TL.T_OPEN0))
    tgt = (c[0], c[1], c[2] + lift * Hf)
    fstop = 2.4 * (Hf / 1.2)
    return tgt, d, az, el, fstop


def ring_glow(i, t):
    t0 = TL.T_RING[i]
    if t < t0:
        g = 0.0
    else:
        u = t - t0
        g = 0.35 + 1.4 * math.exp(-u / 0.25) * ease(u / 0.04)
    u = t - TL.T_RESOLVE
    if u >= 0:
        g += 1.0 * math.exp(-u / 0.5) * ease(u / 0.05)
    return g


# ------------------------------------------------------------------ per frame
def apply(S, t):
    r, sq, skin_r, skin_a = pearl_state(t)
    c = pearl_center(t, r, sq)
    cut = t >= TL.T_CUT0
    for k in ("pearl", "pcut", "pcf", "wedge", "wcf"):
        S[k].hide_render = True
    vis = ["pcut", "pcf", "wedge", "wcf"] if cut else ["pearl"]
    for k in vis:
        S[k].hide_render = False
    scl = (r * (2 - sq) ** 0.5, r * (2 - sq) ** 0.5, r * sq)
    for k in ("pearl", "pcut", "pcf"):
        S[k].location = c
        S[k].scale = scl
    if cut:                                                 # the wedge lifts up and away, turning a little
        u = ease((t - TL.T_CUT0) / (TL.T_CUT1 - TL.T_CUT0)) ** 1.6
        off = (0.55 * u * r * 3, -0.35 * u * r * 3, 4.0 * u * r * 3)
        for k in ("wedge", "wcf"):
            S[k].location = (c[0] + off[0], c[1] + off[1], c[2] + off[2])
            S[k].scale = scl
            S[k].rotation_euler = (0.0, -1.1 * u, 0.6 * u)
        S["wedge"].hide_render = u >= 0.999
        S["wcf"].hide_render = u >= 0.999
    S["skin"].hide_render = skin_r is None
    if skin_r is not None:
        S["skin"].location = (c[0], c[1], -D_BOT + 0.004 + skin_r)
        S["skin"].scale = (skin_r,) * 3
        S["skin"].color = (1, 1, 1, skin_a)

    # luster
    L = TL.luster(t)
    nt = S["pearl_m"].node_tree
    nt.nodes["rough"].outputs[0].default_value = lerp(0.62, 0.045, L ** 0.8)
    nt.nodes["bump"].outputs[0].default_value = lerp(0.9, 0.0, min(1.0, L * 1.4))
    nt.nodes["tone"].outputs[0].default_value = min(1.0, 0.15 + 1.3 * L)
    nt.nodes["refl"].outputs[0].default_value = 0.62 * clamp((L - 0.15) / 0.85) ** 1.2
    k = int(TL.step_at(t))
    name = "r_final.png" if t >= TL.T_FINAL else f"r_{min(49, k):02d}.png"
    im = tex(name)
    if nt.nodes["refl_img"].image != im:
        nt.nodes["refl_img"].image = im
    glow = 0.0
    if t >= TL.T_OPEN0:
        glow = 0.55 * ease((t - TL.T_OPEN0) / 1.0) + 1.1 * math.exp(-max(0.0, t - TL.T_GLOW) / 0.45) * (t >= TL.T_GLOW)
        glow *= 1.0 - 0.45 * ease((t - TL.T_CUT0) / 0.8)
        u = t - TL.T_RESOLVE
        if u >= 0:
            glow += 0.8 * math.exp(-u / 0.5)
    nt.nodes["glow"].outputs[0].default_value = glow
    rn = S["ring_m"].node_tree
    for i in range(8):
        rn.nodes[f"ring{i}"].outputs[0].default_value = ring_glow(i, t)
    S["core"].location = (c[0], c[1] - 0.2 * r, c[2] + 0.1 * r)
    S["core"].data.energy = 40.0 * glow + (6.0 * ease((t - TL.T_RING[0]) / 0.5) if cut else 0.0)
    S["pearl"].visible_shadow = glow < 0.05
    S["halo"].location = (c[0], c[1] + 1.2 * r, c[2])
    S["halo"].scale = (r * 3.2,) * 3
    S["halo"].color = (1.0, 0.80, 0.58, 0.9 * glow)

    # oyster
    S["hinge"].rotation_euler = (-math.radians(theta(t)), 0, 0)
    for o in (S["sun"], S["sun2"]):
        o.data.node_tree.nodes["time"].outputs[0].default_value = t
    lit = 0.25 + 0.75 * ease(t / 1.8)
    S["sun"].data.energy = 26000 * lit
    S["sun2"].data.energy = 9000 * lit

    # camera
    tgt, dist, az, el, fstop = camera_pose(t)
    a, e = math.radians(az), math.radians(el)
    cam, aim = S["cam"], S["aim"]
    aim.location = tgt
    cam.location = (tgt[0] + dist * math.sin(a) * math.cos(e), tgt[1] - dist * math.cos(a) * math.cos(e),
                    tgt[2] + dist * math.sin(e))
    cam.data.dof.focus_distance = max(0.05, dist - 0.6 * r_display(t))
    cam.data.dof.aperture_fstop = fstop

    glow_in = ease((t - 0.1) / 2.0)
    for b in S["bokeh"]:
        x, y, z = b["p"]
        b["o"].location = (x + 0.2 * math.sin(0.25 * t + b["ph"]), y, z + 0.15 * math.sin(0.2 * t + 2 * b["ph"]))
        b["o"].scale = (b["r"],) * 3
        tw = 0.7 + 0.3 * math.sin(b["w"] * t * 2.0 + b["ph"])
        b["o"].color = (*b["c"], b["k"] * tw * glow_in)
    for m_ in S["snow"]:
        x, y, z = m_["p"]
        L_ = m_["L"]
        zz = (z - m_["v"] * L_ * t) % (2.4 * L_)
        m_["o"].location = (x + 0.05 * L_ * math.sin(0.5 * t + m_["ph"]), y + 0.04 * L_ * math.cos(0.4 * t + m_["ph"]),
                            SAND_Z + 0.05 + zz)
        m_["o"].scale = (m_["r"],) * 3
        m_["o"].color = (0.75, 0.92, 1.0, 1.4 * (0.4 + 0.6 * (0.5 + 0.5 * math.sin(1.1 * t + m_["ph"]))) * glow_in)
    # bubbles: a small puff from the lip at every landing, a few at the glow and on the resolve
    puffs = [(tl, j + 1) for j, tl in enumerate(TL.T_LAND)] + [(TL.T_GLOW, 7), (TL.T_RESOLVE, 7)]
    rb = random.Random(99)
    slots = []
    for (tp, j) in puffs:
        for q in range(5):
            slots.append((tp + 0.06 * q, j, rb.uniform(-0.5, 0.5), rb.uniform(0.012, 0.03), rb.uniform(0.6, 1.0),
                          rb.uniform(0, 6.28)))
    act = [s for s in slots if 0 <= t - s[0] < 3.2][:len(S["bubbles"])]
    for k, b in enumerate(S["bubbles"]):
        o = b["o"]
        if k >= len(act):
            o.hide_render = True
            continue
        t0, j, xo, rad, spd, ph = act[k]
        u = t - t0
        lip = 2 * TL.RADII[min(j, 7)] + 0.15
        th = math.radians(theta(t0))
        z0 = (Y_HINGE - (CY - AY * 0.9)) * math.sin(th) * 0.5
        o.hide_render = False
        rad *= 1 + 0.6 * (j / 7)
        o.location = (xo + 0.05 * math.sin(6 * u + ph), CY - AY * 0.85, z0 + spd * (0.9 * u + 0.25 * u * u))
        o.scale = (rad * (1 + 0.08 * math.sin(14 * u + ph)), rad, rad)
        o.color = (0.85, 0.95, 1.0, 0.9 * ease(u / 0.1) * (1 - ease((u - 2.4) / 0.8)))
    # sparkles on each landing (round the seam of the new layer)
    bursts = [(tl, j + 1) for j, tl in enumerate(TL.T_LAND)] + [(TL.T_GLOW, 7), (TL.T_RESOLVE, 7)]
    active = [b for b in bursts if 0 <= t - b[0] < 0.6][:1]
    for k, sp in enumerate(S["spark"]):
        o = sp["o"]
        if not active:
            o.hide_render = True
            continue
        tb, j = active[0]
        u = (t - tb) / 0.6
        rr = R[j] * (1.05 + 0.6 * ease_out(u) * sp["s"])
        o.hide_render = False
        o.location = (c[0] + rr * math.cos(sp["a"]) * math.cos(sp["e"]), c[1] + rr * math.sin(sp["a"]) * math.cos(sp["e"]),
                      c[2] + rr * math.sin(sp["e"]))
        s_ = 0.035 * R[j] * sp["r"] * (1 - u) ** 0.6
        o.scale = (s_,) * 3
        o.color = (1.0, 0.92, 0.80, 18.0 * (1 - u) ** 1.5)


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
    cy.volume_bounces = 1
    cy.volume_step_rate = 1.0
    cy.caustics_reflective = False
    cy.caustics_refractive = False
    cy.sample_clamp_indirect = 6.0
    sc.render.use_persistent_data = True
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_depth = "8"
    vs = sc.view_settings
    vs.view_transform = "AgX"
    try:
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
