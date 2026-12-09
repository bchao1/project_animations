"""Planet teaser: Blender (bpy 4.5) scene + per-frame animation + render. No text on screen.

A small dusty rock in deep space gathers dust and grows into a planet in 11 small pulses (one per beat; radius from the
real schedule OURS[35]). Detail appears coarse to fine: lump, then continents and oceans, then mountains and clouds,
then city lights on the night side. A little moon orbits. End: day turns to night, the lights come on, and the 11
earlier stages slide out into a row, small to big.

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
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import timeline as TL  # noqa: E402

R = TL.R
LENS = 70.0
TANV = math.tan(math.atan(18.0 * 9 / 16 / LENS))   # tan(half vertical fov), 36 mm sensor, 16:9
TANH = 18.0 / LENS
TILT = math.radians(18)                            # axial tilt of the planet
CLOUD_R, ATM_R = 1.016, 1.040                     # shell radii relative to the surface
MOON_R = 0.42
CAM_TAU = 0.45
BETA = 0.0006                                      # background blur angle (rad) -> aperture


# ------------------------------------------------------------------ helpers
clamp, ease, back_out = TL.clamp, TL.ease, TL.back_out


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


def sock(n, ident):
    for s in n.inputs:
        if s.identifier == ident:
            return s
    raise KeyError(ident)


def osock(n, ident):
    for s in n.outputs:
        if s.identifier == ident:
            return s
    raise KeyError(ident)


def L(nt, a, b):
    nt.links.new(a, b)


def val(nt, name, v=0.0):
    n = node(nt, "ShaderNodeValue")
    n.name = name
    n.outputs[0].default_value = v
    return n.outputs[0]


def math_(nt, op, a, b=None, clamp_=False):
    n = node(nt, "ShaderNodeMath", operation=op, use_clamp=clamp_)
    for k, x in enumerate((a, b)):
        if x is None:
            continue
        if isinstance(x, (int, float)):
            n.inputs[k].default_value = x
        else:
            L(nt, x, n.inputs[k])
    return n.outputs[0]


def mrange(nt, x, a, b, c=0.0, d=1.0, smooth=True):
    n = node(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP" if smooth else "LINEAR")
    n.clamp = True
    L(nt, x, n.inputs["Value"])
    for nm, v in (("From Min", a), ("From Max", b), ("To Min", c), ("To Max", d)):
        if isinstance(v, (int, float)):
            n.inputs[nm].default_value = v
        else:
            L(nt, v, n.inputs[nm])
    return n.outputs["Result"]


def ramp(nt, x, stops):
    n = node(nt, "ShaderNodeValToRGB")
    els = n.color_ramp.elements
    els[0].position, els[0].color = stops[0][0], (*stops[0][1], 1)
    els[1].position, els[1].color = stops[-1][0], (*stops[-1][1], 1)
    for p, c in stops[1:-1]:
        e = els.new(p)
        e.color = (*c, 1)
    L(nt, x, n.inputs["Fac"])
    return n.outputs["Color"]


def mixc(nt, f, a, b):
    n = node(nt, "ShaderNodeMix", data_type="RGBA")
    for s, x in ((sock(n, "Factor_Float"), f), (sock(n, "A_Color"), a), (sock(n, "B_Color"), b)):
        if isinstance(x, (int, float)):
            s.default_value = x
        elif isinstance(x, tuple):
            s.default_value = (*x, 1)
        else:
            L(nt, x, s)
    return osock(n, "Result_Color")


def noise(nt, vec, scale, detail, rough=0.55, lac=2.0, dist=0.0, kind="FBM", offset=None, gain=None):
    n = node(nt, "ShaderNodeTexNoise", noise_dimensions="3D", noise_type=kind)
    L(nt, vec, n.inputs["Vector"])
    n.inputs["Scale"].default_value = scale
    if isinstance(detail, (int, float)):
        n.inputs["Detail"].default_value = detail
    else:
        L(nt, detail, n.inputs["Detail"])
    n.inputs["Roughness"].default_value = rough
    n.inputs["Lacunarity"].default_value = lac
    n.inputs["Distortion"].default_value = dist
    if offset is not None:
        n.inputs["Offset"].default_value = offset
    if gain is not None:
        n.inputs["Gain"].default_value = gain
    return n.outputs["Fac"]


def sun_dot(nt):
    """dot(world normal, sun direction); the sun vector is a CombineXYZ named 'sun' set each frame."""
    geo = node(nt, "ShaderNodeNewGeometry")
    sv = node(nt, "ShaderNodeCombineXYZ")
    sv.name = "sun"
    dp = node(nt, "ShaderNodeVectorMath", operation="DOT_PRODUCT")
    L(nt, geo.outputs["Normal"], dp.inputs[0])
    L(nt, sv.outputs[0], dp.inputs[1])
    return dp.outputs["Value"]


def set_sun(m, s):
    n = m.node_tree.nodes.get("sun")
    if n:
        n.inputs[0].default_value, n.inputs[1].default_value, n.inputs[2].default_value = s


def setv(m, name, v):
    m.node_tree.nodes[name].outputs[0].default_value = v


def finish(nt, shader, alpha):
    tr = node(nt, "ShaderNodeBsdfTransparent")
    mx = node(nt, "ShaderNodeMixShader")
    L(nt, alpha, mx.inputs[0])
    L(nt, tr.outputs[0], mx.inputs[1])
    L(nt, shader, mx.inputs[2])
    L(nt, mx.outputs[0], nt.nodes["Material Output"].inputs["Surface"])


# ------------------------------------------------------------------ materials
def mat_planet(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    P = node(nt, "ShaderNodeTexCoord").outputs["Object"]
    det = val(nt, "detail", 2.0)
    sea = val(nt, "sea", 0.1)
    life = val(nt, "life", 0.0)
    mount = val(nt, "mount", 0.0)
    snow = val(nt, "snow", 0.0)
    city = val(nt, "city", 0.0)
    cityk = val(nt, "cityk", 1.0)
    alpha = val(nt, "alpha", 1.0)
    bumpd = val(nt, "bumpd", 0.02)

    h = noise(nt, P, 1.45, det, rough=0.56, lac=2.0, dist=0.15)
    elev = math_(nt, "SUBTRACT", h, sea)
    depth = math_(nt, "SUBTRACT", sea, h)
    land = mrange(nt, elev, -0.004, 0.004)
    # land colours: sand coast, greens, brown highlands; dry dune belts from a second low noise
    lc = ramp(nt, mrange(nt, elev, 0.0, 0.24, smooth=False),
              [(0.0, (0.60, 0.48, 0.28)), (0.05, (0.28, 0.33, 0.12)), (0.22, (0.10, 0.25, 0.08)),
               (0.5, (0.07, 0.17, 0.07)), (0.75, (0.30, 0.22, 0.14)), (1.0, (0.42, 0.37, 0.31))])
    dry = mrange(nt, noise(nt, P, 2.1, 2.0, rough=0.5), 0.47, 0.60)
    dune = ramp(nt, noise(nt, P, 9.0, 3.0), [(0.3, (0.55, 0.38, 0.20)), (0.7, (0.78, 0.58, 0.34))])
    lc = mixc(nt, math_(nt, "MULTIPLY", dry, 0.85), lc, dune)
    lat = math_(nt, "ABSOLUTE", node(nt, "ShaderNodeSeparateXYZ").outputs["Z"])
    sepn = nt.nodes[-1]
    L(nt, P, sepn.inputs[0])
    smask = math_(nt, "MAXIMUM", mrange(nt, elev, 0.15, 0.2), mrange(nt, lat, 0.80, 0.87))
    smask = math_(nt, "MULTIPLY", smask, snow)
    lc = mixc(nt, smask, lc, (0.86, 0.89, 0.94))
    oc = ramp(nt, mrange(nt, depth, 0.0, 0.13, smooth=False),
              [(0.0, (0.04, 0.34, 0.40)), (0.22, (0.02, 0.15, 0.30)), (1.0, (0.008, 0.035, 0.13))])
    earth = mixc(nt, land, oc, lc)
    # dusty rock with soft craters
    vor = node(nt, "ShaderNodeTexVoronoi", voronoi_dimensions="3D", feature="F1")
    L(nt, P, vor.inputs["Vector"])
    vor.inputs["Scale"].default_value = 4.5
    crater = mrange(nt, vor.outputs["Distance"], 0.0, 0.32, -1.0, 0.0)
    rock = ramp(nt, h, [(0.28, (0.09, 0.075, 0.066)), (0.5, (0.25, 0.21, 0.18)), (0.72, (0.47, 0.41, 0.35))])
    rock = mixc(nt, mrange(nt, crater, -1.0, -0.4, 0.35, 0.0), rock, (0.07, 0.06, 0.055))
    base = mixc(nt, life, rock, earth)
    L(nt, base, p.inputs["Base Color"])
    rgh = math_(nt, "ADD", 0.16, math_(nt, "MULTIPLY", land, 0.66))
    L(nt, math_(nt, "ADD", math_(nt, "MULTIPLY", rgh, life), math_(nt, "MULTIPLY", 0.9, math_(nt, "SUBTRACT", 1.0, life))),
      p.inputs["Roughness"])
    # bump: rock relief + craters (fade out with life), sea-clamped relief + ridged mountains inland
    rock_h = math_(nt, "ADD", h, math_(nt, "MULTIPLY", crater, 0.22))
    ridge = noise(nt, P, 3.2, math_(nt, "SUBTRACT", det, 1.2, True), rough=0.55, lac=2.1, kind="RIDGED_MULTIFRACTAL",
                  offset=1.0, gain=2.2)
    inland = mrange(nt, elev, 0.01, 0.09)
    mtn = math_(nt, "MULTIPLY", math_(nt, "MULTIPLY", ridge, inland), math_(nt, "MULTIPLY", mount, 0.30))
    earth_h = math_(nt, "ADD", math_(nt, "MULTIPLY", math_(nt, "MAXIMUM", h, sea), 0.5), mtn)
    H = math_(nt, "ADD", math_(nt, "MULTIPLY", rock_h, math_(nt, "SUBTRACT", 1.0, life)),
              math_(nt, "MULTIPLY", earth_h, life))
    bump = node(nt, "ShaderNodeBump")
    bump.inputs["Strength"].default_value = 1.0
    L(nt, bumpd, bump.inputs["Distance"])
    L(nt, H, bump.inputs["Height"])
    L(nt, bump.outputs["Normal"], p.inputs["Normal"])
    # city lights: small dots in Voronoi cells, on land, near coasts and in populated patches, on the night side
    cv = node(nt, "ShaderNodeTexVoronoi", voronoi_dimensions="3D", feature="F1")
    L(nt, P, cv.inputs["Vector"])
    cv.inputs["Scale"].default_value = 85.0
    dot = mrange(nt, cv.outputs["Distance"], 0.26, 0.0)
    sc = node(nt, "ShaderNodeSeparateColor")
    L(nt, cv.outputs["Color"], sc.inputs[0])
    pop = mrange(nt, noise(nt, P, 3.6, 3.0), 0.47, 0.62)
    coast = mrange(nt, elev, 0.07, 0.0)
    dens = math_(nt, "MINIMUM", 1.0, math_(nt, "ADD", math_(nt, "MULTIPLY", pop, 0.75), math_(nt, "MULTIPLY", coast, 0.55)))
    on = math_(nt, "LESS_THAN", sc.outputs[0], math_(nt, "MULTIPLY", dens, city))
    night = mrange(nt, sun_dot(nt), 0.06, -0.16)
    nomask = math_(nt, "MULTIPLY", math_(nt, "MULTIPLY", land, math_(nt, "SUBTRACT", 1.0, smask)), night)
    bright = math_(nt, "ADD", 0.5, math_(nt, "MULTIPLY", sc.outputs[1], 1.0))
    ce = math_(nt, "MULTIPLY", math_(nt, "MULTIPLY", dot, on), math_(nt, "MULTIPLY", bright, 14.0))
    haze = math_(nt, "MULTIPLY", math_(nt, "MULTIPLY", pop, city), 0.10)
    estr = math_(nt, "MULTIPLY", math_(nt, "MULTIPLY", math_(nt, "ADD", ce, haze), nomask), cityk)
    p.inputs["Emission Color"].default_value = (1.0, 0.60, 0.27, 1)
    L(nt, estr, p.inputs["Emission Strength"])
    p.inputs["Specular IOR Level"].default_value = 0.5
    finish(nt, p.outputs[0], alpha)
    return m


def mat_cloud(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    P = node(nt, "ShaderNodeTexCoord").outputs["Object"]
    det = val(nt, "detail", 4.0)
    cl = val(nt, "cloud", 0.0)
    warp = noise(nt, P, 1.2, 2.0)
    q = node(nt, "ShaderNodeVectorMath", operation="ADD")
    L(nt, P, q.inputs[0])
    L(nt, warp, q.inputs[1])
    c = noise(nt, q.outputs[0], 2.3, det, rough=0.62, dist=0.5)
    a = math_(nt, "MULTIPLY", mrange(nt, c, 0.50, 0.66), math_(nt, "MULTIPLY", cl, 0.92))
    p.inputs["Base Color"].default_value = (0.92, 0.93, 0.96, 1)
    p.inputs["Roughness"].default_value = 1.0
    p.inputs["Specular IOR Level"].default_value = 0.1
    finish(nt, p.outputs[0], a)
    return m


def mat_atm(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    atm = val(nt, "atm", 0.0)
    lw = node(nt, "ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.5
    rim = math_(nt, "POWER", lw.outputs["Facing"], 3.0)
    lit = mrange(nt, sun_dot(nt), -0.35, 0.55, 0.06, 1.0)
    s = math_(nt, "MULTIPLY", math_(nt, "MULTIPLY", rim, lit), math_(nt, "MULTIPLY", atm, 2.6))
    em = node(nt, "ShaderNodeEmission")
    em.inputs["Color"].default_value = (0.32, 0.58, 1.0, 1)
    L(nt, s, em.inputs["Strength"])
    tr = node(nt, "ShaderNodeBsdfTransparent")
    add = node(nt, "ShaderNodeAddShader")
    L(nt, tr.outputs[0], add.inputs[0])
    L(nt, em.outputs[0], add.inputs[1])
    L(nt, add.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    return m


def mat_moon(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    P = node(nt, "ShaderNodeTexCoord").outputs["Object"]
    vor = node(nt, "ShaderNodeTexVoronoi", voronoi_dimensions="3D", feature="F1")
    L(nt, P, vor.inputs["Vector"])
    vor.inputs["Scale"].default_value = 3.2
    cr = mrange(nt, vor.outputs["Distance"], 0.0, 0.35, -1.0, 0.0)
    h = noise(nt, P, 2.0, 5.0)
    col = ramp(nt, h, [(0.3, (0.30, 0.29, 0.31)), (0.7, (0.62, 0.60, 0.60))])
    col = mixc(nt, mrange(nt, cr, -1.0, -0.5, 0.4, 0.0), col, (0.20, 0.19, 0.20))
    L(nt, col, p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.92
    bump = node(nt, "ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.03
    L(nt, math_(nt, "ADD", h, math_(nt, "MULTIPLY", cr, 0.35)), bump.inputs["Height"])
    L(nt, bump.outputs["Normal"], p.inputs["Normal"])
    return m


def mat_glow(name, edge0, edge1, gauss=False):
    """additive soft disc on a 2x2 plane: emission = obj colour rgb * obj alpha * falloff(radius), plus transparent."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    tc = node(nt, "ShaderNodeTexCoord")
    ln = node(nt, "ShaderNodeVectorMath", operation="LENGTH")
    L(nt, tc.outputs["Object"], ln.inputs[0])
    fall = mrange(nt, ln.outputs["Value"], edge0, edge1, 1.0, 0.0)
    if gauss:
        fall = math_(nt, "POWER", fall, 2.2)
    oi = node(nt, "ShaderNodeObjectInfo")
    em = node(nt, "ShaderNodeEmission")
    L(nt, oi.outputs["Color"], em.inputs["Color"])
    L(nt, math_(nt, "MULTIPLY", oi.outputs["Alpha"], fall), em.inputs["Strength"])
    tr = node(nt, "ShaderNodeBsdfTransparent")
    add = node(nt, "ShaderNodeAddShader")
    L(nt, tr.outputs[0], add.inputs[0])
    L(nt, em.outputs[0], add.inputs[1])
    L(nt, add.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    return m


def mat_emit_objcolor(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    oi = node(nt, "ShaderNodeObjectInfo")
    em = node(nt, "ShaderNodeEmission")
    L(nt, oi.outputs["Color"], em.inputs["Color"])
    L(nt, oi.outputs["Alpha"], em.inputs["Strength"])
    L(nt, em.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    return m


def world():
    w = bpy.data.worlds.new("space")
    bpy.context.scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    bg = nt.nodes["Background"]
    d = node(nt, "ShaderNodeTexCoord").outputs["Generated"]
    nrm = node(nt, "ShaderNodeVectorMath", operation="NORMALIZE")
    L(nt, d, nrm.inputs[0])
    d = nrm.outputs[0]
    # nebula: two noises shape soft clouds; a third picks violet, rose or teal
    n1 = noise(nt, d, 1.1, 7.0, rough=0.6, dist=0.35)
    n2 = noise(nt, d, 2.8, 6.0, rough=0.58)
    dens = math_(nt, "MULTIPLY", mrange(nt, n1, 0.44, 0.74), mrange(nt, n2, 0.38, 0.80))
    col = ramp(nt, noise(nt, d, 0.9, 2.0), [(0.32, (0.05, 0.22, 0.32)), (0.5, (0.30, 0.10, 0.45)),
                                             (0.68, (0.55, 0.14, 0.30))])
    neb = val(nt, "neb", 0.2)
    nebc = mixc(nt, math_(nt, "MULTIPLY", dens, neb), (0.0, 0.0, 0.0), col)
    # stars: two Voronoi layers, a dot at each feature point, most cells empty
    stars = None
    for scale, keep, rad, gain in ((260.0, 0.80, 0.07, 1.6), (90.0, 0.95, 0.045, 6.0)):
        v = node(nt, "ShaderNodeTexVoronoi", voronoi_dimensions="3D", feature="F1")
        L(nt, d, v.inputs["Vector"])
        v.inputs["Scale"].default_value = scale
        s = node(nt, "ShaderNodeSeparateColor")
        L(nt, v.outputs["Color"], s.inputs[0])
        on = math_(nt, "GREATER_THAN", s.outputs[0], keep)
        b = math_(nt, "MULTIPLY", mrange(nt, v.outputs["Distance"], rad, 0.0), on)
        b = math_(nt, "MULTIPLY", b, math_(nt, "MULTIPLY", math_(nt, "POWER", s.outputs[1], 3.0), gain))
        stars = b if stars is None else math_(nt, "ADD", stars, b)
    stv = val(nt, "stars", 1.0)
    sc = mixc(nt, math_(nt, "MULTIPLY", stars, stv), (0.0, 0.0, 0.0), (0.85, 0.88, 1.0))
    add = node(nt, "ShaderNodeMix", data_type="RGBA", blend_type="ADD")
    sock(add, "Factor_Float").default_value = 1.0
    L(nt, nebc, sock(add, "A_Color"))
    L(nt, sc, sock(add, "B_Color"))
    lp = node(nt, "ShaderNodeLightPath")
    amb = mixc(nt, lp.outputs["Is Camera Ray"], (0.004, 0.004, 0.009), osock(add, "Result_Color"))
    L(nt, amb, bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 1.0
    return w


# ------------------------------------------------------------------ geometry
def lump_field(V, seed):
    """band-limited low-frequency field on the unit sphere (random plane waves), scaled to max |f| = 1."""
    rng = np.random.default_rng(seed)
    f = np.zeros(len(V))
    for _ in range(22):
        k = rng.normal(size=3)
        k /= np.linalg.norm(k)
        fr = rng.uniform(0.25, 1.1)
        f += rng.uniform(0.4, 1.0) / fr * np.cos(2 * np.pi * fr * (V @ k) + rng.uniform(0, 6.28))
    f -= f.mean()
    return f / np.abs(f).max()


def sphere_mesh(name, subdiv, seed):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=1.0)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return me


def add_lump_key(o, seed):
    me = o.data
    V = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", V)
    V = V.reshape(-1, 3)
    f = lump_field(V, seed)
    o.shape_key_add(name="basis")
    k = o.shape_key_add(name="lump")
    k.data.foreach_set("co", (V * (1 + f[:, None])).ravel())
    k.slider_min, k.slider_max = 0.0, 1.0
    return k


# ------------------------------------------------------------------ scene
def slots():
    X = [0.0] * 12
    for i in range(10, -1, -1):
        gap = 0.40 + 0.12 * R[i] + (1.1 if i == 10 else 0.0)
        X[i] = X[i + 1] - (R[i + 1] + gap + R[i])
    left, right = X[0] - R[0], 5.8                      # room on the right for the moon orbit
    return X, 0.5 * (left + right), right - left


XS, XC, WROW = slots()


def build():
    sc = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    world()

    def obj(name, me, mats):
        o = bpy.data.objects.new(name, me)
        sc.collection.objects.link(o)
        for _ in mats:
            if len(me.materials) < len(mats):
                me.materials.append(mats[0])
        o.material_slots[0].link = "OBJECT"
        o.material_slots[0].material = mats[0]
        return o

    planets = []                                       # index 11 = the main planet, 0..10 = ladder stages
    for i in range(12):
        me = sphere_mesh(f"pm{i}", 7 if i == 11 else 6, 0)
        m = mat_planet(f"planet{i}")
        surf = obj(f"surf{i}", me, [m])
        key = add_lump_key(surf, 5)
        p = TL.params(i)
        d = {"surf": surf, "key": key, "mat": m, "cloud": None, "atm": None}
        if i == 11 or p["cloud"] > 0.01:
            mc = mat_cloud(f"cloud{i}")
            d["cloud"] = obj(f"cloud{i}", me, [mc])
            d["cmat"] = mc
            d["cloud"].visible_shadow = True
        if i == 11 or p["atm"] > 0.01:
            ma = mat_atm(f"atm{i}")
            d["atm"] = obj(f"atm{i}", me, [ma])
            d["amat"] = ma
            d["atm"].visible_shadow = False
            d["atm"].visible_diffuse = False
            d["atm"].visible_glossy = False
        planets.append(d)

    mme = sphere_mesh("moon", 5, 0)
    moon = obj("moon", mme, [mat_moon("moon")])
    mk = add_lump_key(moon, 9)
    mk.value = 0.08

    rig = bpy.data.objects.new("rig", None)
    sc.collection.objects.link(rig)
    sund = bpy.data.lights.new("sun", "SUN")
    sund.energy = 4.2
    sund.color = (1.0, 0.93, 0.84)
    sund.angle = math.radians(0.6)
    sun = bpy.data.objects.new("sun", sund)
    sc.collection.objects.link(sun)
    rd = bpy.data.lights.new("rim", "AREA")
    rd.shape = "DISK"
    rd.size = 1.0
    rd.color = (0.45, 0.55, 1.0)
    rim = bpy.data.objects.new("rim", rd)
    sc.collection.objects.link(rim)
    rim.parent = rig
    rim.location = (1.3, 1.9, 0.7)
    rim.rotation_euler = Vector((-1.3, -1.9, -0.7)).to_track_quat("-Z", "Y").to_euler()

    # glow discs: dust motes, accretion disk, infall shells, moon dust, bokeh, nebula halos; sparks
    bpy.ops.mesh.primitive_plane_add(size=2)
    disc = bpy.context.object.data
    bpy.data.objects.remove(bpy.context.object, do_unlink=True)
    disc_b = disc.copy()
    disc_b.materials.append(mat_glow("bokeh", 0.72, 1.0))
    disc_d = disc.copy()
    disc_d.materials.append(mat_glow("dust", 0.0, 1.0, gauss=True))
    sph = sphere_mesh("spark", 2, 0)
    sph.materials.append(mat_emit_objcolor("emit"))
    rnd = random.Random(7)

    def glow(name, me, parent=None):
        o = bpy.data.objects.new(name, me)
        sc.collection.objects.link(o)
        o.visible_shadow = False
        o.visible_diffuse = False
        o.visible_glossy = False
        if parent:
            o.parent = parent
        return o

    def rdir(front=0.0):
        while True:
            v = Vector((rnd.gauss(0, 1), rnd.gauss(0, 1), rnd.gauss(0, 1)))
            if v.length > 1e-3:
                v.normalize()
                if v.y < 1 - front:
                    return v

    halos = []
    for k, (loc, scl, col, a) in enumerate((((0.0, 7.0, 0.4), (16, 11), (0.22, 0.07, 0.30), 0.55),
                                           ((-2.2, 6.5, 1.3), (6.0, 4.2), (0.12, 0.30, 0.40), 0.35),
                                           ((2.5, 6.8, -1.0), (5.0, 3.6), (0.55, 0.22, 0.28), 0.30))):
        o = glow(f"halo{k}", disc_d, rig)
        o.location = loc
        o.rotation_euler = (math.radians(90), 0, 0)
        o.scale = (*scl, 1)
        o.color = (*col, a)
        halos.append((o, a))
    flash = glow("flash", disc_d)
    bokeh = []
    for k in range(26):
        o = glow(f"bokeh{k}", disc_b, rig)
        bokeh.append({"o": o, "p": (rnd.uniform(-7.5, 7.5), rnd.uniform(6.0, 12.0), rnd.uniform(-3.5, 4.0)),
                      "r": rnd.uniform(0.10, 0.34), "ph": rnd.uniform(0, 6.28), "w": rnd.uniform(0.3, 1.0),
                      "c": rnd.choice([(1.0, 0.62, 0.30), (0.55, 0.45, 1.0), (0.35, 0.75, 0.95), (0.95, 0.45, 0.60)]),
                      "k": rnd.uniform(0.3, 0.9)})
    motes = []
    for k in range(130):
        r = math.exp(rnd.uniform(math.log(1.7), math.log(17.0)))
        v = rdir()
        motes.append({"o": glow(f"mote{k}", disc_d), "p": v * r, "r": 0.012 + 0.0045 * r, "ph": rnd.uniform(0, 6.28),
                      "c": rnd.choice([(1.0, 0.78, 0.52), (1.0, 0.70, 0.45), (0.75, 0.70, 1.0)])})
    disk = []
    for k in range(150):
        disk.append({"o": glow(f"disk{k}", disc_d), "r0": rnd.uniform(0.0, 1.0), "v": rnd.uniform(0.07, 0.16),
                     "th": rnd.uniform(0, 6.28), "z": rnd.gauss(0, 0.05), "s": rnd.uniform(0.7, 1.4),
                     "c": rnd.choice([(1.0, 0.76, 0.50), (1.0, 0.66, 0.42), (0.85, 0.70, 0.95)])})
    shell = []
    for k in range(40):
        shell.append({"o": glow(f"shell{k}", disc_d), "dirs": [rdir(0.6) for _ in range(11)],
                      "r0": [rnd.uniform(2.0, 3.0) for _ in range(11)], "s": rnd.uniform(0.7, 1.3)})
    mdust = []
    for k in range(16):
        mdust.append({"o": glow(f"mdust{k}", disc_d), "d": rdir(), "r0": rnd.uniform(1.0, 2.2)})
    spark = []
    for k in range(28):
        o = bpy.data.objects.new(f"spark{k}", sph)
        sc.collection.objects.link(o)
        o.visible_shadow = False
        spark.append({"o": o, "a": rnd.uniform(0, 6.28), "s": rnd.uniform(0.75, 1.4), "z": rnd.uniform(-0.6, 0.6),
                      "r": rnd.uniform(0.010, 0.02)})

    cd = bpy.data.cameras.new("cam")
    cd.lens = LENS
    cd.sensor_width = 36
    cd.sensor_fit = "HORIZONTAL"
    cd.dof.use_dof = True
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
    for b in [x["o"] for x in bokeh + motes + disk + shell + mdust] + [flash]:
        cr = b.constraints.new("COPY_ROTATION")
        cr.target = cam
    return {"planets": planets, "moon": moon, "rig": rig, "sun": sun, "rim": (rim, 900.0), "halos": halos,
            "flash": flash, "bokeh": bokeh, "motes": motes, "disk": disk, "shell": shell, "mdust": mdust,
            "spark": spark, "cam": cam, "aim": aim}


# ------------------------------------------------------------------ animation state
def r_display(t):
    """planet radius the camera frames: it follows each growth with a lag, so each pulse first looks bigger."""
    r = R[0]
    for j, tl in enumerate(TL.T_LAND):
        if t > tl:
            r += (R[j + 1] - R[j]) * (1 - math.exp(-(t - tl) / CAM_TAU))
    return r


def r_smooth(t):
    r = R[0]
    for j, tl in enumerate(TL.T_LAND):
        if t > tl:
            r += (R[j + 1] - R[j]) * (1 - math.exp(-(t - tl) / 0.3))
    return r


def sun_angle(t):
    return math.radians(lerp(42, 100, ease((t - TL.T_SUN0) / (TL.T_SUN1 - TL.T_SUN0))))


def sun_vec(t):
    a = sun_angle(t)
    return Vector((-math.sin(a), -math.cos(a), 0.32)).normalized()


def city_level(t):
    return sum(ease((t - tc) / 0.12) for tc in TL.T_CITY) / len(TL.T_CITY)


ORB_PHI, ORB_BETA = math.radians(60), math.radians(35)
E1 = Vector((math.cos(ORB_PHI), math.sin(ORB_PHI), 0.0))
E2 = Vector((-math.sin(ORB_PHI) * math.cos(ORB_BETA), math.cos(ORB_PHI) * math.cos(ORB_BETA), math.sin(ORB_BETA)))


def moon_pos(t):
    rho = 1.45 * r_smooth(t) + 0.35
    th = math.radians(200) + 2 * math.pi * (t - TL.T_MOON) / 5.5
    return rho * (math.cos(th) * E1 + math.sin(th) * E2)


def ladder_state(i, t):
    """position and scale of ladder stage i (0..10), or None while it is still hidden behind the planet."""
    k = 10 - i
    t0 = TL.T_OUT[k]
    if t < t0:
        return None
    p = clamp((t - t0) / TL.OUT_DUR)
    e = ease(p)
    x = lerp(0.0, XS[i], e)
    y = lerp(R[11] + R[i] + 1.0, 0.0, ease_out(p))
    z = 0.9 * math.sin(math.pi * e) * (0.5 + 0.1 * R[i])
    s = lerp(0.55, 1.0, ease_out(p / 0.8))
    u = (t - t0 - TL.OUT_DUR) / 0.3
    if 0 <= u < 1:
        s *= 1 + 0.06 * math.sin(math.pi * u) * (1 - u)
    return (x, y, z), s


def hop(i, t):
    u = (t - TL.T_HOP - 0.035 * i) / 0.4
    return 1 + 0.045 * math.sin(math.pi * u) if 0 <= u < 1 else 1.0


def camera_pose(t):
    """(target, distance, azimuth deg, elevation deg, rig size)."""
    def pose_abc(tt):
        rd = r_display(tt)
        if tt < TL.T_LAND[0]:
            x = ease(tt / TL.T_LAND[0])
            f, az, el = lerp(0.13, 0.29, x), lerp(-24, -8, x), lerp(11, 7, x)
        elif tt < TL.T_C0:
            x = (tt - TL.T_LAND[0]) / (TL.T_C0 - TL.T_LAND[0])
            f, az, el = lerp(0.29, 0.33, x), lerp(-8, 6, ease(x)), 7.0
        else:
            x = (tt - TL.T_C0) / (TL.T_D0 - TL.T_C0)
            f, az, el = lerp(0.33, 0.50, ease(x / 0.5)), lerp(6, 16, ease(x)), lerp(7, 5, ease(x))
        d = 2 * rd / (f * 2 * TANV)
        return Vector((0.0, 0.0, 0.0)), d, az, el, 2 * rd

    if t < TL.T_D0:
        return pose_abc(t)
    tg0, d0, az0, el0, s0 = pose_abc(TL.T_D0)
    d1 = WROW * 1.08 / (2 * TANH)
    x = ease((t - TL.T_D0) / (TL.T_D1 - TL.T_D0))
    push = 1 - 0.04 * ease((t - TL.T_D1) / (TL.T_FADE1 - TL.T_D1))
    tg = Vector((lerp(0.0, XC, x), 0.0, lerp(0.0, 0.25, x)))
    # distance in log space so the pull-back feels even
    d = math.exp(lerp(math.log(d0), math.log(d1 * push), x))
    return tg, d, lerp(az0, 0.0, x), lerp(el0, 3.5, x), lerp(s0, WROW * 0.16, x)


def set_planet(d, g, t, loc, scale, rot_z, city=0.0, cityk=1.0, size_world=1.0):
    p = TL.params(g, t)
    d["key"].value = p["lump"]
    m = d["mat"]
    setv(m, "detail", p["detail"])
    setv(m, "sea", lerp(0.12, 0.505, p["ocean"]))
    setv(m, "life", p["life"])
    setv(m, "mount", p["mount"])
    setv(m, "snow", p["snow"])
    setv(m, "city", city)
    setv(m, "cityk", cityk)
    setv(m, "bumpd", 0.035 * size_world)
    for part, k in (("surf", 1.0), ("cloud", CLOUD_R), ("atm", ATM_R)):
        o = d[part]
        if o is None:
            continue
        o.hide_render = False
        o.location = loc
        o.scale = (scale * k,) * 3
        o.rotation_euler = (TILT, 0.0, rot_z * (1.25 if part == "cloud" else 1.0))
    if d["cloud"] is not None:
        setv(d["cmat"], "detail", max(1.0, p["detail"] - 1.0))
        setv(d["cmat"], "cloud", p["cloud"])
        d["cloud"].hide_render = p["cloud"] < 0.005
    if d["atm"] is not None:
        setv(d["amat"], "atm", p["atm"])
        d["atm"].hide_render = p["atm"] < 0.005


def hide_planet(d):
    for part in ("surf", "cloud", "atm"):
        if d[part] is not None:
            d[part].hide_render = True


def apply(S, t):
    sv = sun_vec(t)
    S["sun"].rotation_euler = sv.to_track_quat("Z", "Y").to_euler()
    for d in S["planets"]:
        for m in [d["mat"], d.get("amat")]:
            if m is not None:
                set_sun(m, tuple(sv))
    # the main planet
    rt = TL.radius(t)
    g = TL.stage(t)
    spin = 0.22 * t
    hop_k = 1 + 0.9 * math.exp(-max(0.0, t - TL.T_HOP) / 0.35) * (t >= TL.T_HOP)
    set_planet(S["planets"][11], g, t if g < 1e-6 else None, (0, 0, 0), rt * hop(11, t), spin,
               city=city_level(t), cityk=hop_k, size_world=rt)
    # ladder stages
    for i in range(11):
        st = ladder_state(i, t)
        if st is None:
            hide_planet(S["planets"][i])
            continue
        loc, s = st
        set_planet(S["planets"][i], float(i), None, loc, R[i] * s * hop(i, t), 0.22 * t + 1.3 * i, size_world=R[i])

    # moon: forms from dust at T_MOON, then orbits
    mo = S["moon"]
    mp = moon_pos(t)
    ms = back_out((t - TL.T_MOON) / 0.32, 1.6) if t >= TL.T_MOON else 0.0
    mo.hide_render = ms <= 0.0
    mo.location = mp
    mo.scale = (MOON_R * max(ms, 1e-3) * hop(12, t),) * 3
    mo.rotation_euler = (0.3, 0.2, 0.4 * t)
    for k, md in enumerate(S["mdust"]):
        u = (t - (TL.T_MOON - 0.5)) / 0.5
        o = md["o"]
        o.hide_render = not (0 <= u < 1)
        if o.hide_render:
            continue
        rr = MOON_R * (0.4 + md["r0"] * 2.5 * (1 - u) ** 1.4)
        o.location = mp + md["d"] * rr
        o.scale = (0.05 + 0.03 * (1 - u),) * 3
        o.color = (1.0, 0.82, 0.6, 2.6 * ease(u / 0.3))

    # camera
    tgt, dist, az, el, size = camera_pose(t)
    a, e = math.radians(az), math.radians(el)
    cam, aim = S["cam"], S["aim"]
    aim.location = tgt
    cam.location = (tgt[0] + dist * math.sin(a) * math.cos(e), tgt[1] - dist * math.cos(a) * math.cos(e),
                    tgt[2] + dist * math.sin(e))
    cam.data.dof.focus_distance = max(0.1, dist - (rt if t < TL.T_D0 else 0.0))
    cam.data.dof.aperture_fstop = 0.035 / (BETA * dist)
    rig = S["rig"]
    rig.location = tgt
    rig.scale = (size,) * 3
    wake = ease(t / 1.8)
    rim, e0 = S["rim"]
    rim.data.energy = e0 * size * size * (0.4 + 0.6 * wake)
    S["sun"].data.energy = 4.2 * (0.25 + 0.75 * wake)
    for o, k in S["halos"]:
        o.color = (*o.color[:3], k * (0.3 + 0.7 * wake))
    for b in S["bokeh"]:
        x, y, z = b["p"]
        b["o"].location = (x + 0.15 * math.sin(0.3 * t + b["ph"]), y, z + 0.12 * math.sin(0.25 * t + 2 * b["ph"]))
        b["o"].scale = (b["r"],) * 3
        tw = 0.75 + 0.25 * math.sin(b["w"] * t * 2.0 + b["ph"])
        b["o"].color = (*b["c"], 0.9 * b["k"] * tw * wake)
    # dust fixed in the world (slow drift); the planet swallows motes it grows past
    for m_ in S["motes"]:
        pp = m_["p"]
        m_["o"].location = (pp.x + 0.05 * math.sin(0.5 * t + m_["ph"]), pp.y, pp.z + 0.05 * math.cos(0.4 * t + m_["ph"]))
        m_["o"].scale = (m_["r"],) * 3
        tw = 0.55 + 0.45 * math.sin(1.3 * t + m_["ph"])
        m_["o"].color = (*m_["c"], 2.0 * tw * wake)
    # accretion disk: spirals in during A, thins out over B
    disk_a = (0.35 + 0.65 * wake) * (1 - ease((t - TL.T_LAND[0]) / 4.5))
    r_in, r_out = rt * 1.02, rt * 1.02 + 6.0
    for p_ in S["disk"]:
        o = p_["o"]
        o.hide_render = disk_a <= 0.005
        if o.hide_render:
            continue
        u = (p_["r0"] - p_["v"] * t) % 1.0
        rr = r_in + (r_out - r_in) * u ** 1.3
        th = p_["th"] + t * 1.6 / max(rr, 0.8) ** 1.1
        x, y = rr * math.cos(th), rr * math.sin(th)
        ct, st_ = math.cos(math.radians(16)), math.sin(math.radians(16))
        z = p_["z"] * rr
        o.location = (x, y * ct - z * st_, y * st_ + z * ct)
        o.scale = (0.035 * p_["s"] * (0.7 + 0.12 * rr),) * 3
        fade = ease((rr - r_in) / 0.5) * (1 - ease((u - 0.8) / 0.2))
        o.color = (*p_["c"], 2.4 * disk_a * fade)
    # infall shells: dust falls onto the planet in the 0.42 s before each beat
    j_act = None
    for j, tl in enumerate(TL.T_LAND):
        if tl - TL.G_DUR <= t < tl:
            j_act = j
    for p_ in S["shell"]:
        o = p_["o"]
        o.hide_render = j_act is None
        if j_act is None:
            continue
        tau = (t - (TL.T_LAND[j_act] - TL.G_DUR)) / TL.G_DUR
        r0 = R[j_act]
        rr = lerp(p_["r0"][j_act] * r0 + 0.6, r0 * 0.99, tau ** 1.7)
        dv = p_["dirs"][j_act]
        sw = 0.9 * (1 - tau)
        dv = Vector((dv.x * math.cos(sw) - dv.y * math.sin(sw), dv.x * math.sin(sw) + dv.y * math.cos(sw), dv.z))
        o.location = dv * rr
        o.scale = (0.045 * r0 * p_["s"],) * 3
        o.color = (1.0, 0.80, 0.55, 3.2 * ease(tau / 0.3) * (1 - ease((tau - 0.88) / 0.12)))
    # flash halo on each landing, behind the limb
    fl = S["flash"]
    best = None
    for tl in TL.T_LAND:
        if 0 <= t - tl < 0.7:
            best = tl
    fl.hide_render = best is None
    if best is not None:
        fl.location = (0, 0, 0)
        fl.scale = (1.9 * rt,) * 3
        fl.color = (1.0, 0.72, 0.45, 0.9 * math.exp(-(t - best) / 0.22))
    # sparks at each landing (limb) and when the moon forms
    bursts = [(tl, Vector((0, 0, 0)), R[j + 1] * 1.05) for j, tl in enumerate(TL.T_LAND)]
    bursts.append((TL.T_MOON, moon_pos(TL.T_MOON), MOON_R * 1.4))
    active = [b for b in bursts if 0 <= t - b[0] < 0.55][:1]
    camdir = (cam.location - Vector(tgt)).normalized()
    side = camdir.cross(Vector((0, 0, 1))).normalized()
    up = side.cross(camdir).normalized()
    for sp in S["spark"]:
        o = sp["o"]
        if not active:
            o.hide_render = True
            continue
        tb, c, Rb = active[0]
        u = (t - tb) / 0.55
        r = Rb * (1.0 + 0.45 * ease_out(u) * sp["s"])
        o.hide_render = False
        o.location = c + r * (math.cos(sp["a"]) * side + math.sin(sp["a"]) * up) + camdir * (sp["z"] * Rb * 0.3)
        s_ = 0.7 * sp["r"] * Rb * (1 - u) ** 0.7
        o.scale = (s_,) * 3
        o.color = (1.0, 0.80, 0.45, 28.0 * (1 - u) ** 1.5)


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
    cy.max_bounces = 6
    cy.transparent_max_bounces = 24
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
    vs.exposure = 0.4
    sc.render.fps = TL.FPS
    # soft bloom for city lights, sparks and the sunlit limb
    sc.use_nodes = True
    nt = sc.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    rl = nt.nodes.new("CompositorNodeRLayers")
    gl = nt.nodes.new("CompositorNodeGlare")
    gl.glare_type = "BLOOM"
    gl.inputs["Threshold"].default_value = 1.0
    gl.inputs["Strength"].default_value = 0.45
    gl.inputs["Size"].default_value = 0.6
    co = nt.nodes.new("CompositorNodeComposite")
    nt.links.new(rl.outputs["Image"], gl.inputs["Image"])
    nt.links.new(gl.outputs["Image"], co.inputs["Image"])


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
    sc = bpy.context.scene
    if a.res:
        sc.render.resolution_x, sc.render.resolution_y = map(int, a.res.split("x"))
    if os.environ.get("BTHREADS"):
        sc.render.threads_mode = "FIXED"
        sc.render.threads = int(os.environ["BTHREADS"])
    if a.samples:
        sc.cycles.samples = a.samples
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
