"""Planet teaser: Blender (bpy 4.5) scene + per-frame animation + render. No text on screen.

A small dusty rock gathers dust and grows into a living planet in 11 small steps (the real sizes of OURS[35]), its
detail rising coarse to fine: a grey lump, a round rock with glowing seams, first seas, continents, green land,
mountains and snow, clouds, and at the end city lights on the night side. Then the star swings behind it (day to
night, the cities switch on, the moon passes), and the 11 earlier stages pop up in a row beside it, small to big.

Run with the bpy venv (see CLAUDE.md):
  LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib /home/bchao/bulk/envs/bpy45/bin/python scene.py \
      --mode preview|final --times 0,6.2,12 | --frames 0:1230 [--stride N] [--out DIR] [--device CPU|GPU]
Frames go to DIR/f_0000.png (stills: DIR/still_<mode>_<t>.png). Existing frames are skipped.
"""
import argparse
import math
import os
import random
import sys

import bpy
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import timeline as TL  # noqa: E402

R = TL.R                                    # planet radius per stage (smallest = 1)
NST = TL.NST
LENS = 50.0
TANH = 18.0 / LENS                          # tan(half horizontal fov), 36 mm sensor
TANV = TANH * 9 / 16
MOON_R = 0.26
CAM_TAU = 0.45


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


def sm(x, a, b):
    return ease((x - a) / (b - a))


# ------------------------------------------------------------------ stage look (coarse to fine)
def look(lvl):
    """shader and shape values for detail level lvl in 0..11 (stage j has level j)."""
    lump = clamp(1 - lvl / 3.4)
    hot = 0.08 + 0.30 * sm(lvl, 0, 1.5) if lvl < 1.5 else 0.38 * (1 - sm(lvl, 1.5, 3.4))
    sea = sm(lvl, 3.0, 5.0)
    return {
        "lump": lump,
        "hot": hot,
        "det": 0.4 + 1.25 * lvl,                         # noise octaves: the detail rises with the size
        "sl": lerp(0.24, 0.515, sea),                    # sea level: water fills the low basins first
        "sea": sea,
        "green": sm(lvl, 4.6, 6.6),
        "snow": sm(lvl, 6.4, 8.2),
        "bump": 0.55 * lump + 0.25 + 0.45 * sm(lvl, 5.5, 7.5),
        "atmo": sm(lvl, 3.8, 5.8),
        "cloud": sm(lvl, 7.0, 9.6),
        "cdet": 1.0 + 1.6 * clamp(lvl - 6.5, 0, 5),
        "city": 0.0,
    }


# ------------------------------------------------------------------ materials
def node(nt, kind, **kw):
    n = nt.nodes.new(kind)
    for k, v in kw.items():
        setattr(n, k, v)
    return n


def attr(nt, name):
    a = node(nt, "ShaderNodeAttribute", attribute_type="OBJECT", attribute_name=name)
    return a.outputs["Fac"]


def mrange(nt, x, a, b, c=0.0, d=1.0, smooth=False):
    m = node(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP" if smooth else "LINEAR")
    for k, v in (("From Min", a), ("From Max", b), ("To Min", c), ("To Max", d)):
        if isinstance(v, (int, float)):
            m.inputs[k].default_value = v
        else:
            nt.links.new(v, m.inputs[k])
    nt.links.new(x, m.inputs["Value"])
    return m.outputs["Result"]


def math_(nt, op, a, b=None):
    m = node(nt, "ShaderNodeMath", operation=op)
    for i, v in enumerate((a, b)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            m.inputs[i].default_value = v
        else:
            nt.links.new(v, m.inputs[i])
    return m.outputs[0]


def mix(nt, fac, a, b):
    m = node(nt, "ShaderNodeMix", data_type="RGBA", blend_type="MIX")
    if isinstance(fac, (int, float)):
        m.inputs["Factor"].default_value = fac
    else:
        nt.links.new(fac, m.inputs["Factor"])
    for k, v in (("A", a), ("B", b)):
        if isinstance(v, tuple):
            m.inputs[k].default_value = (*v, 1.0)
        else:
            nt.links.new(v, m.inputs[k])
    return m.outputs["Result"]


def ramp(nt, x, stops):
    r = node(nt, "ShaderNodeValToRGB")
    el = r.color_ramp.elements
    while len(el) < len(stops):
        el.new(0.5)
    for e, (p, c) in zip(el, stops):
        e.position = p
        e.color = (*c, 1.0)
    nt.links.new(x, r.inputs["Fac"])
    return r.outputs["Color"]


def sun_dot(nt):
    """dot(world normal, direction to the star); the star direction lives in value nodes Lx, Ly, Lz (set per frame)."""
    geo = node(nt, "ShaderNodeNewGeometry")
    cx = node(nt, "ShaderNodeCombineXYZ")
    for ax in "XYZ":
        v = node(nt, "ShaderNodeValue")
        v.name = "L" + ax.lower()
        nt.links.new(v.outputs[0], cx.inputs[ax])
    d = node(nt, "ShaderNodeVectorMath", operation="DOT_PRODUCT")
    nt.links.new(geo.outputs["Normal"], d.inputs[0])
    nt.links.new(cx.outputs[0], d.inputs[1])
    return d.outputs["Value"]


def noise(nt, vec, scale, detail, rough=0.55, distort=0.0):
    n = node(nt, "ShaderNodeTexNoise", noise_dimensions="3D")
    nt.links.new(vec, n.inputs["Vector"])
    n.inputs["Scale"].default_value = scale
    if isinstance(detail, (int, float)):
        n.inputs["Detail"].default_value = detail
    else:
        nt.links.new(detail, n.inputs["Detail"])
    n.inputs["Roughness"].default_value = rough
    n.inputs["Distortion"].default_value = distort
    return n


def mat_planet():
    m = bpy.data.materials.new("planet")
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    co = node(nt, "ShaderNodeTexCoord").outputs["Object"]
    h = noise(nt, co, 1.35, attr(nt, "det"), 0.56).outputs["Fac"]
    sl = attr(nt, "sl")
    land = mrange(nt, h, sl, math_(nt, "ADD", sl, 0.006))
    e01 = mrange(nt, h, sl, math_(nt, "ADD", sl, 0.22))
    rock = ramp(nt, h, [(0.30, (0.045, 0.043, 0.042)), (0.50, (0.15, 0.14, 0.13)), (0.72, (0.34, 0.31, 0.28))])
    desert = ramp(nt, e01, [(0.0, (0.50, 0.40, 0.26)), (0.3, (0.36, 0.25, 0.15)), (0.7, (0.24, 0.17, 0.11)),
                            (1.0, (0.45, 0.42, 0.40))])
    veg = ramp(nt, e01, [(0.0, (0.55, 0.50, 0.33)), (0.04, (0.15, 0.30, 0.08)), (0.30, (0.06, 0.19, 0.05)),
                         (0.55, (0.20, 0.20, 0.08)), (0.75, (0.30, 0.22, 0.14)), (1.0, (0.42, 0.40, 0.38))])
    landc = mix(nt, attr(nt, "sea"), rock, desert)
    landc = mix(nt, attr(nt, "green"), landc, veg)
    sep = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(co, sep.inputs[0])
    az = math_(nt, "ABSOLUTE", sep.outputs["Z"])
    wob = noise(nt, co, 3.0, 4.0).outputs["Fac"]
    polar = mrange(nt, math_(nt, "ADD", az, math_(nt, "MULTIPLY", wob, 0.18)), 0.88, 0.93)
    peaks = mrange(nt, e01, 0.70, 0.80)
    snow = math_(nt, "MULTIPLY", math_(nt, "MAXIMUM", polar, peaks), attr(nt, "snow"))
    landc = mix(nt, snow, landc, (0.80, 0.83, 0.88))
    shallow = mrange(nt, h, math_(nt, "SUBTRACT", sl, 0.09), sl)
    ocean = mix(nt, shallow, (0.004, 0.020, 0.060), (0.018, 0.110, 0.180))
    ocean = mix(nt, math_(nt, "MULTIPLY", polar, attr(nt, "snow")), ocean, (0.78, 0.82, 0.88))
    base = mix(nt, land, ocean, landc)
    lw = node(nt, "ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.35
    haze = math_(nt, "MULTIPLY", math_(nt, "POWER", lw.outputs["Fresnel"], 2.0), math_(nt, "MULTIPLY", attr(nt, "atmo"), 0.55))
    base = mix(nt, haze, base, (0.30, 0.50, 0.95))
    nt.links.new(base, p.inputs["Base Color"])
    rough = mrange(nt, land, 0.0, 1.0, 0.50, 0.85)
    nt.links.new(math_(nt, "MAXIMUM", rough, snow), p.inputs["Roughness"])
    bump = node(nt, "ShaderNodeBump")
    nt.links.new(attr(nt, "bump"), bump.inputs["Strength"])
    bump.inputs["Distance"].default_value = 0.12
    nt.links.new(bump.outputs["Normal"], p.inputs["Normal"])
    # young rock: glowing seams that cool down
    warp = noise(nt, co, 1.8, 3.0, 0.5, 0.0)
    wv = node(nt, "ShaderNodeVectorMath", operation="MULTIPLY_ADD")
    nt.links.new(warp.outputs["Color"], wv.inputs[0])
    wv.inputs[1].default_value = (0.45, 0.45, 0.45)
    nt.links.new(co, wv.inputs[2])
    vs = node(nt, "ShaderNodeTexVoronoi", feature="DISTANCE_TO_EDGE")
    nt.links.new(wv.outputs[0], vs.inputs["Vector"])
    vs.inputs["Scale"].default_value = 2.6
    seam = mrange(nt, vs.outputs["Distance"], 0.0, 0.016, 1.0, 0.0, smooth=True)
    # craters on the bare rock (bump only, fade out as seas arrive)
    vc = node(nt, "ShaderNodeTexVoronoi", feature="F1")
    nt.links.new(co, vc.inputs["Vector"])
    vc.inputs["Scale"].default_value = 5.0
    crater = mrange(nt, vc.outputs["Distance"], 0.05, 0.42, 0.0, 1.0, smooth=True)
    crater = math_(nt, "MULTIPLY", crater, math_(nt, "MULTIPLY", math_(nt, "SUBTRACT", 1.0, attr(nt, "sea")), 0.06))
    lowland = mrange(nt, h, 0.40, 0.62, 1.0, 0.25)
    hot = math_(nt, "MULTIPLY", math_(nt, "MULTIPLY", seam, lowland), math_(nt, "MULTIPLY", attr(nt, "hot"), 2.6))
    nt.links.new(math_(nt, "ADD", math_(nt, "MAXIMUM", h, sl), crater), bump.inputs["Height"])
    # city lights: points in clusters near the coast, on land, on the night side; they switch on in random order
    night = mrange(nt, sun_dot(nt), -0.02, 0.20, 1.0, 0.0, smooth=True)
    city_on = attr(nt, "city")

    def lights(scale, r0, r1, cl_scale, cl_lo, gain):
        v = node(nt, "ShaderNodeTexVoronoi", feature="F1")
        nt.links.new(co, v.inputs["Vector"])
        v.inputs["Scale"].default_value = scale
        pts = mrange(nt, v.outputs["Distance"], r0, r1, 1.0, 0.0, smooth=True)
        sr = node(nt, "ShaderNodeSeparateColor")
        nt.links.new(v.outputs["Color"], sr.inputs[0])
        on = mrange(nt, sr.outputs["Red"], math_(nt, "SUBTRACT", city_on, 0.04), city_on, 1.0, 0.0)
        cl = mrange(nt, noise(nt, co, cl_scale, 3.0).outputs["Fac"], cl_lo, cl_lo + 0.12)
        return math_(nt, "MULTIPLY", math_(nt, "MULTIPLY", pts, on), math_(nt, "MULTIPLY", cl, gain))
    c = math_(nt, "ADD", lights(46.0, 0.05, 0.19, 4.5, 0.46, 1.0), lights(110.0, 0.04, 0.14, 3.2, 0.41, 0.6))
    coast = mrange(nt, e01, 0.02, 0.40, 1.0, 0.12)
    c = math_(nt, "MULTIPLY", c, math_(nt, "MULTIPLY", coast, land))
    c = math_(nt, "MULTIPLY", c, math_(nt, "MULTIPLY", math_(nt, "SUBTRACT", 1.0, snow), night))
    c = math_(nt, "MULTIPLY", c, math_(nt, "MULTIPLY", attr(nt, "cgain"), 16.0))
    add = node(nt, "ShaderNodeMix", data_type="RGBA", blend_type="ADD")
    add.inputs["Factor"].default_value = 1.0
    hc = node(nt, "ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
    hc.inputs["Factor"].default_value = 1.0
    hc.inputs["A"].default_value = (1.0, 0.30, 0.06, 1)
    cv = node(nt, "ShaderNodeCombineColor")
    nt.links.new(hot, cv.inputs[0])
    nt.links.new(hot, cv.inputs[1])
    nt.links.new(hot, cv.inputs[2])
    nt.links.new(cv.outputs[0], hc.inputs["B"])
    cc = node(nt, "ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
    cc.inputs["Factor"].default_value = 1.0
    cc.inputs["A"].default_value = (1.0, 0.62, 0.26, 1)
    cv2 = node(nt, "ShaderNodeCombineColor")
    for i in range(3):
        nt.links.new(c, cv2.inputs[i])
    nt.links.new(cv2.outputs[0], cc.inputs["B"])
    nt.links.new(hc.outputs["Result"], add.inputs["A"])
    nt.links.new(cc.outputs["Result"], add.inputs["B"])
    nt.links.new(add.outputs["Result"], p.inputs["Emission Color"])
    p.inputs["Emission Strength"].default_value = 1.0
    p.inputs["Specular IOR Level"].default_value = 0.5
    return m


def mat_cloud():
    m = bpy.data.materials.new("cloud")
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    co = node(nt, "ShaderNodeTexCoord").outputs["Object"]
    mp = node(nt, "ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.0, 1.0, 2.2)
    nt.links.new(co, mp.inputs["Vector"])
    n = noise(nt, mp.outputs["Vector"], 2.1, attr(nt, "cdet"), 0.62, 0.55).outputs["Fac"]
    thr = attr(nt, "cthr")
    a = mrange(nt, n, thr, math_(nt, "ADD", thr, 0.13), smooth=True)
    nt.links.new(math_(nt, "MULTIPLY", a, 0.92), p.inputs["Alpha"])
    p.inputs["Base Color"].default_value = (0.92, 0.93, 0.96, 1)
    p.inputs["Roughness"].default_value = 0.95
    p.inputs["Specular IOR Level"].default_value = 0.2
    return m


def mat_atmo():
    m = bpy.data.materials.new("atmo")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    out = nt.nodes["Material Output"]
    lw = node(nt, "ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.4
    f = math_(nt, "POWER", lw.outputs["Facing"], 3.2)
    sd = sun_dot(nt)
    day = mrange(nt, sd, -0.25, 0.35, 0.03, 1.5, smooth=True)
    s = math_(nt, "MULTIPLY", math_(nt, "MULTIPLY", f, day), math_(nt, "MULTIPLY", attr(nt, "atmo"), 2.6))
    em = node(nt, "ShaderNodeEmission")
    tw = mrange(nt, sd, -0.12, 0.30, smooth=True)                 # twilight: warm near the terminator, blue by day
    nt.links.new(mix(nt, tw, (1.0, 0.50, 0.26), (0.30, 0.55, 1.0)), em.inputs["Color"])
    nt.links.new(s, em.inputs["Strength"])
    tr = node(nt, "ShaderNodeBsdfTransparent")
    ad = node(nt, "ShaderNodeAddShader")
    nt.links.new(tr.outputs[0], ad.inputs[0])
    nt.links.new(em.outputs[0], ad.inputs[1])
    nt.links.new(ad.outputs[0], out.inputs["Surface"])
    return m


def mat_moon():
    m = bpy.data.materials.new("moon")
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    co = node(nt, "ShaderNodeTexCoord").outputs["Object"]
    n = noise(nt, co, 3.0, 6.0).outputs["Fac"]
    v = node(nt, "ShaderNodeTexVoronoi", feature="F1")
    nt.links.new(co, v.inputs["Vector"])
    v.inputs["Scale"].default_value = 4.0
    crater = mrange(nt, v.outputs["Distance"], 0.05, 0.35, 0.0, 1.0, smooth=True)
    nt.links.new(ramp(nt, n, [(0.35, (0.16, 0.155, 0.15)), (0.65, (0.42, 0.40, 0.38))]), p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.95
    b = node(nt, "ShaderNodeBump")
    nt.links.new(math_(nt, "ADD", crater, math_(nt, "MULTIPLY", n, 0.5)), b.inputs["Height"])
    b.inputs["Strength"].default_value = 0.45
    b.inputs["Distance"].default_value = 0.1
    nt.links.new(b.outputs["Normal"], p.inputs["Normal"])
    p.inputs["Emission Color"].default_value = (0.55, 0.62, 0.80, 1)      # faint earthshine
    p.inputs["Emission Strength"].default_value = 0.08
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
    fall = mrange(nt, ln.outputs["Value"], edge0, edge1, 1.0, 0.0, smooth=True)
    if gauss:
        fall = math_(nt, "POWER", fall, 2.2)
    oi = node(nt, "ShaderNodeObjectInfo")
    mul = math_(nt, "MULTIPLY", oi.outputs["Alpha"], fall)
    em = node(nt, "ShaderNodeEmission")
    nt.links.new(oi.outputs["Color"], em.inputs["Color"])
    nt.links.new(mul, em.inputs["Strength"])
    tr = node(nt, "ShaderNodeBsdfTransparent")
    add = node(nt, "ShaderNodeAddShader")
    nt.links.new(tr.outputs[0], add.inputs[0])
    nt.links.new(em.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], out.inputs["Surface"])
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


def mat_bg():
    m = bpy.data.materials.new("bg")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    t = node(nt, "ShaderNodeTexImage")
    t.image = bpy.data.images.load(os.path.join(HERE, "data", "bg.png"))
    t.interpolation = "Cubic"
    em = node(nt, "ShaderNodeEmission")
    nt.links.new(t.outputs["Color"], em.inputs["Color"])
    v = node(nt, "ShaderNodeValue")
    v.name = "k"
    v.outputs[0].default_value = 1.0
    nt.links.new(v.outputs[0], em.inputs["Strength"])
    nt.links.new(em.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    return m


def camera_only(o):
    o.visible_shadow = False
    o.visible_diffuse = False
    o.visible_glossy = False
    o.visible_transmission = False
    o.visible_volume_scatter = False


# ------------------------------------------------------------------ scene
def mesh_ico(sub):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=sub, radius=1.0)
    o = bpy.context.object
    me = o.data
    bpy.data.objects.remove(o, do_unlink=True)
    for p in me.polygons:
        p.use_smooth = True
    return me


def build():
    sc = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    rnd = random.Random(35)
    me_p = mesh_ico(6)
    me_s = mesh_ico(5)
    mp, mc, ma = mat_planet(), mat_cloud(), mat_atmo()
    me_p.materials.append(mp)
    me_c = me_s.copy()
    me_c.materials.append(mc)
    me_a = me_s.copy()
    me_a.materials.append(ma)
    tx1 = bpy.data.textures.new("lump1", "CLOUDS")
    tx1.noise_scale = 0.85
    tx1.noise_depth = 1
    tx2 = bpy.data.textures.new("lump2", "CLOUDS")
    tx2.noise_scale = 0.32
    tx2.noise_depth = 2
    planets = []
    for i in range(NST):
        o = bpy.data.objects.new(f"planet{i}", me_p)
        sc.collection.objects.link(o)
        o.rotation_mode = "ZYX"
        mods = []
        for k, tx in enumerate((tx1, tx2)):
            md = o.modifiers.new(f"lump{k}", "DISPLACE")
            md.texture = tx
            md.texture_coords = "LOCAL"
            md.mid_level = 0.5
            mods.append(md)
        cl = bpy.data.objects.new(f"cloud{i}", me_c)
        sc.collection.objects.link(cl)
        cl.parent = o
        cl.scale = (1.012,) * 3
        at = bpy.data.objects.new(f"atmo{i}", me_a)
        sc.collection.objects.link(at)
        at.parent = o
        at.scale = (1.035,) * 3
        camera_only(at)
        planets.append({"o": o, "cl": cl, "at": at, "mods": mods, "ph": rnd.uniform(0, 6.28)})

    bpy.ops.mesh.primitive_uv_sphere_add(radius=1, segments=64, ring_count=32)
    moon = bpy.context.object
    moon.name = "moon"
    for p in moon.data.polygons:
        p.use_smooth = True
    moon.data.materials.append(mat_moon())
    moon.visible_shadow = False

    # glow discs: bokeh, dust, halo (camera facing)
    bpy.ops.mesh.primitive_plane_add(size=2)
    disc = bpy.context.object.data
    bpy.data.objects.remove(bpy.context.object, do_unlink=True)
    disc_b = disc.copy()
    disc_b.materials.append(mat_glow("bokeh", 0.72, 1.0))
    disc_d = disc.copy()
    disc_d.materials.append(mat_glow("dust", 0.0, 1.0, gauss=True))
    disc_h = disc.copy()
    disc_h.materials.append(mat_glow("halo", 0.0, 1.0, gauss=True))
    disc_bg = disc.copy()
    disc_bg.materials.append(mat_bg())

    cd = bpy.data.cameras.new("cam")
    cd.lens = LENS
    cd.sensor_width = 36
    cd.sensor_fit = "HORIZONTAL"
    cd.dof.use_dof = True
    cd.clip_end = 5000
    cam = bpy.data.objects.new("cam", cd)
    sc.collection.objects.link(cam)
    sc.camera = cam
    aim = bpy.data.objects.new("aim", None)
    sc.collection.objects.link(aim)
    c = cam.constraints.new("TRACK_TO")
    c.target = aim
    c.track_axis = "TRACK_NEGATIVE_Z"
    c.up_axis = "UP_Y"
    rig = bpy.data.objects.new("rig", None)
    sc.collection.objects.link(rig)

    def facing(name, me, parent=None):
        o = bpy.data.objects.new(name, me)
        sc.collection.objects.link(o)
        camera_only(o)
        if parent:
            o.parent = parent
        cr = o.constraints.new("COPY_ROTATION")
        cr.target = cam
        return o

    bg = facing("bg", disc_bg)
    halo = facing("halo", disc_h, rig)
    halo.location = (0.4, 5.0, 0.3)
    halo.scale = (5.5, 4.0, 1)
    halo.color = (0.20, 0.07, 0.26, 0.55)
    star = facing("star", disc_h)
    star_core = facing("star_core", disc_h)
    star_mid = facing("star_mid", disc_h)
    streak = facing("streak", disc_h)
    bokeh = []
    for k in range(12):
        o = facing(f"bokeh{k}", disc_b, rig)
        bokeh.append({"o": o, "p": (rnd.uniform(-7.5, 7.5), rnd.uniform(5.0, 10.0), rnd.uniform(-4.0, 4.0)),
                      "r": rnd.uniform(0.22, 0.50), "ph": rnd.uniform(0, 6.28), "w": rnd.uniform(0.3, 1.0),
                      "c": rnd.choice([(1.0, 0.62, 0.30), (1.0, 0.70, 0.40), (1.0, 0.55, 0.28), (0.85, 0.45, 0.75)]),
                      "k": rnd.uniform(0.12, 0.35)})
    dust = []
    for k in range(160):
        L = (1.0, 2.2, 4.6)[k % 3]
        o = facing(f"dust{k}", disc_d)
        th = rnd.uniform(0, 6.28)
        dust.append({"o": o, "L": L, "th": th, "el": rnd.uniform(-0.6, 0.6), "u0": rnd.random(),
                     "r": rnd.uniform(0.010, 0.022) * L ** 0.8, "ph": rnd.uniform(0, 6.28), "v": rnd.uniform(0.04, 0.08)})
    puff = []
    for k in range(2 * 30):
        o = facing(f"puff{k}", disc_d)
        z = rnd.uniform(-0.85, 0.85)
        a = rnd.uniform(0, 6.28)
        puff.append({"o": o, "d": (math.sqrt(1 - z * z) * math.cos(a), math.sqrt(1 - z * z) * math.sin(a), z),
                     "r0": rnd.uniform(2.0, 2.9), "sw": rnd.uniform(0.6, 1.4) * rnd.choice((-1, 1)),
                     "s": rnd.uniform(0.6, 1.3), "dl": rnd.uniform(0.0, 0.18)})
    flash = [facing(f"flash{i}", disc_h) for i in range(NST)]
    emis = mat_emit_objcolor("emit")
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1, segments=12, ring_count=6)
    sph = bpy.context.object.data
    bpy.data.objects.remove(bpy.context.object, do_unlink=True)
    sph.materials.append(emis)
    spark = []
    for k in range(32):
        o = bpy.data.objects.new(f"spark{k}", sph)
        sc.collection.objects.link(o)
        camera_only(o)
        spark.append({"o": o, "a": rnd.uniform(0, 6.28), "s": rnd.uniform(0.7, 1.35), "r": rnd.uniform(0.010, 0.02)})

    # lights: the distant star (sun) and a faint blue fill from the other side
    sd = bpy.data.lights.new("sun", "SUN")
    sd.energy = 3.6
    sd.angle = math.radians(1.0)
    sd.color = (1.0, 0.92, 0.82)
    sun = bpy.data.objects.new("sun", sd)
    sc.collection.objects.link(sun)
    fd = bpy.data.lights.new("fill", "SUN")
    fd.energy = 0.05
    fd.color = (0.45, 0.55, 1.0)
    fill = bpy.data.objects.new("fill", fd)
    sc.collection.objects.link(fill)

    w = sc.world or bpy.data.worlds.new("world")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.0025, 0.0025, 0.0045, 1)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
    return {"planets": planets, "moon": moon, "cam": cam, "aim": aim, "rig": rig, "bg": bg, "halo": halo,
            "star": star, "star_core": star_core, "star_mid": star_mid, "streak": streak, "bokeh": bokeh, "dust": dust, "puff": puff, "flash": flash,
            "spark": spark, "sun": sun, "fill": fill, "mats": (mp, ma)}


# ------------------------------------------------------------------ animation state
def slots():
    X = [0.0] * NST
    for i in range(NST - 2, -1, -1):
        gap = 0.45 + 0.10 * R[i] + (1.5 if i == NST - 2 else 0.0)   # room for the moon next to the big planet
        X[i] = X[i + 1] - (R[i + 1] + gap + R[i])
    left, right = X[0] - R[0], X[-1] + R[-1]
    return X, 0.5 * (left + right), right - left


XS, XC, WROW = slots()


def r_main(t):
    r = R[0]
    for j, tl in enumerate(TL.T_LAND):
        r += (R[j + 1] - R[j]) * back_out((t - tl) / TL.GROW, 1.6)
    return r


def lvl_main(t):
    return sum(ease((t - tl) / TL.LVL) for tl in TL.T_LAND)


def r_disp(t):
    """radius the camera frames: follows each growth with a lag."""
    h = R[0]
    for j, tl in enumerate(TL.T_LAND):
        if t > tl:
            h += (R[j + 1] - R[j]) * (1 - math.exp(-(t - tl) / CAM_TAU))
    return h


def sun_phi(t):
    """angle of the star from the camera direction (0 = behind the camera, 90 = screen left, 180 = behind the planet),
    and its elevation, in degrees."""
    if t < TL.T_SUN0:
        return 74.0, 16.0
    if t < TL.T_D0:
        x = ease((t - TL.T_SUN0) / (TL.T_SUN1 - TL.T_SUN0))
        return lerp(74, 174, x), lerp(16, 2, x)
    x = ease((t - TL.T_D0) / (TL.T_D1 + 0.25 - TL.T_D0))
    return lerp(174, 90, x), lerp(2, 16, x)


def camera_pose(t):
    """(target, distance, azimuth deg, elevation deg, fstop scale, size)."""
    def abc(tt):
        h = r_disp(tt)
        if tt < 6.4:
            x = ease(tt / 6.4)
            f, az, el = lerp(0.34, 0.40, x), lerp(-20, -8, x), lerp(10, 7, x)
            tx = 0.0
        elif tt < TL.T_LAND[-1] + 0.5:
            x = (tt - 6.4) / (TL.T_LAND[-1] + 0.5 - 6.4)
            f, az, el, tx = lerp(0.40, 0.45, x), lerp(-8, 4, ease(x)), 7.0, 0.0
        else:
            x = ease((tt - TL.T_LAND[-1] - 0.5) / 2.0)
            f, az, el, tx = lerp(0.45, 0.60, x), lerp(4, 1, x), lerp(7, 5, x), -0.10 * x
        d = 2 * h / (f * 2 * TANV)
        return (tx * h * 2, 0.0, 0.0), d, az, el, 1.7, h

    if t < TL.T_D0:
        return abc(t)
    (tx0, ty0, tz0), d0, az0, el0, fs0, s0 = abc(TL.T_D0 - 1e-3)
    d1 = WROW * 1.10 / (2 * TANH)
    x = ease((t - TL.T_D0) / (TL.T_D1 - TL.T_D0 + 0.6))
    push = 1 - 0.05 * ease((t - TL.T_D1) / (TL.T_FADE1 - TL.T_D1))
    tgt = (lerp(tx0, XC, x), 0.0, lerp(tz0, 0.35, x))
    return tgt, lerp(d0, d1 * push, x), lerp(az0, -2.0, x), lerp(el0, 4.0, x), lerp(fs0, 2.2, x), lerp(s0, 3.0, x)


def planet_states(t):
    """per planet: None (hidden) or dict(x, r, lvl look, spin, tumble, city)."""
    st = [None] * NST
    lv = lvl_main(t)
    L = look(lv)
    L["city"] = 1.02 * ease((t - TL.T_CITY0) / (TL.T_CITY1 - TL.T_CITY0))
    L["cgain"] = 1.0
    st[NST - 1] = {"x": 0.0, "r": r_main(t), "L": L, "lvl": lv}
    if t >= TL.T_D0:
        for i in range(NST - 1):
            p = (t - TL.T_POP[i]) / TL.POP
            if p < 0:
                continue
            Li = look(float(i))
            Li["cgain"] = 1.0
            st[i] = {"x": XS[i], "r": R[i] * back_out(p, 2.0), "L": Li, "lvl": float(i)}
    for i, s in enumerate(st):
        if s is None:
            continue
        u = (t - TL.T_RES - 0.045 * i) / 0.5
        if 0 <= u < 1:
            s["r"] *= 1 + 0.05 * math.sin(math.pi * u) * (1 - u)
    s = st[NST - 1]
    if t >= TL.T_RES:                                   # the cities flare up on the last strum
        s["L"]["cgain"] = 1.0 + 0.8 * math.exp(-(t - TL.T_RES) / 0.5)
    return st


def moon_pos(t, rr):
    w = (4 * math.pi - math.pi / 2) / TL.T_MOON        # on the left at t = 0, in front at T_MOON
    th = math.pi / 2 + w * (t - TL.T_MOON)
    a = 1.55 * rr + 0.55
    if t < TL.T_D0:
        ax, ay = a, a
    else:
        x = ease((t - TL.T_D0) / (TL.T_D1 - TL.T_D0))
        ax, ay = lerp(a, R[-1] + 0.85, x), lerp(a, 6.0, x)
    return (ax * math.cos(th), -ay * math.sin(th), -0.16 * ay * math.sin(th) + 0.10 * rr)


# ------------------------------------------------------------------ per frame
def set_look(P, s, t, i):
    o, L = P["o"], s["L"]
    for k in ("det", "sl", "sea", "green", "snow", "bump", "atmo", "hot", "city", "cgain"):
        o[k] = float(L.get(k, 0.0))
    P["cl"]["cdet"] = float(L["cdet"])
    P["cl"]["cthr"] = float(lerp(0.80, 0.50, L["cloud"]))
    P["at"]["atmo"] = float(L["atmo"])
    for k, md in enumerate(P["mods"]):
        st_ = (0.42, 0.10)[k] * L["lump"]
        md.strength = st_
        md.show_render = st_ > 1e-4
        md.show_viewport = st_ > 1e-4
    P["cl"].hide_render = L["cloud"] < 0.01
    P["at"].hide_render = L["atmo"] < 0.01
    o.update_tag()
    P["cl"].update_tag()
    P["at"].update_tag()


def apply(S, t):
    st = planet_states(t)
    tgt, dist, az, el, fstop, size = camera_pose(t)
    a, e = math.radians(az), math.radians(el)
    cam, aim = S["cam"], S["aim"]
    aim.location = tgt
    cpos = Vector((tgt[0] + dist * math.sin(a) * math.cos(e), tgt[1] - dist * math.cos(a) * math.cos(e),
                   tgt[2] + dist * math.sin(e)))
    cam.location = cpos
    view = (Vector(tgt) - cpos).normalized()
    right = Vector((math.cos(a), math.sin(a), 0.0))
    up = right.cross(view).normalized()
    cam.data.dof.focus_distance = max(0.1, dist - 0.85 * size)
    cam.data.dof.aperture_fstop = fstop * size
    rig = S["rig"]
    rig.location = tgt
    rig.scale = (size, size, size)

    # star direction (relative to the camera), the sun lamp and the visible star glow
    phi, sel = sun_phi(t)
    ph, se = math.radians(phi), math.radians(sel)
    toward = Vector((math.sin(a), -math.cos(a), 0.0))
    left = -right
    Lh = toward * math.cos(ph) + left * math.sin(ph)
    Ldir = (Lh * math.cos(se) + Vector((0, 0, math.sin(se)))).normalized()
    S["sun"].rotation_euler = (-Ldir).to_track_quat("-Z", "Y").to_euler()
    S["fill"].rotation_euler = (Ldir).to_track_quat("-Z", "Y").to_euler()
    for m in S["mats"]:
        nt = m.node_tree
        for ax, v in zip("xyz", Ldir):
            nt.nodes["L" + ax].outputs[0].default_value = v
    behind = clamp((phi - 120) / 30)
    sdir = (Vector(tgt) + Ldir * 1e4 - cpos).normalized()       # an infinitely far star, drawn just before the backdrop
    dsd = 0.9 * dist * 3.0
    S["star"].location = cpos + sdir * dsd
    S["star"].scale = (0.42 * dsd * TANH,) * 3
    S["star"].color = (1.0, 0.66, 0.42, 0.30 * behind)
    S["star_core"].location = cpos + sdir * (dsd * 0.99)
    S["star_core"].scale = (0.022 * dsd * TANH,) * 3
    S["star_core"].color = (1.0, 0.95, 0.88, 24.0 * behind)
    S["star_mid"].location = cpos + sdir * (dsd * 0.995)
    S["star_mid"].scale = (0.075 * dsd * TANH,) * 3
    S["star_mid"].color = (1.0, 0.82, 0.60, 2.6 * behind)
    S["streak"].location = cpos + sdir * (dsd * 0.985)
    S["streak"].scale = (0.60 * dsd * TANH, 0.007 * dsd * TANH, 1)
    S["streak"].color = (1.0, 0.80, 0.60, 1.3 * behind)
    for n in ("star", "star_core", "star_mid", "streak"):
        S[n].hide_render = behind <= 0

    # planets
    for i, P in enumerate(S["planets"]):
        s = st[i]
        hid = s is None
        for o in (P["o"], P["cl"], P["at"]):
            o.hide_render = hid
        if hid:
            continue
        set_look(P, s, t, i)
        o = P["o"]
        lump = s["L"]["lump"]
        tum = lump * 0.5
        spin = P["ph"] + 2 * math.pi * t / 16.0 + (0.9 if i == NST - 1 else 0.37 * i)
        o.rotation_euler = (math.radians(23.0) + tum * math.sin(0.9 * t), tum * 0.8 * math.sin(0.6 * t + 1.0),
                            spin + tum * 0.9 * math.sin(0.45 * t))
        o.location = (s["x"], 0.0, 0.0)
        o.scale = (s["r"],) * 3
        P["cl"].rotation_euler = (0.0, 0.0, 0.05 * t)

    # moon
    rr = st[NST - 1]["r"]
    mp = moon_pos(t, rr)
    S["moon"].location = mp
    S["moon"].scale = (MOON_R,) * 3
    S["moon"].rotation_euler = (0.3, 0.0, 0.4 * t)

    # backdrop: a far plane that fills the frame
    dp = dist * 3.0
    S["bg"].location = cpos + view * dp
    S["bg"].scale = (dp * TANH * 1.25, dp * TANH * 1.25 * 9 / 16 * 1.0, 1)
    glow_in = 0.65 + 0.35 * ease(t / 2.0)
    S["bg"].active_material.node_tree.nodes["k"].outputs[0].default_value = 0.55 * glow_in
    S["halo"].color = (*S["halo"].color[:3], 0.55 * glow_in)
    for b in S["bokeh"]:
        x, y, z = b["p"]
        b["o"].location = (x + 0.15 * math.sin(0.3 * t + b["ph"]), y, z + 0.12 * math.sin(0.25 * t + 2 * b["ph"]))
        b["o"].scale = (b["r"],) * 3
        tw = 0.75 + 0.25 * math.sin(b["w"] * t * 2.0 + b["ph"])
        b["o"].color = (*b["c"], 0.9 * b["k"] * tw * glow_in)

    # ambient dust: fixed in the world, drifting slowly in toward the planet (swirl), fading at both ends
    for m_ in S["dust"]:
        L = m_["L"]
        rmin, rmax = 1.25 * rr + 0.2 * L, 3.2 * L + 1.3 * rr
        u = (m_["u0"] - m_["v"] * t) % 1.0
        r_ = lerp(rmin, rmax, u)
        th = m_["th"] + 0.25 * (1 - u) + 0.02 * t
        ce = math.cos(m_["el"])
        m_["o"].location = (r_ * ce * math.cos(th), r_ * ce * math.sin(th), r_ * math.sin(m_["el"]))
        m_["o"].scale = (m_["r"],) * 3
        fade = ease(u / 0.15) * ease((1 - u) / 0.2)
        m_["o"].color = (1.0, 0.80, 0.56, 2.0 * fade * (0.45 + 0.55 * (0.5 + 0.5 * math.sin(1.3 * t + m_["ph"]))))

    # puffs: one per growth, the dust falls in over one beat and lands on the beat
    act = {}
    for j, tl in enumerate(TL.T_LAND):
        if tl - TL.PUFF <= t < tl + 0.05:
            act[j % 2] = (j, tl)
    for k, pm in enumerate(S["puff"]):
        g = k // 30
        if g not in act:
            pm["o"].hide_render = True
            continue
        j, tl = act[g]
        p = clamp((t - (tl - TL.PUFF + pm["dl"] * 0.5)) / (TL.PUFF - pm["dl"] * 0.5))
        r0 = pm["r0"] * R[j]
        r_ = lerp(r0, R[j] * 0.98, p ** 1.7)
        ang = pm["sw"] * 0.9 * (1 - p) ** 1.5
        dx, dy, dz = pm["d"]
        ca, sa = math.cos(ang), math.sin(ang)
        x, y = dx * ca - dy * sa, dx * sa + dy * ca
        pm["o"].hide_render = p >= 1 or p <= 0
        pm["o"].location = (x * r_, y * r_, dz * r_)
        pm["o"].scale = (0.045 * R[j] * pm["s"],) * 3
        pm["o"].color = (1.0, 0.70, 0.42, 5.0 * ease(p / 0.3))

    # flashes behind the planets (landing, pop, resolve) and spark rings at the limb
    bursts = []
    for j, tl in enumerate(TL.T_LAND):
        bursts.append((tl, NST - 1, 0.0, R[j + 1], 1.0))
    for i, t0 in enumerate(TL.T_POP):
        bursts.append((t0, i, XS[i], R[i], 0.8))
    for i in range(NST):
        bursts.append((TL.T_RES + 0.045 * i, i, XS[i], R[i], 0.6))
    for i, fo in enumerate(S["flash"]):
        amp = 0.0
        for tb, bi, x, rad, k in bursts:
            if bi == i and 0 <= t - tb < 0.8:
                amp = max(amp, k * math.exp(-(t - tb) / 0.22))
        fo.hide_render = amp < 0.01 or st[i] is None
        if fo.hide_render:
            continue
        rad = st[i]["r"]
        pos = Vector((st[i]["x"], 0.0, 0.0)) + view * (1.3 * rad)
        fo.location = pos
        fo.scale = (2.0 * rad,) * 3
        fo.color = (1.0, 0.70, 0.42, 1.4 * amp)
    act_b = [b for b in bursts if 0 <= t - b[0] < 0.55 and b[4] >= 0.8][:2]
    for k, sp in enumerate(S["spark"]):
        bi = k // 16
        if bi < len(act_b):
            tb, i, x, rad, _ = act_b[bi]
            u = (t - tb) / 0.55
            rr_ = rad * (1.0 + 0.45 * ease_out(u) * sp["s"])
            ctr = Vector((x, 0.0, 0.0))
            pos = ctr + (right * math.cos(sp["a"]) + up * math.sin(sp["a"])) * rr_ - view * (0.2 * rad)
            sp["o"].hide_render = False
            sp["o"].location = pos
            s_ = 0.55 * sp["r"] * rad * (1 - u) ** 0.7
            sp["o"].scale = (s_,) * 3
            sp["o"].color = (1.0, 0.76, 0.46, 16.0 * (1 - u) ** 1.5)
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
        cy.samples = 128
    else:
        sc.render.resolution_x, sc.render.resolution_y = 640, 360
        cy.samples = 16
    sc.render.resolution_percentage = 100
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.02
    cy.max_bounces = 6
    cy.diffuse_bounces = 2
    cy.glossy_bounces = 2
    cy.transmission_bounces = 2
    cy.transparent_max_bounces = 12
    cy.volume_bounces = 0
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
