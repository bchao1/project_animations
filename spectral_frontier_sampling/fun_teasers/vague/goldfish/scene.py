"""Goldfish teaser: Blender (bpy 4.5) scene + per-frame animation + render. No text on screen.

  LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib /home/bchao/bulk/envs/bpy45/bin/python scene.py \
      --mode preview|final --times 0,6.2,12 | --frames 0:1230 [--stride 2] [--out DIR] [--device CPU|GPU] [--res WxH]
Frames go to DIR/f_0000.png (stills: DIR/still_<mode>_<t>.png).

World: x along the sill (small bowl at x = 0, bigger bowls to the right), y into the room toward the window (+y),
z up. The sill top is z = 0. Bowl i has sphere radius RB[i]. Its area follows the latent side of OURS[58].
"""
import argparse
import math
import os
import random
import sys

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import timeline as TL  # noqa: E402

TEX = os.path.join(HERE, "data", "tex")
RB = TL.RB
NB = len(RB)
LENS = 50.0
TANH = 18.0 / LENS
TANV = TANH * 9 / 16

# bowl shape in units of its radius (inner glass sphere radius 1)
ZC = 0.84            # sphere centre height
ZBOT = 0.04          # inner bottom
ZTOP = ZC + 0.80     # lip height (opening radius 0.6)
TG = 0.035           # glass thickness
ZW = ZC + 0.45       # water level
FILL = 0.78          # fish length / bowl diameter when it bumps


def gap(i):
    return 0.18 + 0.10 * RB[i]


def bowl_x():
    X = [0.0]
    for i in range(1, NB):
        X.append(X[-1] + RB[i - 1] * (1 + TG) + gap(i) + RB[i] * (1 + TG))
    return X


XB = bowl_x()
XC = 0.5 * (XB[0] - RB[0] + XB[-1] + RB[-1])
WROW = XB[-1] + RB[-1] - (XB[0] - RB[0])
SUN_DIR = np.array([0.42, -0.80, -0.62])
SUN_DIR = SUN_DIR / np.linalg.norm(SUN_DIR)
SH = SUN_DIR[:2] / np.linalg.norm(SUN_DIR[:2])            # shadow direction on the sill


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


def lag(tau, T=0.22):
    """smooth critically damped step response (0 at tau <= 0, -> 1)."""
    if tau <= 0:
        return 0.0
    return 1 - (1 + tau / T) * math.exp(-tau / T)


def node(nt, kind, **kw):
    n = nt.nodes.new(kind)
    for k, v in kw.items():
        setattr(n, k, v)
    return n


def sock(n, name, typ=None, out=False):
    for s in (n.outputs if out else n.inputs):
        if s.name == name and (typ is None or s.type == typ):
            return s
    raise KeyError(name)


def mix_rgb(nt, fac, a, b):
    m = node(nt, "ShaderNodeMix", data_type="RGBA")
    if isinstance(fac, (int, float)):
        sock(m, "Factor", "VALUE").default_value = fac
    else:
        nt.links.new(fac, sock(m, "Factor", "VALUE"))
    for nm, x in (("A", a), ("B", b)):
        if isinstance(x, tuple):
            sock(m, nm, "RGBA").default_value = x
        else:
            nt.links.new(x, sock(m, nm, "RGBA"))
    return sock(m, "Result", "RGBA", out=True)


def value(nt, name, v=0.0):
    n = node(nt, "ShaderNodeValue")
    n.name = name
    n.outputs[0].default_value = v
    return n.outputs[0]


IMG = {}


def img(name, colorspace="sRGB"):
    if name not in IMG:
        IMG[name] = bpy.data.images.load(os.path.join(TEX, name), check_existing=True)
        IMG[name].colorspace_settings.name = colorspace
    return IMG[name]


def teximg(nt, name, colorspace="sRGB", ext="REPEAT"):
    t = node(nt, "ShaderNodeTexImage")
    t.image = img(name, colorspace)
    t.interpolation = "Cubic"
    t.extension = ext
    return t


# ------------------------------------------------------------------ meshes
def revolve(name, prof, nseg=128):
    """surface of revolution of the (r, z) list prof; r = 0 entries are poles. Returns (mesh, row start indices)."""
    verts, rows = [], []
    for r, z in prof:
        if r <= 1e-9:
            rows.append((len(verts), 1))
            verts.append((0.0, 0.0, z))
        else:
            rows.append((len(verts), nseg))
            for s in range(nseg):
                a = 2 * math.pi * s / nseg
                verts.append((r * math.cos(a), r * math.sin(a), z))
    faces = []
    for (a0, na), (b0, nb_) in zip(rows, rows[1:]):
        if na == 1 and nb_ == 1:
            continue
        if na == 1:
            faces += [(a0, b0 + (s + 1) % nb_, b0 + s) for s in range(nb_)]
        elif nb_ == 1:
            faces += [(a0 + s, a0 + (s + 1) % na, b0) for s in range(na)]
        else:
            faces += [(a0 + s, a0 + (s + 1) % na, b0 + (s + 1) % nb_, b0 + s) for s in range(na)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return me, rows


def arc(r0, cz, a0, a1, n):
    """points on a circle radius r0 centred at (0, cz) from angle a0 to a1 (angle from +z, r = r0 sin a)."""
    return [(r0 * math.sin(a0 + (a1 - a0) * k / n), cz + r0 * math.cos(a0 + (a1 - a0) * k / n)) for k in range(n + 1)]


def bowl_profile():
    ai = math.acos((ZBOT - ZC) / 1.0)          # angle (from +z) of the inner bottom edge
    at = math.acos((ZTOP - ZC) / 1.0)
    ro = 1.0 + TG
    zob = ZBOT - TG
    aob = math.acos((zob - ZC) / ro)
    aot = math.acos((ZTOP - ZC) / ro)
    p = [(0.0, ZBOT)] + [(0.6 * k / 6, ZBOT) for k in range(1, 6)]
    p += arc(1.0, ZC, ai, at, 70)
    ri, rt = math.sin(at), ro * math.sin(aot)
    cr, rr = 0.5 * (ri + rt), 0.5 * (rt - ri) * 1.25
    for k in range(1, 12):                      # rounded lip, a bit thicker than the wall
        a = math.pi - math.pi * k / 12
        p.append((cr + rr * math.cos(a), ZTOP + 0.8 * rr * math.sin(a)))
    p += arc(ro, ZC, aot, aob, 70)
    rb = ro * math.sin(aob)
    p += [(rb * (1 - k / 6), zob) for k in range(1, 6)] + [(0.0, zob)]
    return p


NWR = 14          # rings in the water top disc (plus the rim)


def water_profile():
    rw = 1.0 - 0.004
    zb = ZBOT + 0.004
    ab = math.acos((zb - ZC) / rw)
    aw = math.acos((ZW - ZC) / rw)
    p = [(0.0, zb)] + [(rw * math.sin(ab) * k / 6, zb) for k in range(1, 6)]
    p += arc(rw, ZC, ab, aw, 60)                 # ends with the rim at the water level
    rr = rw * math.sin(aw)
    p += [(rr * (1 - k / NWR), ZW) for k in range(1, NWR)] + [(0.0, ZW)]
    return p, rr


def grid_mesh(name, nr, nc, cyclic=False, flip_v=False):
    """quad grid, vertex index = r * nc + c; loop UVs u = c / (nc or nc - 1), v = r / (nr - 1)."""
    verts = [(c * 0.01, r * 0.01, 0.0) for r in range(nr) for c in range(nc)]
    faces, uvs = [], []
    ncf = nc if cyclic else nc - 1
    du = nc if cyclic else nc - 1
    for r in range(nr - 1):
        for c in range(ncf):
            c2 = (c + 1) % nc
            faces.append((r * nc + c, r * nc + c2, (r + 1) * nc + c2, (r + 1) * nc + c))
            for rr, cc in ((r, c), (r, c + 1), (r + 1, c + 1), (r + 1, c)):
                v = rr / (nr - 1)
                uvs.append((cc / du, 1 - v if flip_v else v))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    uvl = me.uv_layers.new(name="UVMap")
    uvl.data.foreach_set("uv", np.asarray(uvs, np.float32).ravel())
    for p in me.polygons:
        p.use_smooth = True
    me.update()
    return me


def set_verts(me, V):
    me.vertices.foreach_set("co", np.asarray(V, np.float32).ravel())
    me.update()


# ------------------------------------------------------------------ fish geometry (local: nose +x, up +z, length ~1)
NBR, NBC = 44, 48                 # body rows (nose -> tail), columns (around)
SB = 0.5 - 0.5 * np.cos(np.pi * np.arange(NBR) / (NBR - 1))      # s per row, dense at both ends
PHI = 2 * np.pi * np.arange(NBC) / NBC                            # 0 = back, pi = belly
XNOSE, XLEN = 0.52, 1.04


def body_prof(s, fins):
    """half-size factor along the body; blob = egg, then a goldfish with a narrow tail stem."""
    s = np.asarray(s, float)
    head = np.sqrt(np.clip(1 - ((0.40 - s) / 0.40) ** 2, 0, 1))
    fish = np.where(s < 0.40, head, 1 - 0.80 * ((s - 0.40) / 0.60) ** 1.4)
    blob = np.sqrt(np.clip(1 - (2 * s - 1) ** 2, 0, 1)) * (1 - 0.15 * s)
    p = blob * (1 - fins) + fish * fins
    end = np.clip((s - 0.965) / 0.035, 0, 1)
    p = p * (1 - 0.92 * end ** 1.5)
    nose = np.clip(s / 0.03, 0, 1)
    return np.maximum(p, 0.004) * (0.2 + 0.8 * nose ** 0.5) if False else np.maximum(p, 0.004)


def body_point(s, phi, fins):
    p = body_prof(s, fins)
    x = XNOSE - XLEN * np.asarray(s, float)
    ry, rzu, rzd = 0.25 * p, 0.34 * p, 0.31 * p
    c = np.cos(phi)
    z = 0.025 * np.sin(np.pi * np.asarray(s, float)) + np.where(c > 0, rzu, rzd) * c
    y = ry * np.sin(phi)
    return x, y, z


def body_verts(fins):
    S, P = np.meshgrid(SB, PHI, indexing="ij")
    x, y, z = body_point(S, P, fins)
    return np.stack([x, y, z], -1).reshape(-1, 3)


def top_z(s, fins):
    return body_point(s, 0.0, fins)[2]


def bot_z(s, fins):
    return body_point(s, np.pi, fins)[2]


def fin_grid(base, dirs, h, nr, flutter=None):
    """base (nc, 3) attachment points, dirs (nc, 3) unit directions, h (nc,) lengths -> (nr*nc, 3) rows base -> tip."""
    w = np.linspace(0, 1, nr)[:, None, None]
    V = base[None] + w * dirs[None] * h[None, :, None]
    if flutter is not None:
        V = V + flutter(w)
    return V.reshape(-1, 3)


NTR, NTC = 24, 41
NDR, NDC = 12, 30
NAR, NAC = 10, 16
NPR, NPC = 10, 12


def tail_verts(Lt, spread, fork, flow, t, swim):
    """fan tail at the tail stem. Lt length, spread half angle, fork notch depth, flow (0..1) = long flowing look."""
    th = np.linspace(-spread, spread, NTC)
    a = np.abs(th) / spread
    ell = 1 - fork * 0.42 * (1 - a ** 0.8)
    ell = ell * (1 + 0.035 * flow * np.sin(th * 16))
    r = np.linspace(0, 1, NTR)[:, None]
    xb = XNOSE - XLEN * 0.955
    zb = 0.025 * math.sin(math.pi * 0.955)
    x = xb - 0.02 - r * ell[None] * Lt * np.cos(th)[None]
    z = zb + 0.075 * (th / spread)[None] * (1 - r) + r * ell[None] * Lt * np.sin(th)[None] * (1 + 0.25 * flow * r)
    z = z - 0.18 * flow * Lt * r ** 2                      # the long tail droops a little
    ph = 2 * math.pi * swim
    y = (0.10 + 0.18 * flow) * Lt * r ** 1.6 * np.sin(ph - (2.2 + 3.5 * flow) * r) \
        + 0.03 * flow * Lt * r ** 2 * np.sin(5 * t + 9 * r + th[None] * 3)
    y = y * np.ones_like(z)
    return np.stack([x, y, z], -1).reshape(-1, 3)


def dorsal_verts(fins, t):
    q = np.linspace(0, 1, NDC)
    s = 0.30 + 0.40 * q
    x = XNOSE - XLEN * s
    zb = top_z(s, fins) - 0.02
    base = np.stack([x, 0 * x, zb], -1)
    h = 0.26 * fins * np.sin(np.pi * np.clip(q, 0, 1) ** 0.75) ** 0.8 + 1e-4
    d = np.stack([-0.45 + 0 * q, 0 * q, 1 + 0 * q], -1)
    d /= np.linalg.norm(d, axis=1, keepdims=True)

    def fl(w):
        return np.stack([0 * w + 0 * q[None, :, None], 0.035 * w * np.sin(4 * t - 6 * q)[None, :, None], 0 * w], -1)[..., 0, :] \
            if False else np.concatenate([0 * w * np.ones((1, NDC, 1)), 0.035 * w * np.sin(4 * t - 6 * q)[None, :, None],
                                          0 * w * np.ones((1, NDC, 1))], -1)
    return fin_grid(base, d, h, NDR, fl)


def under_fin(fins, s0, s1, side, splay, hmax, t, nr, nc, phase):
    q = np.linspace(0, 1, nc)
    s = s0 + (s1 - s0) * q
    x = XNOSE - XLEN * s
    ang = math.pi - side * splay
    bx, by, bz = body_point(s, ang, fins)
    base = np.stack([bx, by * 0.85, bz + 0.02], -1)
    h = hmax * fins * np.sin(np.pi * q ** 0.8) ** 0.7 + 1e-4
    d = np.stack([-0.5 + 0 * q, side * math.sin(splay) + 0 * q, -math.cos(splay) + 0 * q], -1)
    d /= np.linalg.norm(d, axis=1, keepdims=True)

    def fl(w):
        return np.concatenate([0 * w * np.ones((1, nc, 1)), 0.03 * w * np.sin(5 * t - 5 * q + phase)[None, :, None],
                               0 * w * np.ones((1, nc, 1))], -1)
    return fin_grid(base, d, h, nr, fl)


def pect_verts(fins, side, t):
    q = np.linspace(0, 1, NPC)
    s = 0.31 + 0.07 * q
    ang = math.pi - side * 1.05
    bx, by, bz = body_point(s, ang, fins)
    base = np.stack([bx, by * 0.92, bz], -1)
    flap = 0.45 * math.sin(2 * math.pi * 1.6 * t + (0 if side > 0 else 1.3))
    dy = side * (0.75 + 0.25 * math.cos(flap))
    d = np.stack([-0.85 + 0 * q, dy + 0 * q, -0.45 + 0.35 * math.sin(flap) + 0 * q], -1)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    h = 0.20 * fins * np.sin(np.pi * (0.15 + 0.85 * q)) ** 0.6 + 1e-4
    return fin_grid(base, d, h, NPR)


def bend_apply(V, B):
    """swim bend: sideways offset grows behind x = 0.15 (quadratic)."""
    x = V[:, 0]
    V = V.copy()
    V[:, 1] += B * np.clip(0.15 - x, 0, None) ** 2
    return V


# ------------------------------------------------------------------ materials
def mat_glass(name, ior, tint, shadow):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    out = nt.nodes["Material Output"]
    g = node(nt, "ShaderNodeBsdfGlass")
    g.inputs["Color"].default_value = (*tint, 1)
    g.inputs["Roughness"].default_value = 0.0
    g.inputs["IOR"].default_value = ior
    tr = node(nt, "ShaderNodeBsdfTransparent")
    tr.inputs["Color"].default_value = (*shadow, 1)
    lp = node(nt, "ShaderNodeLightPath")
    mx = node(nt, "ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mx.inputs[0])
    nt.links.new(g.outputs[0], mx.inputs[1])
    nt.links.new(tr.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], out.inputs["Surface"])
    return m


def mat_body():
    m = bpy.data.materials.new("fishbody")
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    rays, scales, shim, tm = value(nt, "rays"), value(nt, "scales"), value(nt, "shim"), value(nt, "time")
    tb, ts = teximg(nt, "body_base.png"), teximg(nt, "body_scales.png")
    tbump = teximg(nt, "body_bump.png", "Non-Color")
    c0 = mix_rgb(nt, rays, (0.93, 0.30, 0.035, 1), tb.outputs["Color"])
    c1 = mix_rgb(nt, scales, c0, ts.outputs["Color"])
    nt.links.new(c1, p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.36
    p.inputs["Coat Weight"].default_value = 0.55
    p.inputs["Coat Roughness"].default_value = 0.08
    p.inputs["Subsurface Weight"].default_value = 0.18
    p.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.15)
    p.inputs["Subsurface Scale"].default_value = 0.04
    # scales: bump and iridescent thin film, scaled by the detail values
    bmp = node(nt, "ShaderNodeBump")
    bmp.inputs["Distance"].default_value = 0.006
    ms = node(nt, "ShaderNodeMath", operation="MULTIPLY")
    ms.inputs[1].default_value = 0.6
    nt.links.new(scales, ms.inputs[0])
    nt.links.new(ms.outputs[0], bmp.inputs["Strength"])
    nt.links.new(tbump.outputs["Color"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], p.inputs["Normal"])
    mf = node(nt, "ShaderNodeMath", operation="MULTIPLY")
    mf.inputs[1].default_value = 420.0
    nt.links.new(shim, mf.inputs[0])
    nt.links.new(mf.outputs[0], p.inputs["Thin Film Thickness"])
    p.inputs["Thin Film IOR"].default_value = 1.45
    # shimmer: a glint band that sweeps along the scales (object x minus time)
    tc = node(nt, "ShaderNodeTexCoord")
    sx = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sx.inputs[0])
    a = node(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
    a.inputs[1].default_value = 9.0
    nt.links.new(sx.outputs["X"], a.inputs[0])
    nt.links.new(tm, a.inputs[2])
    sn = node(nt, "ShaderNodeMath", operation="SINE")
    nt.links.new(a.outputs[0], sn.inputs[0])
    mx = node(nt, "ShaderNodeMath", operation="MAXIMUM")
    mx.inputs[1].default_value = 0.0
    nt.links.new(sn.outputs[0], mx.inputs[0])
    pw = node(nt, "ShaderNodeMath", operation="POWER")
    pw.inputs[1].default_value = 14.0
    nt.links.new(mx.outputs[0], pw.inputs[0])
    hb = node(nt, "ShaderNodeMath", operation="SUBTRACT")
    nt.links.new(tbump.outputs["Color"], hb.inputs[0])
    hb.inputs[1].default_value = 0.55
    hbm = node(nt, "ShaderNodeMath", operation="MULTIPLY", use_clamp=True)
    hbm.inputs[1].default_value = 4.0
    nt.links.new(hb.outputs[0], hbm.inputs[0])
    e1 = node(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(pw.outputs[0], e1.inputs[0])
    nt.links.new(hbm.outputs[0], e1.inputs[1])
    e2 = node(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(e1.outputs[0], e2.inputs[0])
    nt.links.new(shim, e2.inputs[1])
    e3 = node(nt, "ShaderNodeMath", operation="MULTIPLY")
    e3.inputs[1].default_value = 2.2
    nt.links.new(e2.outputs[0], e3.inputs[0])
    p.inputs["Emission Color"].default_value = (1.0, 0.78, 0.42, 1)
    nt.links.new(e3.outputs[0], p.inputs["Emission Strength"])
    return m


def mat_fin():
    m = bpy.data.materials.new("fin")
    m.use_nodes = True
    nt = m.node_tree
    out = nt.nodes["Material Output"]
    p = nt.nodes["Principled BSDF"]
    rays, shim = value(nt, "rays"), value(nt, "shim")
    tp, tr = teximg(nt, "fin_plain.png", ext="EXTEND"), teximg(nt, "fin_rays.png", ext="EXTEND")
    c = mix_rgb(nt, rays, tp.outputs["Color"], tr.outputs["Color"])
    am = node(nt, "ShaderNodeMix", data_type="FLOAT")
    nt.links.new(rays, sock(am, "Factor", "VALUE"))
    nt.links.new(tp.outputs["Alpha"], sock(am, "A", "VALUE"))
    nt.links.new(tr.outputs["Alpha"], sock(am, "B", "VALUE"))
    nt.links.new(c, p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.32
    p.inputs["Coat Weight"].default_value = 0.3
    mf = node(nt, "ShaderNodeMath", operation="MULTIPLY")
    mf.inputs[1].default_value = 380.0
    nt.links.new(shim, mf.inputs[0])
    nt.links.new(mf.outputs[0], p.inputs["Thin Film Thickness"])
    p.inputs["Thin Film IOR"].default_value = 1.4
    tl = node(nt, "ShaderNodeBsdfTranslucent")
    nt.links.new(c, tl.inputs["Color"])
    m1 = node(nt, "ShaderNodeMixShader")
    m1.inputs[0].default_value = 0.4
    nt.links.new(p.outputs[0], m1.inputs[1])
    nt.links.new(tl.outputs[0], m1.inputs[2])
    tp_ = node(nt, "ShaderNodeBsdfTransparent")
    m2 = node(nt, "ShaderNodeMixShader")
    nt.links.new(sock(am, "Result", "VALUE", out=True), m2.inputs[0])
    nt.links.new(tp_.outputs[0], m2.inputs[1])
    nt.links.new(m1.outputs[0], m2.inputs[2])
    nt.links.new(m2.outputs[0], out.inputs["Surface"])
    return m


def mat_plain(name, rgb, rough, coat=0.0, emit=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*rgb, 1)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Coat Weight"].default_value = coat
    p.inputs["Coat Roughness"].default_value = 0.03
    if emit:
        p.inputs["Emission Color"].default_value = (*emit[0], 1)
        p.inputs["Emission Strength"].default_value = emit[1]
    return m


def mat_glow(name, edge0, edge1, gauss=False):
    """additive soft disc on a 2x2 plane: emission = obj colour rgb * obj alpha * falloff(radius) (from the dolls)."""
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


def mat_caustic():
    """light pattern on the sill under each bowl: animated Voronoi edges in a soft ellipse, plus a hot focus.
    Strength = object alpha, so each decal can twinkle."""
    m = bpy.data.materials.new("caustic")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    out = nt.nodes["Material Output"]
    tm = value(nt, "time")
    tc = node(nt, "ShaderNodeTexCoord")
    lines = []
    for sc_, sp, wd in ((3.2, 0.35, 0.07), (6.5, 0.55, 0.05)):
        v = node(nt, "ShaderNodeTexVoronoi", voronoi_dimensions="4D", feature="DISTANCE_TO_EDGE")
        v.inputs["Scale"].default_value = sc_
        nt.links.new(tc.outputs["Object"], v.inputs["Vector"])
        mw = node(nt, "ShaderNodeMath", operation="MULTIPLY")
        mw.inputs[1].default_value = sp
        nt.links.new(tm, mw.inputs[0])
        nt.links.new(mw.outputs[0], v.inputs["W"])
        mr = node(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        mr.inputs["From Min"].default_value = 0.0
        mr.inputs["From Max"].default_value = wd
        mr.inputs["To Min"].default_value = 1.0
        mr.inputs["To Max"].default_value = 0.0
        nt.links.new(v.outputs["Distance"], mr.inputs["Value"])
        lines.append(mr.outputs["Result"])
    mx = node(nt, "ShaderNodeMath", operation="MAXIMUM")
    nt.links.new(lines[0], mx.inputs[0])
    m2 = node(nt, "ShaderNodeMath", operation="MULTIPLY")
    m2.inputs[1].default_value = 0.7
    nt.links.new(lines[1], m2.inputs[0])
    nt.links.new(m2.outputs[0], mx.inputs[1])
    ln = node(nt, "ShaderNodeVectorMath", operation="LENGTH")
    nt.links.new(tc.outputs["Object"], ln.inputs[0])
    mask = node(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHERSTEP")
    mask.inputs["From Min"].default_value = 0.25
    mask.inputs["From Max"].default_value = 1.0
    mask.inputs["To Min"].default_value = 1.0
    mask.inputs["To Max"].default_value = 0.0
    nt.links.new(ln.outputs["Value"], mask.inputs["Value"])
    hot = node(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHERSTEP")
    hot.inputs["From Min"].default_value = 0.0
    hot.inputs["From Max"].default_value = 0.35
    hot.inputs["To Min"].default_value = 1.0
    hot.inputs["To Max"].default_value = 0.0
    nt.links.new(ln.outputs["Value"], hot.inputs["Value"])
    a = node(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")     # lines * 1.4 + 0.25
    a.inputs[1].default_value = 1.4
    a.inputs[2].default_value = 0.25
    nt.links.new(mx.outputs[0], a.inputs[0])
    b = node(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(a.outputs[0], b.inputs[0])
    nt.links.new(mask.outputs["Result"], b.inputs[1])
    c = node(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")      # hot * 1.6 + b
    c.inputs[1].default_value = 1.6
    nt.links.new(hot.outputs["Result"], c.inputs[0])
    nt.links.new(b.outputs[0], c.inputs[2])
    oi = node(nt, "ShaderNodeObjectInfo")
    d = node(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(c.outputs[0], d.inputs[0])
    nt.links.new(oi.outputs["Alpha"], d.inputs[1])
    em = node(nt, "ShaderNodeEmission")
    em.inputs["Color"].default_value = (1.0, 0.86, 0.55, 1)
    nt.links.new(d.outputs[0], em.inputs["Strength"])
    tr = node(nt, "ShaderNodeBsdfTransparent")
    add = node(nt, "ShaderNodeAddShader")
    nt.links.new(tr.outputs[0], add.inputs[0])
    nt.links.new(em.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], out.inputs["Surface"])
    return m


def mat_sill():
    m = bpy.data.materials.new("sill")
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (0.80, 0.76, 0.69, 1)
    p.inputs["Roughness"].default_value = 0.42
    p.inputs["Coat Weight"].default_value = 0.25
    p.inputs["Coat Roughness"].default_value = 0.15
    w = node(nt, "ShaderNodeTexWave")
    w.inputs["Scale"].default_value = 0.35
    w.inputs["Distortion"].default_value = 6.0
    w.inputs["Detail"].default_value = 4.0
    bmp = node(nt, "ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.08
    bmp.inputs["Distance"].default_value = 0.01
    nt.links.new(w.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], p.inputs["Normal"])
    return m


def mat_garden():
    m = bpy.data.materials.new("garden")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    t = teximg(nt, "garden.png", ext="EXTEND")
    em = node(nt, "ShaderNodeEmission")
    em.inputs["Strength"].default_value = 2.2
    nt.links.new(t.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    return m


# ------------------------------------------------------------------ build
def link(o):
    bpy.context.scene.collection.objects.link(o)
    return o


def box(name, x0, x1, y0, y1, z0, z1, mat, bevel=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1)
    o = bpy.context.object
    o.name = name
    o.location = ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)
    o.scale = (x1 - x0, y1 - y0, z1 - z0)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel:
        b = o.modifiers.new("bev", "BEVEL")
        b.width = bevel
        b.segments = 4
    o.data.materials.append(mat)
    for p in o.data.polygons:
        p.use_smooth = bool(bevel)
    return o


def build():
    sc = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    rnd = random.Random(11)
    S = {}
    # --- sill, window frame, garden
    sill_m = mat_sill()
    frame_m = mat_plain("frame", (0.86, 0.84, 0.80), 0.35, coat=0.2)
    x0s, x1s = XB[0] - 9, XB[-1] + 12
    box("sill", x0s, x1s, -4.2, 3.0, -0.8, 0.0, sill_m, bevel=0.12)
    box("rail", x0s, x1s, 2.75, 3.35, 0.0, 0.45, frame_m, bevel=0.04)
    for k, xm in enumerate(np.arange(XB[0] - 6.5, x1s, 8.4)):
        box(f"mull{k}", xm - 0.18, xm + 0.18, 2.8, 3.3, 0.45, 40.0, frame_m, bevel=0.03)
    box("wall_l", x0s - 30, x0s, 2.8, 3.6, -2, 40, frame_m)
    bpy.ops.mesh.primitive_plane_add(size=1)
    g = bpy.context.object
    g.name = "garden"
    g.location = (XC, 60.0, 10.0)
    g.rotation_euler = (math.radians(90), 0, 0)
    g.scale = (230, 115, 1)
    g.data.materials.append(mat_garden())
    g.visible_shadow = False

    # --- bowls (glass shared), water per bowl, caustic decals
    glass_m = mat_glass("glass", 1.47, (0.985, 0.995, 1.0), (0.80, 0.84, 0.80))
    water_m = mat_glass("water", 1.333, (0.93, 0.985, 0.98), (0.86, 0.90, 0.86))
    me_glass, _ = revolve("bowl", bowl_profile(), 160)
    me_glass.materials.append(glass_m)
    wprof, rr = water_profile()
    caus_m = mat_caustic()
    bpy.ops.mesh.primitive_plane_add(size=2)
    plane = bpy.context.object.data
    bpy.data.objects.remove(bpy.context.object, do_unlink=True)
    caus_me = plane.copy()
    caus_me.materials.append(caus_m)
    bowls = []
    for i in range(NB):
        piv = link(bpy.data.objects.new(f"piv{i}", None))
        piv.location = (XB[i] + 0.6 * RB[i], 0, 0)
        gl = link(bpy.data.objects.new(f"glass{i}", me_glass))
        gl.parent = piv
        gl.location = (-0.6 * RB[i], 0, 0)
        gl.scale = (RB[i],) * 3
        me_w, rows = revolve(f"water{i}", wprof, 160)
        me_w.materials.append(water_m)
        w = link(bpy.data.objects.new(f"water{i}", me_w))
        w.parent = piv
        w.location = gl.location
        w.scale = gl.scale
        top0 = rows[-(NWR + 1)][0]                               # the rim ring and the top disc to the end
        rest = np.array([v.co[:] for v in me_w.vertices], np.float32)
        ca = link(bpy.data.objects.new(f"caus{i}", caus_me))
        off = 1.05 * RB[i]
        ca.location = (XB[i] + SH[0] * off, SH[1] * off, 0.003)
        ca.rotation_euler = (0, 0, math.atan2(SH[1], SH[0]))
        ca.scale = (1.25 * RB[i], 0.85 * RB[i], 1)
        ca.visible_shadow = False
        ca.color = (1, 1, 1, 1.0)
        bowls.append({"piv": piv, "glass": gl, "water": w, "me": me_w, "rest": rest, "top0": top0, "caus": ca})
    S["bowls"] = bowls
    S["caus_m"] = caus_m

    # --- fish
    root = link(bpy.data.objects.new("fish", None))
    body_m, fin_m = mat_body(), mat_fin()
    S["mats"] = [body_m, fin_m]
    parts = {}

    def part(name, me, mat):
        me.materials.append(mat)
        o = link(bpy.data.objects.new(name, me))
        o.parent = root
        parts[name] = o
        return o
    part("body", grid_mesh("body", NBR, NBC, cyclic=True, flip_v=True), body_m)
    part("tail", grid_mesh("tail", NTR, NTC), fin_m)
    part("dorsal", grid_mesh("dorsal", NDR, NDC), fin_m)
    for nm in ("anal", "pelv_l", "pelv_r"):
        part(nm, grid_mesh(nm, NAR, NAC), fin_m)
    for nm in ("pect_l", "pect_r"):
        part(nm, grid_mesh(nm, NPR, NPC), fin_m)
    white_m = mat_plain("eyewhite", (0.92, 0.90, 0.86), 0.25, coat=0.6)
    black_m = mat_plain("pupil", (0.01, 0.01, 0.012), 0.15, coat=1.0)
    hi_m = mat_plain("hi", (1, 1, 1), 0.5, emit=((1, 1, 1), 6.0))
    mouth_m = mat_plain("mouth", (0.45, 0.08, 0.06), 0.4, coat=0.5)

    def sphere(name, r, mat, seg=32):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=r, segments=seg, ring_count=seg // 2)
        o = bpy.context.object
        o.name = name
        for p in o.data.polygons:
            p.use_smooth = True
        o.data.materials.append(mat)
        o.parent = root
        parts[name] = o
        return o
    for side in ("l", "r"):
        sphere(f"eye_{side}", 0.085, white_m)
        sphere(f"pup_{side}", 0.056, black_m)
        sphere(f"hi_{side}", 0.016, hi_m, 12)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.028, minor_radius=0.012, major_segments=24, minor_segments=10)
    mo = bpy.context.object
    mo.name = "mouth"
    mo.data.materials.append(mouth_m)
    for p in mo.data.polygons:
        p.use_smooth = True
    mo.parent = root
    parts["mouth"] = mo
    S["root"], S["parts"] = root, parts

    # --- water drops (arc, splash) and bubbles
    drop_m = mat_glass("drop", 1.333, (0.97, 1.0, 1.0), (0.9, 0.95, 0.9))
    bub_m = mat_glass("bubble", 1.0 / 1.333, (1.0, 1.0, 1.0), (1, 1, 1))
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1, segments=20, ring_count=10)
    sph = bpy.context.object.data
    bpy.data.objects.remove(bpy.context.object, do_unlink=True)
    for p in sph.polygons:
        p.use_smooth = True
    d_me, b_me = sph.copy(), sph.copy()
    d_me.materials.append(drop_m)
    b_me.materials.append(bub_m)
    S["drops"] = [link(bpy.data.objects.new(f"drop{k}", d_me)) for k in range(30)]
    S["bubs"] = [link(bpy.data.objects.new(f"bub{k}", b_me)) for k in range(8)]
    S["drop_rnd"] = [(rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(0.6, 1.0), rnd.uniform(0.6, 1.2))
                     for _ in range(30)]

    # --- glints, bokeh, dust (camera-facing additive discs)
    disc_b = plane.copy()
    disc_b.materials.append(mat_glow("bokeh", 0.70, 1.0))
    disc_d = plane.copy()
    disc_d.materials.append(mat_glow("dust", 0.0, 1.0, gauss=True))
    glints = []
    for k in range(4):
        o = link(bpy.data.objects.new(f"glint{k}", disc_d))
        o.visible_shadow = False
        o.visible_diffuse = False
        glints.append(o)
    S["glints"] = glints
    bokeh = []
    for k in range(34):
        o = link(bpy.data.objects.new(f"bokeh{k}", disc_b))
        o.visible_shadow = False
        o.visible_diffuse = False
        bokeh.append({"o": o, "p": (rnd.uniform(XB[0] - 20, XB[-1] + 20), rnd.uniform(16, 40), rnd.uniform(1.0, 16.0)),
                      "r": rnd.uniform(0.35, 1.1), "ph": rnd.uniform(0, 6.28), "w": rnd.uniform(0.3, 1.0),
                      "c": rnd.choice([(1.0, 0.95, 0.75), (0.95, 1.0, 0.70), (1.0, 0.85, 0.55), (0.8, 1.0, 0.75)]),
                      "k": rnd.uniform(0.4, 1.0)})
    S["bokeh"] = bokeh
    dust = []
    for i in range(NB):
        for k in range(16):
            o = link(bpy.data.objects.new(f"dust{i}_{k}", disc_d))
            o.visible_shadow = False
            o.visible_diffuse = False
            R = RB[i]
            dust.append({"o": o, "R": R, "p": (XB[i] + rnd.uniform(-2.2, 2.2) * R, rnd.uniform(-1.6, 2.2) * R,
                                                rnd.uniform(0.2, 3.2) * R),
                         "r": rnd.uniform(0.008, 0.016) * R ** 0.7, "ph": rnd.uniform(0, 6.28),
                         "v": rnd.uniform(0.03, 0.08)})
    S["dust"] = dust

    # --- lights, camera, world
    sd = bpy.data.lights.new("sun", "SUN")
    sd.energy = 4.2
    sd.angle = math.radians(1.2)
    sd.color = (1.0, 0.86, 0.66)
    sun = link(bpy.data.objects.new("sun", sd))
    d = -SUN_DIR
    sun.rotation_euler = (math.acos(d[2]), 0, math.atan2(d[1], d[0]) + math.pi / 2)
    S["sun"] = sun
    fd = bpy.data.lights.new("fill", "AREA")
    fd.shape = "DISK"
    fd.color = (1.0, 0.90, 0.80)
    fill = link(bpy.data.objects.new("fill", fd))
    S["fill"] = fill
    kd = bpy.data.lights.new("kick", "AREA")
    kd.shape = "DISK"
    kd.color = (1.0, 0.75, 0.50)
    kick = link(bpy.data.objects.new("kick", kd))
    S["kick"] = kick
    cd = bpy.data.cameras.new("cam")
    cd.lens = LENS
    cd.sensor_width = 36
    cd.sensor_fit = "HORIZONTAL"
    cd.dof.use_dof = True
    cd.clip_start = 0.05
    cd.clip_end = 400
    cam = link(bpy.data.objects.new("cam", cd))
    sc.camera = cam
    aim = link(bpy.data.objects.new("aim", None))
    c = cam.constraints.new("TRACK_TO")
    c.target = aim
    c.track_axis = "TRACK_NEGATIVE_Z"
    c.up_axis = "UP_Y"
    for o in [b["o"] for b in bokeh] + [m["o"] for m in dust] + glints:
        cr = o.constraints.new("COPY_ROTATION")
        cr.target = cam
    S["cam"], S["aim"] = cam, aim
    w = sc.world or bpy.data.worlds.new("world")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.30, 0.25, 0.21, 1)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.55
    return S


# ------------------------------------------------------------------ animation
def fish_len_local(Lt):
    return XLEN + 0.95 * Lt + 0.02


def detail_params(t):
    d = TL.detail(t)
    fins = ease((d - 0.10) / 0.25)
    rays = ease((d - 0.30) / 0.30)
    scales = ease((d - 0.55) / 0.35)
    shim = ease((d - 0.65) / 0.30)
    Lt = 0.20 + 0.30 * fins + 0.32 * shim
    return dict(d=d, fins=fins, rays=rays, scales=scales, shim=shim, Lt=Lt, spread=0.55 + 0.25 * fins,
                fork=0.6 * fins, flow=shim)


def target_len(t):
    """total fish length (world) at time t: fills each bowl up to the first bump, then waits."""
    L0 = 0.50 * 2 * RB[0]
    if t < TL.T_LAND[0]:
        return lerp(L0, FILL * 2 * RB[0], ease((t - 0.2) / (TL.T_BUMP[0][0] - 0.2)))
    j = TL.bowl_at(t)                        # in bowl j (1..7)
    a = FILL * 2 * RB[j - 1]
    if j < NB - 1:
        b = FILL * 2 * RB[j]
        t0 = TL.T_LAND[j - 1] + 0.1
        t1 = TL.T_BUMP[j][0] - (0.05 if len(TL.T_BUMP[j]) == 1 else 0.0)
        return lerp(a, b, ease((t - t0) / max(0.1, t1 - t0)))
    return lerp(a, 0.70 * 2 * RB[-1], ease((t - TL.T_LAND[-1] - 0.25) / 1.5))


def bowl_wobble(i, t):
    """tilt angle (rad, about the right foot) after the fish bumps the glass."""
    if i >= len(TL.T_BUMP):
        return 0.0
    a = 0.0
    for tb in TL.T_BUMP[i]:
        u = t - tb
        if 0 <= u < 1.2:
            a += math.radians(2.6) / (1 + 0.6 * i) * math.exp(-u / 0.18) * max(0.0, math.sin(2 * math.pi * u / 0.32))
    return a


def hop_curve(j):
    """cubic bezier control points (x, z) of hop j from bowl j to bowl j + 1."""
    R0_, R1_ = RB[j], RB[j + 1]
    L0 = FILL * 2 * R0_
    p0 = (XB[j] + R0_ * 0.9 - 0.5 * L0, ZC * R0_)
    top = max(ZTOP * R0_, ZTOP * R1_) + 0.55 * R1_ + 0.25
    p1 = (XB[j] + 0.25 * R0_, top + 0.2 * R1_)
    p2 = (XB[j + 1] - 0.45 * R1_, top + 0.2 * R1_)
    p3 = (XB[j + 1] - 0.15 * R1_, ZC * R1_ * 0.95)
    return p0, p1, p2, p3


def bez(P, u):
    u = clamp(u)
    a = [(1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u ** 2 * (1 - u), u ** 3]
    x = sum(w * p[0] for w, p in zip(a, P))
    z = sum(w * p[1] for w, p in zip(a, P))
    da = [-3 * (1 - u) ** 2, 3 * (1 - u) ** 2 - 6 * u * (1 - u), 6 * u * (1 - u) - 3 * u ** 2, 3 * u ** 2]
    dx = sum(w * p[0] for w, p in zip(da, P))
    dz = sum(w * p[1] for w, p in zip(da, P))
    return x, z, dx, dz


def flight_u(j, t):
    """bezier parameter of hop j at time t (slow out of the water, fast in the air)."""
    x = (t - TL.T_LEAP[j]) / TL.FLIGHT
    return clamp(x)


def crossings(j):
    """(u_exit, u_entry) where the hop curve crosses the water surfaces of bowl j and j + 1."""
    P = hop_curve(j)
    us = np.linspace(0, 1, 400)
    zs = np.array([bez(P, u)[1] for u in us])
    ue = us[np.argmax(zs > ZW * RB[j])]
    un = us[len(us) - 1 - np.argmax(zs[::-1] > ZW * RB[j + 1])]
    return float(ue), float(un)


CROSS = [crossings(j) for j in range(NB - 1)]


def fish_state(t):
    """world position, yaw, pitch, roll, total length, squash and swim phase."""
    L = target_len(t)
    swim = 1.4 * t
    for j in range(NB - 1):
        if TL.T_LEAP[j] <= t < TL.T_LAND[j] + 0.25:
            u = flight_u(j, t)
            P = hop_curve(j)
            x, z, dx, dz = bez(P, u)
            if t >= TL.T_LAND[j]:                      # glide on after the landing, nose levels out
                v = (t - TL.T_LAND[j]) / 0.25
                x, z, _, _ = bez(P, 1.0)
                x += 0.10 * RB[j + 1] * ease_out(v)
                pitch = math.atan2(dz, dx) * (1 - ease(v))
                return dict(x=x, y=0.0, z=z, yaw=-0.25, pitch=pitch, roll=0.0, L=L, sq=1.0, swim=swim * 1.6)
            pitch = math.atan2(dz, dx)
            return dict(x=x, y=0.0, z=z, yaw=-0.25 * (1 - math.sin(math.pi * u)), pitch=pitch,
                        roll=0.25 * math.sin(math.pi * u), L=L, sq=1.0 + 0.06 * math.sin(math.pi * u),
                        swim=swim * 2.2)
    i = TL.bowl_at(t)
    R = RB[i]
    nose_max = XB[i] + 0.93 * R                       # nose touches the glass here
    yaw = -0.30 + 0.10 * math.sin(0.7 * t + i)
    pitch = 0.06 * math.sin(1.1 * t + 0.5 * i)
    roll = 0.0
    z = ZC * R + 0.05 * R * math.sin(1.3 * t + i)
    half = 0.5 * L
    free = max(0.0, 0.93 * R - half * math.cos(yaw))   # room to swim forward/back
    xc = XB[i] - 0.1 * free + 0.35 * free * math.sin(0.9 * t + 1.7 * i)
    sq = 1.0
    bumps = TL.T_BUMP[i] if i < NB - 1 else []
    for tb in bumps:
        u = t - tb
        if -0.45 <= u < 0.40:
            touch = nose_max - half * math.cos(yaw) * 0.98
            if u < 0:
                k = ease((u + 0.45) / 0.45)
            else:
                k = 1 - ease_out(u / 0.40) * 0.7
            xc = lerp(xc, touch, k)
            if 0 <= u < 0.15:
                sq = 1 - 0.10 * math.sin(math.pi * u / 0.15)
    if i < NB - 1 and t >= bumps[-1] + 0.40:           # waiting for the leap (slow hops): stay near the glass
        xc = lerp(xc, nose_max - half * 1.05, 0.6)
    if i < NB - 1 and len(bumps) == 1 and t > bumps[0] - 0.45:
        pass
    # big bowl: happy turn and a flick at the end
    if i == NB - 1:
        u = (t - TL.T_TURN0) / (TL.T_TURN1 - TL.T_TURN0)
        if 0 < u < 1:
            yaw += 2 * math.pi * ease(u)
            z += 0.1 * R * math.sin(math.pi * u)
        xc = XB[i] - 0.05 * R + 0.15 * R * math.sin(0.6 * t)
        if TL.T_END - 0.1 <= t < TL.T_END + 0.6:
            v = (t - TL.T_END + 0.1) / 0.7
            roll = 0.0
            pitch += 0.35 * math.sin(math.pi * v) * (1 - v)
    return dict(x=xc, y=0.15 * R * math.sin(0.5 * t + i) - 0.05 * R, z=z, yaw=yaw, pitch=pitch, roll=roll,
                L=L, sq=sq, swim=swim)


def ripples(i, t):
    """list of (cx, cy, t0, amp) in bowl-local units (radius 1)."""
    out = []
    if i < NB - 1:
        for tb in TL.T_BUMP[i]:
            out.append((0.6, 0.0, tb, 0.012))
    if i >= 1:
        j = i - 1
        ue, un = CROSS[j]
        tt = TL.T_LEAP[j] + un * TL.FLIGHT
        x, z, _, _ = bez(hop_curve(j), un)
        out.append(((x - XB[i]) / RB[i], 0.0, tt, 0.05))
    if i < NB - 1:
        ue, un = CROSS[i]
        tt = TL.T_LEAP[i] + ue * TL.FLIGHT
        x, z, _, _ = bez(hop_curve(i), ue)
        out.append(((x - XB[i]) / RB[i], 0.0, tt, 0.04))
    out.append((0.0, 0.0, TL.T_WAVE[i], 0.025))
    if i == NB - 1:
        out.append((0.0, 0.0, TL.T_END, 0.02))
    return out


def water_update(b, i, t):
    rest = b["rest"]
    top0 = b["top0"]
    V = rest.copy()
    xy = V[top0:, :2]
    zz = np.zeros(len(xy), np.float32)
    act = False
    for cx, cy, t0, amp in ripples(i, t):
        u = t - t0
        if 0 <= u < 2.2:
            act = True
            dd = np.hypot(xy[:, 0] - cx, xy[:, 1] - cy)
            front = 1.4 * u
            env = np.exp(-((dd - front) / 0.35) ** 2) + 0.6 * np.exp(-(dd / 0.25) ** 2) * math.exp(-u / 0.15)
            zz += amp * math.exp(-u / 0.8) * np.sin(16 * (dd - front)) * env
    if not act and not b.get("dirty", True):
        return
    V[top0:, 2] += zz
    set_verts(b["me"], V)
    b["dirty"] = act


def apply_fish(S, t):
    P = detail_params(t)
    f = fish_state(t)
    Ll = fish_len_local(P["Lt"])
    k = f["L"] / Ll
    root = S["root"]
    # local centre of the fish (between nose and tail tip) goes to the state position
    cx_local = 0.5 * (XNOSE + (XNOSE - Ll))
    cy, sy = math.cos(f["yaw"]), math.sin(f["yaw"])
    cp = math.cos(f["pitch"])
    off = (cx_local * k * cy * cp, cx_local * k * sy * cp, cx_local * k * math.sin(f["pitch"]))
    root.location = (f["x"] - off[0], f["y"] - off[1], f["z"] - off[2])
    root.rotation_euler = (f["roll"], -f["pitch"], f["yaw"])
    sq = f["sq"]
    root.scale = (k * sq, k / sq ** 0.5, k / sq ** 0.5)
    swim = f["swim"]
    B = 0.55 * math.sin(2 * math.pi * swim)
    parts = S["parts"]
    fins = P["fins"]
    set_verts(parts["body"].data, bend_apply(body_verts(fins), B))
    set_verts(parts["tail"].data, bend_apply(tail_verts(P["Lt"], P["spread"], P["fork"], P["flow"], t, swim - 0.15), B))
    vis = fins > 0.02
    for nm in ("dorsal", "anal", "pelv_l", "pelv_r", "pect_l", "pect_r"):
        parts[nm].hide_render = not vis
    if vis:
        set_verts(parts["dorsal"].data, bend_apply(dorsal_verts(fins, t), B))
        set_verts(parts["anal"].data, bend_apply(under_fin(fins, 0.70, 0.86, 0, 0.0, 0.16, t, NAR, NAC, 1.0), B))
        set_verts(parts["pelv_l"].data, bend_apply(under_fin(fins, 0.48, 0.58, 1, 0.55, 0.14, t, NAR, NAC, 0.3), B))
        set_verts(parts["pelv_r"].data, bend_apply(under_fin(fins, 0.48, 0.58, -1, 0.55, 0.14, t, NAR, NAC, 2.1), B))
        set_verts(parts["pect_l"].data, pect_verts(fins, 1, t))
        set_verts(parts["pect_r"].data, pect_verts(fins, -1, t))
    # eyes: dot eyes (pupils only) for the blob, the whites grow with the fins
    se = 0.16
    for side, sgn in (("l", 1), ("r", -1)):
        phi = sgn * math.radians(62)
        ex, ey, ez = (float(v) for v in body_point(se, phi, fins))
        n = np.array([0.35, sgn * math.sin(abs(phi)), 0.55 * math.cos(phi)])
        n /= np.linalg.norm(n)
        c = np.array([ex, ey, ez]) - n * 0.025
        wsc = 0.55 + 0.45 * fins
        e = parts[f"eye_{side}"]
        e.location = tuple(c)
        e.scale = (wsc * fins ** 0.5 + 1e-3,) * 3
        e.hide_render = fins < 0.03
        psc = 0.75 + 0.25 * fins
        pc = c + n * (0.045 * fins + 0.03 * (1 - fins)) + np.array([0.012, 0, -0.008])
        parts[f"pup_{side}"].location = tuple(pc)
        parts[f"pup_{side}"].scale = (psc,) * 3
        parts[f"hi_{side}"].location = tuple(pc + n * 0.05 * psc + np.array([0.015, 0, 0.022]))
        parts[f"hi_{side}"].scale = (psc,) * 3
    mo = parts["mouth"]
    mo.location = (XNOSE - 0.012, 0, -0.03)
    mo.rotation_euler = (0, math.radians(90), 0)
    mo.scale = (fins + 1e-3,) * 3
    mo.hide_render = fins < 0.05
    for m in S["mats"]:
        nt = m.node_tree
        for nm in ("rays", "scales", "shim"):
            control = nt.nodes.get(nm)
            if control is not None:
                control.outputs[0].default_value = P[nm]
        if "time" in nt.nodes:
            nt.nodes["time"].outputs[0].default_value = -3.5 * t
    return f, P


def apply_drops(S, t):
    drops, bubs = S["drops"], S["bubs"]
    used = 0
    for j in range(NB - 1):
        u0 = (t - TL.T_LEAP[j]) / TL.FLIGHT
        if not (-0.1 < u0 < 1.9):
            continue
        P = hop_curve(j)
        ue, un = CROSS[j]
        R1 = RB[j + 1]
        # trail: drops follow the curve a little behind the fish
        for k in range(12):
            u = u0 - 0.045 * (k + 1)
            if ue + 0.02 < u < un - 0.01 and used < len(drops):
                x, z, dx, dz = bez(P, u)
                jx, jz, sz, _ = S["drop_rnd"][k]
                r = (0.045 - 0.0022 * k) * R1 * sz
                o = drops[used]
                o.hide_render = False
                o.location = (x + 0.04 * R1 * jx, 0.03 * R1 * jz, z + 0.05 * R1 * jz)
                o.scale = (r, r, r * 1.25)
                used += 1
        # splash at the entry
        te = TL.T_LEAP[j] + un * TL.FLIGHT
        v = t - te
        if 0 <= v < 0.5:
            xe, ze, _, _ = bez(P, un)
            for k in range(10):
                if used >= len(drops):
                    break
                jx, jy, sz, sp = S["drop_rnd"][12 + k]
                vx, vy, vz = 1.1 * jx * R1, 0.6 * jy * R1, (2.4 + 1.2 * sz) * R1 * sp
                x = xe + vx * v
                z = ZW * R1 + vz * v - 0.5 * 14 * R1 * v * v
                if z < ZW * R1 - 0.01:
                    continue
                o = drops[used]
                o.hide_render = False
                r = 0.035 * R1 * sz * (1 - 0.5 * v / 0.5)
                o.location = (x, vy * v, z)
                o.scale = (r,) * 3
                used += 1
    for o in drops[used:]:
        o.hide_render = True
    # bubbles: after each landing, and the final blub
    events = [(TL.T_LAND[j] + 0.1, j + 1) for j in range(NB - 1)] + [(TL.T_END, NB - 1)]
    nb = 0
    f = fish_state(t)
    for te, i in events:
        v = t - te
        if 0 <= v < 1.0:
            R = RB[i]
            for k in range(4):
                if nb >= len(bubs):
                    break
                vv = v - 0.07 * k
                if vv < 0:
                    continue
                o = bubs[nb]
                zc = ZC * R * 0.9 + vv * 1.1 * R + 0.03 * k
                if zc > ZW * R - 0.03 * R:
                    continue
                o.hide_render = False
                o.location = (XB[i] + (0.25 + 0.06 * math.sin(9 * vv + k)) * R, -0.1 * R, zc)
                o.scale = ((0.035 - 0.005 * k) * R,) * 3
                nb += 1
    for o in bubs[nb:]:
        o.hide_render = True


def cam_disp(t):
    """bowl centre x and radius the camera frames: follows each hop with a lag."""
    x, r = XB[0], RB[0]
    for j in range(NB - 1):
        w = lag(t - TL.T_LEAP[j] - 0.15, 0.20)
        x += (XB[j + 1] - XB[j]) * w
        r += (RB[j + 1] - RB[j]) * w
    return x, r


def camera_pose(t, f):
    """(target, distance, azimuth deg, elevation deg, fstop, focus point)."""
    def follow(tt):
        x, r = cam_disp(tt)
        vh = ZTOP * r / 0.50
        tgt = (x + 0.30 * r, 0.0, 0.78 * r)
        az = -13 + 4 * math.sin(0.25 * tt)
        if tt < 3.0:
            vh *= lerp(0.86, 1.0, ease(tt / 3.0))
        return tgt, vh / (2 * TANV), az, 7.0, 1.6 * r / 0.5
    if t < TL.T_PUSH0:
        tgt, d, az, el, fs = follow(t)
        # Lead into each jump, then settle back onto the bowl after the splash.
        hop = max(ease((t - start + 0.18) / 0.24) * ease((end + 0.26 - t) / 0.30)
                  for start, end in zip(TL.T_LEAP, TL.T_LAND))
        tgt = (lerp(tgt[0], f["x"], 0.70 * hop), tgt[1],
               tgt[2] + 0.75 * hop * max(0.0, f["z"] - tgt[2]))
        d *= 1.0 + 0.32 * hop
        return tgt, d, az, el, fs, (f["x"], f["y"], f["z"])
    tgt0, d0, az0, el0, fs0 = follow(TL.T_PUSH0)
    # push in on the finished fish
    x = ease((t - TL.T_PUSH0) / (TL.T_PUSH1 - TL.T_PUSH0))
    R = RB[-1]
    tgt1 = (XB[-1], 0.0, ZC * R)
    d1 = (2.6 * R) / (2 * TANV)
    tgt = tuple(lerp(a, b, x) for a, b in zip(tgt0, tgt1))
    d, az, el, fs = lerp(d0, d1, x), lerp(az0, -6.0, x), lerp(el0, 5.0, x), lerp(fs0, 3.2, x)
    if t < TL.T_BACK0:
        return tgt, d, az, el, fs, (f["x"], f["y"], f["z"])
    # pull back to the row
    y = ease((t - TL.T_BACK0) / (TL.T_BACK1 - TL.T_BACK0))
    tgt2 = (XC, 0.0, 1.05 * RB[-1])
    d2 = WROW * 1.14 / (2 * TANH)
    push = 1 - 0.04 * ease((t - TL.T_BACK1) / (TL.DUR - TL.T_BACK1))
    tgt = tuple(lerp(a, b, y) for a, b in zip(tgt, tgt2))
    foc = tuple(lerp(a, b, y) for a, b in zip((f["x"], f["y"], f["z"]), (XC, 0.0, RB[-1])))
    return tgt, lerp(d, d2 * push, y), lerp(az, 0.0, y), lerp(el, 9.0, y), lerp(fs, 9.0, y), foc


def apply(S, t):
    f, P = apply_fish(S, t)
    for i, b in enumerate(S["bowls"]):
        b["piv"].rotation_euler = (0, bowl_wobble(i, t), 0)
        water_update(b, i, t)
        b["caus"].color = (1, 1, 1, 0.9 + 0.15 * math.sin(1.7 * t + i))
    S["caus_m"].node_tree.nodes["time"].outputs[0].default_value = t
    apply_drops(S, t)
    tgt, dist, az, el, fstop, foc = camera_pose(t, f)
    a, e = math.radians(az), math.radians(el)
    cam, aim = S["cam"], S["aim"]
    aim.location = tgt
    cp = (tgt[0] + dist * math.sin(a) * math.cos(e), tgt[1] - dist * math.cos(a) * math.cos(e),
          tgt[2] + dist * math.sin(e))
    cam.location = cp
    cam.data.dof.focus_distance = max(0.1, math.dist(cp, foc))
    cam.data.dof.aperture_fstop = fstop
    # fill light from the camera side, kick light from the right; energies keep the same light on the subject
    fl = S["fill"]
    fl.location = (cp[0] - 0.35 * dist, cp[1] + 0.2 * dist, cp[2] + 0.35 * dist)
    fl.rotation_euler = _look(fl.location, tgt)
    fl.data.size = 0.6 * dist
    fl.data.energy = 30.0 * dist ** 2
    kk = S["kick"]
    kk.location = (tgt[0] + 0.7 * dist, tgt[1] - 0.1 * dist, tgt[2] + 0.25 * dist)
    kk.rotation_euler = _look(kk.location, tgt)
    kk.data.size = 0.25 * dist
    kk.data.energy = 9.0 * dist ** 2
    # glints on the glass where the fish bumps (and on each lip in the final wave)
    gl = []
    for i in range(NB - 1):
        for tb in TL.T_BUMP[i]:
            gl.append((tb, XB[i] + 0.98 * RB[i], ZC * RB[i] + 0.1 * RB[i], 0.12 * RB[i]))
    for i in range(NB):
        gl.append((TL.T_WAVE[i], XB[i] - 0.35 * RB[i], ZTOP * RB[i], 0.10 * RB[i]))
    act = [g for g in gl if 0 <= t - g[0] < 0.45][:len(S["glints"])]
    for k, o in enumerate(S["glints"]):
        if k < len(act):
            tb, x, z, r = act[k]
            u = (t - tb) / 0.45
            o.hide_render = False
            o.location = (x, -0.95 * r, z)
            o.scale = (r * (0.6 + 0.8 * ease_out(u)),) * 3
            o.color = (1.0, 0.95, 0.85, 6.0 * (1 - u) ** 2)
        else:
            o.hide_render = True
    for b in S["bokeh"]:
        x, y, z = b["p"]
        b["o"].location = (x + 0.3 * math.sin(0.3 * t + b["ph"]), y, z + 0.2 * math.sin(0.25 * t + 2 * b["ph"]))
        b["o"].scale = (b["r"],) * 3
        tw = 0.75 + 0.25 * math.sin(b["w"] * t * 2.0 + b["ph"])
        b["o"].color = (*b["c"], 1.3 * b["k"] * tw)
    for m_ in S["dust"]:
        x, y, z = m_["p"]
        R = m_["R"]
        zz = ((z + m_["v"] * R * t) % (3.2 * R)) + 0.15 * R
        m_["o"].location = (x + 0.08 * R * math.sin(0.6 * t + m_["ph"]), y + 0.05 * R * math.cos(0.5 * t + m_["ph"]), zz)
        m_["o"].scale = (m_["r"],) * 3
        m_["o"].color = (1.0, 0.88, 0.66, 2.5 * (0.35 + 0.65 * (0.5 + 0.5 * math.sin(1.3 * t + m_["ph"]))))
    vs = bpy.context.scene.view_settings
    vs.exposure = 0.15 * ease(t / 1.0) - 0.15 if t < 1.0 else 0.0


def _look(src, dst):
    import mathutils
    d = mathutils.Vector(dst) - mathutils.Vector(src)
    return d.to_track_quat("-Z", "Y").to_euler()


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
        cy.samples = 256
    else:
        sc.render.resolution_x, sc.render.resolution_y = 640, 360
        cy.samples = 32
    sc.render.resolution_percentage = 100
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.015
    cy.max_bounces = 16
    cy.diffuse_bounces = 3
    cy.glossy_bounces = 6
    cy.transmission_bounces = 16
    cy.transparent_max_bounces = 24
    cy.caustics_reflective = False
    cy.caustics_refractive = False
    cy.blur_glossy = 0.6
    cy.sample_clamp_indirect = 8.0
    sc.render.use_persistent_data = True
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_depth = "8"
    vs = sc.view_settings
    try:
        vs.view_transform = "AgX"
        vs.look = "AgX - Base Contrast"
    except TypeError:
        pass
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
