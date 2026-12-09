"""Precompute the pixel arrays and numbers for the NB3 optics X clips (x_clips_v1.py).

Every image, depth map and normal map is a Nano Banana 3 output from the NB3 optics study
(~/wavelet-diffusion/experiments/nb3_optics, data in /home/bchao/bulk/wd/nb3_optics). Nothing here is committed: the
outputs go to /home/bchao/bulk/wd/nb3_optics/anim/data/<clip>/ (this repo is public).

  source ~/wavelet-diffusion/configs/rhoda/env.sh && $PY precompute.py [T A B C D E]

Per clip:
  T  teaser: image, normal map, depth (magma, inverse depth) at 1240x930, and 160 refocus renders (f/1.7, focus 1.4..42 m)
  T2 teaser v2 (x_clips_v9+, Brian 2026-12-09): T's maps plus normals from the depth slope (80 mm pinhole) and refocus
     renders along a path that turns both camera knobs: focus 1.5 m f/16 -> f/1.4, rack to 40 m, f/1.4 -> f/16, then
     rack to 4 m while opening to f/1.7
  T3 teaser v3 (x_clips_v10+): normals from depth at sigma 8 px (smoother; v9 used 2) and one more path segment that
     turns both knobs from 40 m f/1.4 to 4 m f/2.8 (the clip reuses T2's frames for the back-and-forth sweeps)
  B2 aperture v2: B's three settings for NB3 and for FLUX.2 [klein] (same prompts, MoGe-2 depth for klein's theoretical
     render), centre-cropped to 4:3, with outline layers of the focus band and the 16 m measuring band
  D2 geometry v2: normals from depth at sigma 8 px, its median angle and best-fitting lens at that smoothing, and
     MoGe-2's depth normals vs NB3's normal map as a reference
  E2 refocus v2: E's photo refocused along a focus sweep 3.2 -> 1.5 -> 40 -> 3.2 m at f/2.8
  A  lens: the fair-prompt 23..150 mm images (call s0) and, per lens, the frame of the drawn image inside the 23 mm image
     (SIFT + RANSAC similarity, the same matcher as fov.py) and its zoom
  B  aperture: the souk images at f/11, f/4, f/1.7 (focus 4 m) and each one refocused by the thin lens at its own f-number
  C  focus: the souk images at focus 1.5, 4, 15 m (f/1.7) and the per-depth blur curves from coc.json
  D  geometry: palazzo image, NB3 normal map, normals from the depth slope (28 mm), and a point-cloud orbit from NB3 depth
  E  refocus mechanism: souk f/4 call s1, focus 3.2 m at f/2.8, its depth cut into 4 layers, each layer sharp and blurred, the 48-layer render
"""
import json, os, sys
from multiprocessing import get_context

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

NB = "/home/bchao/wavelet-diffusion/experiments/nb3_optics"
sys.path.insert(0, NB)
from nb3_vision import decode_depth  # noqa: E402
from refocus import refocus, coc_px  # noqa: E402

D = "/home/bchao/bulk/wd/nb3_optics"
OUT = f"{D}/anim/data"
F_SOUK, SW_SOUK = 80.0, 43.8           # GFX100 II + GF 80 mm (the prompt's camera)
F_PAL, SW_PAL = 28.0, 53.4             # Phase One IQ4 + 28 mm


def rgb(p, size=None):
    a = np.asarray(Image.open(p).convert("RGB"))
    return cv2.resize(a, size, interpolation=cv2.INTER_AREA) if size else a


def depth(p, size=None):
    z, _, _ = decode_depth(np.asarray(Image.open(p).convert("RGB")))
    bad = ~np.isfinite(z)
    if bad.any():                                   # off-path pixels take the nearest valid depth
        z = z[tuple(distance_transform_edt(bad, return_distances=False, return_indices=True))]
    z = z.astype(np.float32)
    return cv2.resize(z, size, interpolation=cv2.INTER_NEAREST) if size else z


def magma(z):
    import matplotlib
    inv = 1.0 / z
    lo, hi = np.percentile(inv, [1, 99.5])
    return (matplotlib.colormaps["magma"](np.clip((inv - lo) / (hi - lo), 0, 1))[..., :3] * 255).astype(np.uint8)


def done(clip):
    return os.path.exists(f"{OUT}/{clip}/done")


def finish(clip, meta):
    json.dump(meta, open(f"{OUT}/{clip}/meta.json", "w"), indent=1)
    open(f"{OUT}/{clip}/done", "w").write("1")


_G = {}


def _init(lin, z, f_mm, N, sw):
    cv2.setNumThreads(1)
    _G.update(lin=lin, z=z, f_mm=f_mm, N=N, sw=sw)


def _ref(zf):
    out = np.clip(refocus(_G["lin"], _G["z"], _G["f_mm"], _G["N"], zf, _G["sw"]), 0, None) ** (1 / 2.2)
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)


def refocus_many(img, z, f_mm, N, sw, zfs, workers=48):
    lin = (img.astype(np.float32) / 255.0) ** 2.2
    with get_context("spawn").Pool(min(workers, len(zfs)), initializer=_init, initargs=(lin, z, f_mm, N, sw)) as p:
        return p.map(_ref, list(zfs))


def one_refocus(img, z, f_mm, N, sw, zf):
    lin = (img.astype(np.float32) / 255.0) ** 2.2
    out = np.clip(refocus(lin, z, f_mm, N, zf, sw), 0, None) ** (1 / 2.2)
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)


# ------------------------------------------------------------------ T teaser
def clip_T():
    o = f"{OUT}/T"; os.makedirs(o, exist_ok=True)
    S, sz = f"{D}/coc/f11_z4_s0", (1240, 930)
    img, nrm, z = rgb(S + ".png", sz), rgb(S + ".normals.png", sz), depth(S + ".depth.png", sz)
    zfs = np.geomspace(1.4, 42.0, 160)
    stack = np.lib.format.open_memmap(f"{o}/focus.npy", "w+", np.uint8, (len(zfs), sz[1], sz[0], 3))
    for i, fr in enumerate(refocus_many(img, z, F_SOUK, 1.7, SW_SOUK, zfs)):
        stack[i] = fr
    stack.flush()
    np.savez(f"{o}/base.npz", img=img, nrm=nrm, dep=magma(z), zfs=zfs)
    finish("T", dict(source=S, f_mm=F_SOUK, N=1.7, sensor_w=SW_SOUK, zf_range=[1.4, 42.0], n=len(zfs)))


def _ref2(a):
    zf, N = a
    out = np.clip(refocus(_G["lin"], _G["z"], _G["f_mm"], N, zf, _G["sw"]), 0, None) ** (1 / 2.2)
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)


T2_PATH = [  # (zf start, zf end, N start, N end, samples); every segment log-spaced in both
    (1.5, 1.5, 16.0, 1.4, 56), (1.5, 40.0, 1.4, 1.4, 64), (40.0, 40.0, 1.4, 16.0, 56), (40.0, 4.0, 16.0, 1.7, 64)]


def clip_T2():
    o = f"{OUT}/T2"; os.makedirs(o, exist_ok=True)
    from slope import depth_normals, to_rgb, angle
    from nb3_vision import decode_normals
    S, sz = f"{D}/coc/f11_z4_s0", (1240, 930)
    full, zfull = rgb(S + ".png"), depth(S + ".depth.png")
    nd = depth_normals(zfull.astype(np.float64), F_SOUK / SW_SOUK * full.shape[1])
    n1 = decode_normals(np.asarray(Image.open(S + ".normals.png").convert("RGB")))
    ang = angle(nd, n1); med = float(np.nanmedian(ang))
    ndr = cv2.resize(to_rgb(nd), sz, interpolation=cv2.INTER_AREA)
    img, nrm, z = rgb(S + ".png", sz), rgb(S + ".normals.png", sz), depth(S + ".depth.png", sz)
    pts, us = [], []
    for k, (za, zb, na, nb, n) in enumerate(T2_PATH):
        for i in range(n):
            u = i / (n - 1)
            pts.append((float(np.exp(np.log(za) + (np.log(zb) - np.log(za)) * u)),
                        float(np.exp(np.log(na) + (np.log(nb) - np.log(na)) * u))))
            us.append(k + u)
    lin = (img.astype(np.float32) / 255.0) ** 2.2
    with get_context("spawn").Pool(48, initializer=_init, initargs=(lin, z, F_SOUK, 1.7, SW_SOUK)) as p:
        frames = p.map(_ref2, pts)
    stack = np.lib.format.open_memmap(f"{o}/path.npy", "w+", np.uint8, (len(pts), sz[1], sz[0], 3))
    for i, fr in enumerate(frames):
        stack[i] = fr
    stack.flush()
    np.savez(f"{o}/base.npz", img=img, nrm=nrm, dep=magma(z), ndr=ndr, us=np.array(us), zf=np.array([q[0] for q in pts]),
             N=np.array([q[1] for q in pts]))
    finish("T2", dict(source=S, f_mm=F_SOUK, sensor_w=SW_SOUK, path=T2_PATH, n=len(pts), angle_median_deg=med))


SIG = 8.0                                  # normals-from-depth smoothing for v10+ (Brian 2026-12-09: v9's 2 px was noisy)
BAND_F, BAND_M = (3.38, 4.50), (14.23, 18.98)   # coc.py bins: the 3.9 m bin (focus 4 m) and the 16.43 m bin (measured)


def _path_renders(img, z, f_mm, sw, segs):
    pts, us = [], []
    for k, (za, zb, na, nb, n) in enumerate(segs):
        for i in range(n):
            u = i / (n - 1)
            pts.append((float(np.exp(np.log(za) + (np.log(zb) - np.log(za)) * u)),
                        float(np.exp(np.log(na) + (np.log(nb) - np.log(na)) * u))))
            us.append(k + u)
    lin = (img.astype(np.float32) / 255.0) ** 2.2
    with get_context("spawn").Pool(48, initializer=_init, initargs=(lin, z, f_mm, 1.7, sw)) as p:
        frames = p.map(_ref2, pts)
    return frames, np.array(us), np.array([q[0] for q in pts]), np.array([q[1] for q in pts])


def clip_T3():
    o = f"{OUT}/T3"; os.makedirs(o, exist_ok=True)
    from slope import depth_normals, to_rgb, angle
    from nb3_vision import decode_normals
    S, sz = f"{D}/coc/f11_z4_s0", (1240, 930)
    full, zfull = rgb(S + ".png"), depth(S + ".depth.png")
    nd = depth_normals(zfull.astype(np.float64), F_SOUK / SW_SOUK * full.shape[1], sigma=SIG)
    n1 = decode_normals(np.asarray(Image.open(S + ".normals.png").convert("RGB")))
    med = float(np.nanmedian(angle(nd, n1)))
    img, z = rgb(S + ".png", sz), depth(S + ".depth.png", sz)
    seg = [(40.0, 4.0, 1.4, 2.8, 64)]
    frames, us, zf, N = _path_renders(img, z, F_SOUK, SW_SOUK, seg)
    np.save(f"{o}/both.npy", np.stack(frames))
    np.savez(f"{o}/base.npz", ndr=cv2.resize(to_rgb(nd), sz, interpolation=cv2.INTER_AREA), us=us, zf=zf, N=N)
    finish("T3", dict(source=S, sigma_px=SIG, angle_median_deg=med, seg=seg))


def _outline(z, band, color, sz, thick=3):
    m = ((z >= band[0]) & (z < band[1])).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    m = cv2.resize(m, sz, interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cs = [c for c in cs if cv2.contourArea(c) > 0.0015 * sz[0] * sz[1]]
    out = np.zeros((sz[1], sz[0], 4), np.uint8)
    rgbc = tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))
    cv2.drawContours(out, cs, -1, rgbc + (255,), thick, lineType=cv2.LINE_AA)
    return out


def _crop43(a):
    h, w = a.shape[:2]
    if abs(w / h - 4 / 3) < 0.01:
        return a
    hh = int(round(w * 3 / 4)); y = (h - hh) // 2
    return a[y:y + hh]


def clip_B2():
    o = f"{OUT}/B2"; os.makedirs(o, exist_ok=True)
    sz = (1000, 750)
    meta, arr = dict(settings=[], band_focus=BAND_F, band_meas=BAND_M), {}
    for model, root in (("nb3", f"{D}/coc"), ("klein", f"{D}/klein_named/coc")):
        coc = {r["id"]: r for r in json.load(open(f"{root}/analysis/coc.json"))}
        for N in [11, 4, 1.7]:
            sid = f"f{N:g}_z4_s0"
            S = f"{root}/{sid}"
            img = rgb(S + ".png")
            if model == "nb3":
                z = depth(S + ".depth.png"); sw = SW_SOUK
            else:
                z = np.load(S + ".moge_depth.npz")["depth"].astype(np.float32)
                z = cv2.resize(z, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
                sw = json.load(open(S + ".json"))["sensor_w"]
            ref = one_refocus(img, z, F_SOUK, N, sw, 4.0)
            img, ref, zc = _crop43(img), _crop43(ref), _crop43(z)
            arr[f"{model}_gen_{N:g}"] = cv2.resize(img, sz, interpolation=cv2.INTER_AREA)
            arr[f"{model}_th_{N:g}"] = cv2.resize(ref, sz, interpolation=cv2.INTER_AREA)
            arr[f"{model}_of_{N:g}"] = _outline(zc, BAND_F, "#00C853", sz)
            arr[f"{model}_om_{N:g}"] = _outline(zc, BAND_M, "#448AFF", sz)
            r = coc[sid]; k = int(np.argmin(np.abs(np.array(r["z_bin_m"]) - 16.43)))
            meta["settings"].append(dict(model=model, N=N, id=sid, z_m=r["z_bin_m"][k], generated_px=r["sigma_meas_px"][k],
                                         theoretical_px=r["sigma_pred_px"][k]))
    np.savez(f"{o}/imgs.npz", **arr)
    finish("B2", meta)


def clip_D2():
    o = f"{OUT}/D2"; os.makedirs(o, exist_ok=True)
    from slope import depth_normals, to_rgb, angle
    from nb3_vision import decode_normals
    S = f"{D}/slope/palazzo_s0"; sz = (1240, 930)
    z = depth(S + ".depth.png").astype(np.float64)
    n1 = decode_normals(np.asarray(Image.open(S + ".normals.png").convert("RGB")))
    W = z.shape[1]
    nd = depth_normals(z, F_PAL / SW_PAL * W, sigma=SIG)
    med = float(np.nanmedian(angle(nd, n1)))
    sweep = [(float(f), float(np.nanmedian(angle(depth_normals(z, f / SW_PAL * W, sigma=SIG), n1))))
             for f in np.geomspace(8, 200, 40)]
    zm = cv2.resize(np.load(S + ".moge_depth.npz")["depth"].astype(np.float64), (W, z.shape[0]), interpolation=cv2.INTER_LINEAR)
    moge = float(np.nanmedian(angle(depth_normals(zm, F_PAL / SW_PAL * W, sigma=SIG), n1)))
    np.savez(f"{o}/imgs.npz", ndr=cv2.resize(to_rgb(nd), sz, interpolation=cv2.INTER_AREA))
    finish("D2", dict(source=S, sigma_px=SIG, angle_median=med, f_mm_prompt=F_PAL,
                      f_mm_implied=min(sweep, key=lambda t: t[1])[0], focal_sweep=sweep, moge_angle_median=moge))


def clip_E2():
    o = f"{OUT}/E2"; os.makedirs(o, exist_ok=True)
    S = f"{D}/coc/f4_z4_s1"; sz = (1000, 750)
    img, z = rgb(S + ".png", sz), depth(S + ".depth.png", sz)
    seg = [(3.2, 1.5, 2.8, 2.8, 40), (1.5, 40.0, 2.8, 2.8, 48), (40.0, 3.2, 2.8, 2.8, 40)]
    frames, us, zf, N = _path_renders(img, z, F_SOUK, SW_SOUK, seg)
    np.save(f"{o}/path.npy", np.stack(frames))
    np.savez(f"{o}/base.npz", us=us, zf=zf, N=N)
    finish("E2", dict(source=S, seg=seg))


# ------------------------------------------------------------------ A lens
def clip_A():
    """Per lens, the call (s0 or s1) with the most RANSAC inliers against the 23 mm s0 image."""
    o = f"{OUT}/A"; os.makedirs(o, exist_ok=True)
    lenses = [23, 35, 55, 80, 150]
    sift, bf = cv2.SIFT_create(4000), cv2.BFMatcher()

    def feats(p):
        g = cv2.cvtColor(rgb(p), cv2.COLOR_RGB2GRAY)
        return g.shape, sift.detectAndCompute(g, None)
    (H, W), (ka, da) = feats(f"{D}/fov2/f23_s0.png")
    meta = dict(lenses=lenses, base="fov2/f23_s0.png", size=[W, H], pick={}, center={}, zoom={}, inliers={})
    imgs = {"f23": rgb(f"{D}/fov2/f23_s0.png", (1000, 750))}
    for f in lenses[1:]:
        best = None
        for sid in ("s0", "s1"):
            _, (kb, db) = feats(f"{D}/fov2/f{f}_{sid}.png")
            good = [m for m, n in bf.knnMatch(da, db, k=2) if m.distance < 0.75 * n.distance]
            A = np.float32([ka[m.queryIdx].pt for m in good]); B = np.float32([kb[m.trainIdx].pt for m in good])
            M, inl = cv2.estimateAffinePartial2D(B, A, ransacReprojThreshold=4.0, maxIters=5000)  # drawn -> base
            if M is not None and (best is None or inl.sum() > best[2]):
                best = (sid, M, int(inl.sum()))
        sid, M, n = best
        c = M @ np.array([W / 2, H / 2, 1.0])
        meta["pick"][f], meta["inliers"][f] = sid, n
        meta["center"][f] = [float(c[0] / W), float(c[1] / H)]
        meta["zoom"][f] = float(1.0 / np.sqrt(abs(np.linalg.det(M[:, :2]))))
        imgs[f"f{f}"] = rgb(f"{D}/fov2/f{f}_{sid}.png", (1000, 750))
    np.savez(f"{o}/imgs.npz", **imgs)
    finish("A", meta)


# ------------------------------------------------------------------ B aperture
def clip_B():
    o = f"{OUT}/B"; os.makedirs(o, exist_ok=True)
    coc = {r["id"]: r for r in json.load(open(f"{D}/coc/analysis/coc.json"))}
    meta, arr = dict(settings=[]), {}
    for N in [11, 4, 1.7]:
        sid = f"f{N:g}_z4_s0"
        S = f"{D}/coc/{sid}"
        img, z = rgb(S + ".png"), depth(S + ".depth.png")
        ref = one_refocus(img, z, F_SOUK, N, SW_SOUK, 4.0)
        arr[f"left_{N:g}"], arr[f"right_{N:g}"] = cv2.resize(img, (1000, 750), interpolation=cv2.INTER_AREA), \
            cv2.resize(ref, (1000, 750), interpolation=cv2.INTER_AREA)
        r = coc[sid]; k = int(np.argmin(np.abs(np.array(r["z_bin_m"]) - 16.43)))
        meta["settings"].append(dict(N=N, id=sid, z_m=r["z_bin_m"][k], drawn_px=r["sigma_meas_px"][k],
                                     thin_lens_px=r["sigma_pred_px"][k]))
    np.savez(f"{o}/imgs.npz", **arr)
    finish("B", meta)


# ------------------------------------------------------------------ C focus
def clip_C():
    o = f"{OUT}/C"; os.makedirs(o, exist_ok=True)
    coc = {r["id"]: r for r in json.load(open(f"{D}/coc/analysis/coc.json"))}
    meta, arr = dict(settings=[]), {}
    for zf in [1.5, 4, 15]:
        sid = f"f1.7_z{zf:g}_s0"
        arr[f"z{zf:g}"] = rgb(f"{D}/coc/{sid}.png", (1000, 750))
        r = coc[sid]
        pts = [(z, m, p) for z, m, p in zip(r["z_bin_m"], r["sigma_meas_px"], r["sigma_pred_px"]) if m is not None and 1.0 < z < 32]
        zs = np.array([p[0] for p in pts]); ms = np.array([p[1] for p in pts])
        meta["settings"].append(dict(zf=zf, id=sid, z=zs.tolist(), drawn=ms.tolist(), thin_lens=[p[2] for p in pts],
                                     sharpest_z=float(zs[np.argmin(ms)])))
    np.savez(f"{o}/imgs.npz", **arr)
    finish("C", meta)


# ------------------------------------------------------------------ D geometry
def _orbit_frame(args):
    i, n = args
    P, C, piv, f_px, W, H = _G["P"], _G["C"], _G["piv"], _G["f"], _G["W"], _G["H"]
    t = i / n
    yaw = np.radians(16.0) * np.sin(2 * np.pi * t)
    pitch = np.radians(-5.0) * np.sin(2 * np.pi * t + np.pi / 2) - np.radians(2.0)
    Ry = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
    Q = (P - piv) @ (Rx @ Ry).T + piv
    z = Q[:, 2]; ok = z > 0.2
    u = (Q[ok, 0] / z[ok] * f_px + W / 2).astype(np.int32); v = (Q[ok, 1] / z[ok] * f_px + H / 2).astype(np.int32)
    zz, cc = z[ok], C[ok]
    order = np.argsort(-zz)                       # far first, near overwrites (painter's order)
    u, v, cc = u[order], v[order], cc[order]
    img = np.zeros((H, W, 3), np.uint8)
    for du in (0, 1):
        for dv in (0, 1):
            uu, vv = u + du, v + dv
            m = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            img[vv[m], uu[m]] = cc[m]
    return img


def clip_D():
    o = f"{OUT}/D"; os.makedirs(o, exist_ok=True)
    S = f"{D}/slope/palazzo_s0"
    sys.path.insert(0, NB)
    from slope import to_rgb
    sz = (1240, 930)
    img, nrm = rgb(S + ".png", sz), rgb(S + ".normals.png", sz)
    nd = np.load(f"{D}/slope/analysis/palazzo_s0_slope.npz")["nd"].astype(np.float32)
    ndr = cv2.resize(to_rgb(nd), sz, interpolation=cv2.INTER_AREA)
    # point cloud: unproject NB3 depth with the prompted 28 mm pinhole, every 2nd pixel
    z = depth(S + ".depth.png"); full = rgb(S + ".png")
    Hf, Wf = z.shape; f_full = F_PAL / SW_PAL * Wf
    ys, xs = np.mgrid[0:Hf:2, 0:Wf:2]
    zz = z[ys, xs].ravel(); X = (xs.ravel() - Wf / 2) / f_full * zz; Y = (ys.ravel() - Hf / 2) / f_full * zz
    P = np.c_[X, Y, zz].astype(np.float32); C = full[ys, xs].reshape(-1, 3)
    piv = np.array([0, 0, float(np.median(zz))], np.float32)
    W, H = sz; f_px = F_PAL / SW_PAL * W * 0.92          # slightly wider than the photo so the orbit stays in frame
    n = 300                                              # 10 s at 30 fps, one loop
    with get_context("spawn").Pool(48, initializer=_init_orbit, initargs=(P, C, piv, f_px, W, H)) as p:
        frames = p.map(_orbit_frame, [(i, n) for i in range(n)])
    stack = np.lib.format.open_memmap(f"{o}/orbit.npy", "w+", np.uint8, (n, H, W, 3))
    for i, fr in enumerate(frames):
        stack[i] = fr
    stack.flush()
    s = json.load(open(f"{D}/slope/analysis/palazzo_s0_slope.json"))
    np.savez(f"{o}/imgs.npz", img=img, nrm=nrm, ndr=ndr)
    finish("D", dict(source=S, angle_median=s["angle_deg"]["median"], f_mm_prompt=s["f_mm_prompt"],
                     f_mm_implied=s["f_mm_implied"], orbit_fps=30, orbit_n=n))


def _init_orbit(P, C, piv, f, W, H):
    _G.update(P=P, C=C, piv=piv, f=f, W=W, H=H)


# ------------------------------------------------------------------ E refocus mechanism
def clip_E():
    o = f"{OUT}/E"; os.makedirs(o, exist_ok=True)
    S = f"{D}/coc/f4_z4_s1"
    img, z = rgb(S + ".png"), depth(S + ".depth.png")
    N, zf = 2.8, 3.2                                     # focus on the merchant (3.5 m) and the woman (3.0 m)
    edges = [0.3, 2.4, 4.5, 9.0, 400.0]                  # 4 display layers (the real render uses 48)
    H, W = z.shape
    lay = np.clip(np.digitize(z, edges) - 1, 0, len(edges) - 2)
    sz = (760, 570)
    arr, layers = {}, []
    from refocus import disk
    lin = (img.astype(np.float32) / 255.0) ** 2.2
    for k in range(len(edges) - 1):
        m = (lay == k).astype(np.float32)
        zc = float(np.median(z[lay == k])) if m.any() else float(np.sqrt(edges[k] * edges[k + 1]))
        c = float(coc_px(zc, F_SOUK, N, zf, SW_SOUK, W))
        K = disk(c)
        a = cv2.filter2D(m, -1, K, borderType=cv2.BORDER_REPLICATE)
        col = cv2.filter2D(lin * m[..., None], -1, K, borderType=cv2.BORDER_REPLICATE) / np.maximum(a[..., None], 1e-4)
        sharp = np.dstack([img, (m * 255).astype(np.uint8)])
        blur = np.dstack([(np.clip(col, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8), (np.clip(a, 0, 1) * 255).astype(np.uint8)])
        arr[f"sharp{k}"] = cv2.resize(sharp, sz, interpolation=cv2.INTER_AREA)
        arr[f"blur{k}"] = cv2.resize(blur, sz, interpolation=cv2.INTER_AREA)
        layers.append(dict(k=k, z_lo=edges[k], z_hi=edges[k + 1], z_med=zc, coc_px=c, frac=float(m.mean())))
    arr["img"] = cv2.resize(img, (1000, 750), interpolation=cv2.INTER_AREA)
    arr["dep"] = cv2.resize(magma(z), (1000, 750), interpolation=cv2.INTER_AREA)
    arr["ref"] = cv2.resize(one_refocus(img, z, F_SOUK, N, SW_SOUK, zf), (1000, 750), interpolation=cv2.INTER_AREA)
    np.savez(f"{o}/imgs.npz", **arr)
    finish("E", dict(source=S, N=N, zf=zf, f_mm=F_SOUK, sensor_w=SW_SOUK, width_px=W, layers=layers, n_layers_real=48))


if __name__ == "__main__":
    want = sys.argv[1:] or ["T", "T2", "T3", "B2", "D2", "E2"] + list("ABCDE")
    for c in want:
        if done(c):
            print(c, "done already"); continue
        print("building", c, flush=True)
        globals()[f"clip_{c}"]()
        print(c, "ok", flush=True)
