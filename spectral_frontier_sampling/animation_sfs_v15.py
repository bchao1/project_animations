"""Spectral Tracing: slide sections for the master talk deck, v15 (2026-11-05, Brian's slide 24 review).

v15 changes from v14 (only ST01_Frontier changes; v14 stays):
- ST01 beat 1 ("xt"): all three panels are on screen from the first frame (x_t, the 2D SNR map with its labels, and the
  spectrogram frame with its title, axes and colorbar, still empty) plus the signal / noise legend. While x_t plays
  steps 1 to 50, the middle map tracks the current step's 2D SNR.
- The last x_t frame was hazy and off-colour: xt_49 is the input of step 50, at sigma_50 = 0.34 of the shared schedule,
  and the VAE decode of a latent that is still 34% noise looks washed out. The final image only exists after step 50
  (sigma = 0). Beats 1 and 3 now end with a crossfade from the step-50 x_t to the clean final image, labelled
  "step 50 → final image". Beats 2 and 4 stay at step 38, as in v14.

v14 notes (2026-11-05, Brian's edit_1104 deck review):

v14 changes from v13 (v13 stays for the full teaser video and its method scenes S05/S06):
- Name on screen: "Spectral Tracing" (was Spectral Frontier Sampling / SFS); "tracking" -> "tracing".
- Every spectrogram uses the paper's figure logic and colours (wavelet-diffusion figure_scripts/fig1_teaser_v10.py,
  fig2_pipeline_v6.py): log10 SNR of x_t = (1 - sigma_k)^2 P(omega) / sigma_k^2, P = the final latent's ring power,
  clipped to [-4, 2], matplotlib RdBu_r with TwoSlopeNorm(vcenter = log10 delta = -2): blue = still noise, white = delta,
  red = signal. A colorbar sits beside every spectrogram. LUT: data/rdbu_r_lut.npy (from matplotlib 3.10.7).
- Steps are numbered k = 1..50 on every axis and label (internally the column index stays 0..49).
- SNR uses the paper's shared 2K schedule (data/sigmas_2k_shared.json, from cont_mode_2k.json), not each run's own
  sigmas: v13 used the per-run sigmas, which on the koi pond run go up again after a growth (0.9155 -> 0.9161).
- Koi pond fix: ring 128 (the Nyquist ring of the 256 latent grid) holds only the Nyquist row and column of the FFT
  and on the koi pond it has 3.6x the power of ring 127 (a grid artifact). It crossed delta before rings 62..127, and
  the old two-colour map drew blue / red / blue bands. v14 draws ring 127's power in its place (no other prompt
  changes) and uses the paper's continuous map, where values near delta are near white.
- ST01: new beat that explains one spectrogram column: the noisy image x_t, the 2D SNR of every frequency at that
  step, and a ring that sweeps out from the center while the column fills: each pixel of the column is one ring's
  average. The 2D map is the final full-res image's 2D power, rescaled per ring so that its ring average is exactly
  the latent P(omega) the column uses.
- Wasted / skipped compute is black hatching (as the paper), not a red fill; SPEED-3 is the paper's red dashed line.
- No GPU names, prompt counts, resolutions or paper references on screen.

    CAPTIONS=0 ./render.sh s animation_sfs_v15.py            (slide sections; scenes ST01..ST08)
    python sections_manifest.py animation_sfs_v15.py slides_v15 scratch/section_desc_v15.json
"""
from manim import *
import numpy as np
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
CAP = os.path.join(DATA, "capture_v3")
IMGD = os.path.join(DATA, "img")
import sys
sys.path.insert(0, HERE)
from sfs_paths import WD, WDREPO   # noqa: E402  run outputs: the data bundle if unpacked, else the original folders
XT = f"{WD}/figure_prompts_previews_xt/cinematic/4klsdb/2k/previews/fullres/14"   # x_t of the full-res run
FULLPNG = f"{WD}/figure_prompts/cinematic/4klsdb/2k/fullres/14.png"

config.background_color = BLACK
config.disable_caching = True
config.text_dir = os.path.join(HERE, "media", "texts", str(os.getpid()))
for _q in ("480p15", "1080p60"):
    os.makedirs(os.path.join(HERE, "media", "videos", "animation_sfs_v15", _q, "sections"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "media", "videos", "animation_sfs_v15", _q, "partial_movie_files"), exist_ok=True)
os.makedirs(os.path.join(HERE, "media", "images", "animation_sfs_v15"), exist_ok=True)

# ------------------------------------------------------------------ style
FONT = "CMU Serif"
MATHFONT = "Latin Modern Math"
OURS = "#FFCA28"       # ours (deck amber)
DIM = "#8A8A8A"
FULL_C = "#9E9E9E"     # full res (paper grey)
SPEED_C = "#E0605E"    # SPEED-3: the paper's red (#B64342), lifted for a black slide
FRONT_C = "#000000"    # frontier line (black on the white delta band), with a white halo
HATCH = (0.05, 0.05, 0.05)
SPD_C = "#E040FB"      # speedups (purple)
AMB = "#FFCA28"

CAPTIONS = os.environ.get("CAPTIONS", "1") != "0"
SECTION_HOLD = 0.3
MATHCH = set("×→≈∼−∈≤≥·≲⋯₁₀")


def mathify(s):
    return "".join(f'<span font_family="{MATHFONT}">{c}</span>' if c in MATHCH else c for c in s)


def sub(x):
    return f'<span rise="-3000"><small><small>{x}</small></small></span>'


def sup(x):
    return f'<span rise="4500"><small><small>{x}</small></small></span>'


def col(x, c):
    return f'<span foreground="{c}">{x}</span>'


def tx(s, size=30, color=WHITE, bold=False, italic=False):
    if bold:
        s = f"<b>{s}</b>"
    if italic:
        s = f"<i>{s}</i>"
    return MarkupText(mathify(s), font=FONT, font_size=size, color=color)


OM = "<i>ω</i>"
XT_ = "<i>x</i>" + sub("<i>t</i>")


def img(path, h=None, w=None):
    p = path if os.path.isabs(path) else os.path.join(DATA, path)
    m = ImageMobject(p)
    if h is not None:
        m.height = h
    if w is not None:
        m.width = w
    return m


def rgba(a, alpha=None):
    a = np.clip(a, 0.0, 1.0)
    out = np.empty(a.shape[:2] + (4,), np.uint8)
    out[..., :3] = (a * 255 + 0.5).astype(np.uint8)
    out[..., 3] = 255 if alpha is None else alpha
    return out


def hexrgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])


# ------------------------------------------------------------------ data (paper logic)
Z = dict(np.load(os.path.join(DATA, "sfs_v3.npz")))
META = json.load(open(os.path.join(DATA, "sfs_v3.json")))
N, NF, DELTA = 50, 256, META["delta"]
AX_F, AX_Y = Z["axis_f"], Z["axis_y"]
LD = np.log10(DELTA)
SIGMA = np.asarray(json.load(open(os.path.join(DATA, "sigmas_2k_shared.json")))["sigmas"], float)[:N]   # the paper's shared 2K schedule
PM = {int(k): v for k, v in META["prompts"].items()}
RUN = 14                       # climber_ridge, the running example (paper Fig. 1)
LO, HI = 35, 58                # astronaut in dunes (smooth) and koi pond (detailed)
GALLERY = [35, 99, 54, 14, 12, 58]
SHORT = {14: "climber", 50: "mountain lake", 12: "Kyoto torii", 35: "astronaut, dunes", 58: "koi pond",
         99: "beach umbrella", 54: "jellyfish"}
LUT = np.load(os.path.join(DATA, "rdbu_r_lut.npy"))


def P_of(idx):
    """final latent ring power; ring 128 (Nyquist row/column only, a grid artifact on the koi pond) -> ring 127."""
    P = np.asarray(Z[f"P_{idx}"], float).copy()
    P[NF // 2] = P[NF // 2 - 1]
    return P


def lsnr_of(idx):
    P = P_of(idx)
    with np.errstate(divide="ignore"):
        return np.log10(np.maximum((1 - SIGMA[:, None]) ** 2 * P[None] / SIGMA[:, None] ** 2, 1e-12))


LS = {i: lsnr_of(i) for i in (14, 50, 12, 35, 58, 99, 54)}
FRONT = {i: np.array([max([w for w in range(1, NF // 2 + 1) if LS[i][k, w] >= LD] or [0]) for k in range(N)], float)
         for i in LS}


def snr_rgb(v):
    """paper colours: RdBu_r with TwoSlopeNorm(vcenter=log10 delta, vmin=-4, vmax=2)."""
    v = np.clip(np.asarray(v, float), -4, 2)
    t = np.where(v < LD, 0.5 * (v + 4) / (LD + 4), 0.5 + 0.5 * (v - LD) / (2 - LD))
    return LUT[np.clip(np.round(t * 255), 0, 255).astype(int)]


def yfrac(f, c):
    f = np.asarray(f, float)
    return (1 - c) * f / (NF // 2) + c * np.interp(f, AX_F, AX_Y)


def f_of_y(y, c):
    fl = y * (NF // 2)
    if c <= 0:
        return fl
    fc = np.interp(y, AX_Y, AX_F)
    return (1 - c) * fl + c * fc


def spec_pixels(idx, c=0.0, upto=N - 1, H=360, colw=8, only=None):
    """only = (step, f_max): draw just that column, up to ring f_max (the ring-average beat)."""
    ls = LS[idx]
    rows = np.linspace(1, 0, H)
    fr = f_of_y(rows, c)
    f = np.clip(np.round(fr), 1, NF // 2).astype(int)
    a = snr_rgb(ls[:, f].T)                         # [H, steps, 3]
    if only is not None:
        i0, fm = only
        keep = np.zeros_like(a[..., 0], bool)
        keep[:, i0] = fr <= fm
        a[~keep] = 0.0
    else:
        a[:, upto + 1:] = 0.0
    return rgba(np.repeat(a, colw, axis=1))


def hatch_pixels(lo, hi, c, H=720, colw=16, period=11, width=3):
    """black '/' hatching where lo[step] < omega <= hi[step] (the paper's wasted-compute hatch), RGBA."""
    rows = np.linspace(1, 0, H)
    fr = f_of_y(rows, c)
    W = N * colw
    X, Y = np.meshgrid(np.arange(W), np.arange(H))
    stripe = ((X + Y) % period) < width
    m = np.zeros((H, W), bool)
    for i in range(N):
        if hi[i] > lo[i] + 0.01:
            m[:, i * colw:(i + 1) * colw] = ((fr > lo[i]) & (fr <= hi[i] + 0.5))[:, None]
    out = np.zeros((H, W, 4), np.uint8)
    sel = m & stripe
    out[sel, :3] = (np.array(HATCH) * 255).astype(np.uint8)
    out[sel, 3] = 235
    return out


class Spec:
    """A spectrogram panel: steps k = 1..50 left to right, frequency rings 1..128 bottom to top (linear or compute)."""

    def __init__(self, idx, center, w, h, c=0.0, upto=N - 1):
        self.idx, self.c, self.w, self.h = idx, c, w, h
        self.center = np.array(center, float)
        self.im = ImageMobject(spec_pixels(idx, c, upto))
        self.im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        self.im.stretch_to_fit_width(w)
        self.im.stretch_to_fit_height(h)
        self.im.move_to(self.center)

    @property
    def left(self):
        return self.center[0] - self.w / 2

    @property
    def right(self):
        return self.center[0] + self.w / 2

    @property
    def bottom(self):
        return self.center[1] - self.h / 2

    @property
    def top(self):
        return self.center[1] + self.h / 2

    def P(self, step, f, c=None):
        c = self.c if c is None else c
        return np.array([self.left + step / N * self.w, self.bottom + yfrac(f, c) * self.h, 0])

    def set_pixels(self, c=None, upto=N - 1, idx=None, only=None):
        self.c = self.c if c is None else c
        self.idx = self.idx if idx is None else idx
        self.im.pixel_array = spec_pixels(self.idx, self.c, upto, only=only)

    def _pts(self, ceil, upto=N, c=None):
        pts = []
        for i in range(min(upto, N)):
            a, b = self.P(i, ceil[i], c), self.P(i + 1, ceil[i], c)
            if pts:
                pts.append(a)
            pts += [a, b]
        return pts

    def stairs(self, ceil, color, sw=4, upto=N, c=None, halo=None, dashed=False):
        """step line of per-step ceilings (rings); ceil[i] holds on step i. halo: a wider line under it."""
        pts = self._pts(ceil, upto, c)
        m = VMobject(stroke_color=color, stroke_width=sw)
        m.set_points_as_corners(pts)
        if dashed:
            m = DashedVMobject(m, num_dashes=60, dashed_ratio=0.65)
        if halo is None:
            return m
        h = VMobject(stroke_color=halo, stroke_width=sw + 3)
        h.set_points_as_corners(pts)
        return VGroup(h, m)

    def frontier(self, idx=None, sw=3, upto=N, c=None):
        return self.stairs(FRONT[self.idx if idx is None else idx], FRONT_C, sw, upto, c, halo=WHITE)

    def hatch(self, lo, hi, c=None):
        c = self.c if c is None else c
        m = ImageMobject(hatch_pixels(lo, hi, c))
        m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        m.stretch_to_fit_width(self.w)
        m.stretch_to_fit_height(self.h)
        m.move_to(self.center)
        return m

    def axes(self, size=20, c=None, xlab=True, ylab=True, yt=(32, 64, 128)):
        c = self.c if c is None else c
        g = VGroup()
        for s in (1, 10, 20, 30, 40, 50):
            p = self.P(s - 0.5, 0, 0)
            p[1] = self.bottom
            g.add(tx(str(s), size, GREY_B).next_to(p, DOWN, buff=0.1))
        if xlab:
            g.add(tx("denoising step <i>k</i>", size + 2, GREY_B).next_to(self.im, DOWN, buff=0.45))
        if ylab:
            for f in yt:
                p = self.P(0, f, c)
                g.add(tx(str(f), size, GREY_B).next_to(p, LEFT, buff=0.1))
            g.add(tx("frequency " + OM, size + 2, GREY_B).rotate(PI / 2).next_to(self.im, LEFT, buff=0.55))
        return g


def cbar(x, y, h, w=0.2, size=18, label=True):
    """vertical log10 SNR colorbar, bottom-left corner at (x, y): -4 .. 2, delta at -2 (white)."""
    v = np.linspace(2, -4, 300)
    a = snr_rgb(v)[:, None, :].repeat(4, axis=1)
    m = ImageMobject(rgba(a))
    m.stretch_to_fit_width(w)
    m.stretch_to_fit_height(h)
    m.move_to([x + w / 2, y + h / 2, 0])
    g = Group(m)
    for t, s in ((-4, "−4"), (-2, "−2 = δ"), (0, "0"), (2, "2")):
        p = np.array([x + w, y + (t + 4) / 6 * h, 0])
        g.add(Line(p, p + RIGHT * 0.08, stroke_width=1.5, color=GREY_B), tx(s, size, GREY_B).next_to(p + RIGHT * 0.08, RIGHT, buff=0.06))
    if label:
        g.add(tx("log" + sub("10") + " SNR", size + 2, GREY_B).rotate(PI / 2).move_to([x + w + 1.3, y + h / 2, 0]))
    return g


def cbar_right(sp, size=18, label=True, gap=0.25):
    return cbar(sp.right + gap, sp.bottom, sp.h, size=size, label=label)


def hatch_swatch(s=0.24):
    sq = Square(s, stroke_color=GREY_B, stroke_width=1.2, fill_color="#D8E6F0", fill_opacity=1)
    c = sq.get_center()
    lines = VGroup()
    for d in np.linspace(-s * 0.75, s * 0.75, 5):        # '/' lines clipped to the square
        p0 = np.array([max(-s / 2, -s / 2 + d), max(-s / 2, -s / 2 - d), 0])
        p1 = np.array([min(s / 2, s / 2 + d), min(s / 2, s / 2 - d), 0])
        lines.add(Line(c + p0, c + p1, stroke_width=1.6, color=BLACK))
    return VGroup(sq, lines)


def hexof(v):
    r, g, b = (np.round(snr_rgb(v) * 255)).astype(int)
    return f"#{r:02x}{g:02x}{b:02x}"


def key(items, size=20, direction=RIGHT):
    """legend row. items: signal, noise, frontier, ours, speed, full, waste, skipped."""
    sw = {"signal": lambda: Square(0.24, fill_color=hexof(1.0), fill_opacity=1, stroke_width=0),
          "noise": lambda: Square(0.24, fill_color=hexof(-3.6), fill_opacity=1, stroke_color=GREY_B,
                                  stroke_width=0.8),
          "frontier": lambda: VGroup(Line(LEFT * 0.2, RIGHT * 0.2, color=WHITE, stroke_width=7),
                                     Line(LEFT * 0.2, RIGHT * 0.2, color=FRONT_C, stroke_width=3)),
          "ours": lambda: Line(LEFT * 0.2, RIGHT * 0.2, color=OURS, stroke_width=5),
          "speed": lambda: DashedLine(LEFT * 0.22, RIGHT * 0.22, color=SPEED_C, stroke_width=4, dash_length=0.08),
          "full": lambda: Line(LEFT * 0.2, RIGHT * 0.2, color=FULL_C, stroke_width=5),
          "waste": hatch_swatch, "skipped": hatch_swatch}
    names = {"signal": "signal (SNR &gt; δ)", "noise": "still noise (SNR &lt; δ)", "frontier": "frontier (SNR = δ)",
             "ours": "Spectral Tracing", "speed": "SPEED-3", "full": "full res", "waste": "compute spent on noise",
             "skipped": "compute we skip"}
    g = VGroup()
    for it in items:
        it, _, lab = it.partition("=")
        g.add(VGroup(sw[it](), tx(lab or names[it], size, GREY_B)).arrange(RIGHT, buff=0.12))
    if direction is DOWN:
        return g.arrange(DOWN, buff=0.18, aligned_edge=LEFT)
    return g.arrange(RIGHT, buff=0.45)


def ceil_of(sides):
    return np.asarray(sides, float) / 2


FULL_CEIL = np.full(N, NF / 2)
S3_CEIL = ceil_of(Z["speed3"])


def ours_ceil(idx):
    return ceil_of(Z[f"ours_{idx}"])


def xhat(idx, i):
    d = os.path.join(CAP, str(idx))
    for f in os.listdir(d):
        if f.startswith(f"x0_{i:02d}_n") and f.endswith(".png"):
            return os.path.join(d, f)
    raise FileNotFoundError((idx, i))


def grid_of(idx, i):
    return int(re.search(r"_n(\d+)\.png", xhat(idx, i)).group(1))


def fmt_x(v):
    return f"{v:.1f}×"


def grow_bar(bar, edge, run_time=0.5):
    start = bar.copy()
    if edge is LEFT:
        start.stretch(0.001, 0, about_edge=LEFT)
    else:
        start.stretch(0.001, 1, about_edge=DOWN)
    return Transform(start, bar, run_time=run_time), start


class LAx(VGroup):
    def __init__(self, center, w, h, xr, yr, **kw):
        super().__init__(**kw)
        self.xr, self.yr, self.w, self.h = xr, yr, w, h
        self.o = np.array(center, float) - np.array([w / 2, h / 2, 0])
        self.add(Line(self.o, self.o + RIGHT * w, stroke_width=2, color=GREY_B),
                 Line(self.o, self.o + UP * h, stroke_width=2, color=GREY_B))

    def c2p(self, x, y):
        return self.o + np.array([(x - self.xr[0]) / (self.xr[1] - self.xr[0]) * self.w,
                                  (y - self.yr[0]) / (self.yr[1] - self.yr[0]) * self.h, 0])


# ------------------------------------------------------------------ 2D SNR map (ST01)
def _spec2d():
    """final full-res image, 256 x 256 grey: 2D power, light 3x3 smoothing, rescaled per ring so that the ring average
    equals the latent P(omega) of the spectrogram (same ring rule as radial_power_exact: round(radius) <= 128)."""
    from PIL import Image
    g = np.asarray(Image.open(FULLPNG).convert("L").resize((NF, NF), Image.LANCZOS), float) / 255.0
    g -= g.mean()
    g *= np.outer(np.hanning(NF), np.hanning(NF))          # no edge cross in the 2D spectrum
    F = np.fft.fftshift(np.fft.fft2(g, norm="ortho"))
    pw = np.abs(F) ** 2
    pp = np.pad(pw, 1, mode="wrap")
    pp = np.pad(pw, 2, mode="wrap")
    pw = sum(pp[2 + dy:2 + dy + NF, 2 + dx:2 + dx + NF] for dy in range(-2, 3) for dx in range(-2, 3)) / 25.0
    fy = np.arange(-NF // 2, NF // 2)
    r = np.round(np.sqrt(fy[None, :] ** 2 + fy[:, None] ** 2)).astype(int)
    keep = r <= NF // 2
    cnt = np.bincount(r[keep], minlength=NF // 2 + 1)
    mean = np.bincount(r[keep], weights=pw[keep], minlength=NF // 2 + 1) / np.maximum(cnt, 1)
    P = P_of(RUN)
    out = np.full(pw.shape, np.nan)
    out[keep] = pw[keep] / np.maximum(mean[r[keep]], 1e-30) * P[r[keep]]
    out[r == 0] = P[0]
    return out, keep


P2D, KEEP2D = _spec2d()


def map2d_pixels(i, rmax=None):
    with np.errstate(divide="ignore", invalid="ignore"):
        l2 = np.log10(np.maximum((1 - SIGMA[i]) ** 2 * np.nan_to_num(P2D) / SIGMA[i] ** 2, 1e-12))
    a = snr_rgb(l2)
    a[~KEEP2D] = 0.0
    a = np.repeat(np.repeat(a, 2, axis=0), 2, axis=1)
    return rgba(a)


def xt_path(i):
    return os.path.join(XT, f"xt_{i:02d}_n256.png")


# ------------------------------------------------------------------ scene base
class Base(Scene):
    def step(self, name, hold=SECTION_HOLD):
        if self.mobjects and hold:
            self.wait(hold)
        self.next_section(name)

    def clear_all(self, keep=()):
        mobs = [m for m in self.mobjects if m not in set(keep)]
        for m in mobs:
            m.clear_updaters()
        if mobs:
            self.remove(*mobs)


def frames_player(h, center, tracker, path=xt_path, fin=None, final=FULLPNG, px=540):
    """x_t of step int(tracker) + 1; fin (0..1) crossfades to the clean final image (after the last step, sigma = 0)."""
    cache = {}

    def load(p):
        if p not in cache:
            from PIL import Image
            im = Image.open(p).convert("RGB").resize((px, px), Image.LANCZOS)
            cache[p] = np.asarray(im, float) / 255.0
        return cache[p]

    def arr():
        a = load(path(int(round(tracker.get_value()))))
        f = 0.0 if fin is None else float(np.clip(fin.get_value(), 0, 1))
        if f > 0:
            a = (1 - f) * a + f * load(final)
        return rgba(a)
    m = ImageMobject(arr())
    m.height = h
    m.move_to(center)
    m.add_updater(lambda mob, dt: setattr(mob, "pixel_array", arr()))
    return m


# ================================================================== ST01 Frontier: what one column means
class ST01_Frontier(Base):
    def construct(self):
        A, B = np.array([-5.25, 0.55, 0]), np.array([-1.55, 0.55, 0])
        side = 3.0
        k = ValueTracker(0)
        fin = ValueTracker(0)                              # 1 = the clean final image (after step 50)
        i0 = 37                                            # step k = 38

        def step_label():
            if fin.get_value() > 0.5:
                return tx("step 50 → final image", 24, AMB).next_to(left, DOWN, buff=0.2)
            return tx(f"step <i>k</i> = {int(round(k.get_value())) + 1} of 50", 24, AMB).next_to(left, DOWN, buff=0.2)

        def to_final():
            self.wait(0.4)
            self.play(fin.animate.set_value(1), run_time=0.8, rate_func=smooth)

        # ---- all three panels from the first frame; x_t plays steps 1..50, the middle map tracks the step
        self.step("xt")
        left = frames_player(side, A, k, fin=fin)
        lab_a = tx("noisy image " + XT_, 24).next_to(left, UP, buff=0.2)
        sl = always_redraw(step_label)
        m2 = ImageMobject(map2d_pixels(0))
        m2.height = side
        m2.move_to(B)
        m2.add_updater(lambda mob, dt: setattr(mob, "pixel_array", map2d_pixels(int(round(k.get_value())))))
        lab_b = VGroup(tx("SNR per 2D frequency", 24).next_to(m2, UP, buff=0.2),
                       tx("center: coarse · edge: fine", 20, GREY_B).next_to(m2, DOWN, buff=0.2))
        lab_b[0].set_y(lab_a.get_center()[1])
        sp = Spec(RUN, [3.05, 0.55, 0], 3.7, side, c=0.0)
        frame_c = Rectangle(width=sp.w, height=sp.h, stroke_color="#3A3A3A", stroke_width=1.5).move_to(sp.center)
        sp.set_pixels(only=(i0, -1))                       # empty spectrogram (ring <= -1: no pixel)
        lab_c = tx("spectrogram: one column per step", 24).next_to(sp.im, UP, buff=0.2)
        lab_c.set_y(lab_a.get_center()[1])
        cb = cbar_right(sp)
        ax = sp.axes(size=18, yt=(64, 128))
        keyg = key(["signal", "noise"]).move_to([-0.6, -2.55, 0])
        self.add(left, lab_a, sl, m2, lab_b, frame_c, sp.im, ax, lab_c, cb, keyg)
        self.play(k.animate.set_value(N - 1), run_time=3.5, rate_func=linear)
        to_final()

        # ---- one column = ring averages of the 2D SNR at one step
        self.step("ring")
        fin.set_value(0)
        k.set_value(i0)
        rad = ValueTracker(1.0)
        R = side / 2

        ring = always_redraw(lambda: Circle(radius=max(0.01, rad.get_value() / (NF / 2) * R), color=OURS, stroke_width=3)
                             .move_to(B))
        cell = always_redraw(lambda: Rectangle(width=sp.w / N, height=max(0.02, yfrac(rad.get_value(), 0) * sp.h),
                                               stroke_color=OURS, stroke_width=2.5)
                             .move_to(sp.P(i0 + 0.5, 0) + UP * yfrac(rad.get_value(), 0) * sp.h / 2))
        arr = always_redraw(lambda: Arrow(B + RIGHT * rad.get_value() / (NF / 2) * R * np.cos(0.5)
                                          + UP * rad.get_value() / (NF / 2) * R * np.sin(0.5),
                                          sp.P(i0 + 0.5, rad.get_value()), buff=0.05, stroke_width=3,
                                          color=OURS, tip_length=0.16, max_tip_length_to_length_ratio=0.08))
        note = tx("average over the ring at " + OM + " → one pixel of this step's column", 22, OURS).move_to([0.9, -1.85, 0])
        sp.im.add_updater(lambda m, dt: sp.set_pixels(only=(i0, rad.get_value())))
        self.add(ring, cell, arr, note)
        self.play(rad.animate.set_value(NF / 2), run_time=3.5, rate_func=linear)
        sp.im.clear_updaters()
        for m in (ring, cell, arr):
            m.clear_updaters()
        self.wait(0.4)
        self.remove(ring, arr, note)

        # ---- step through: each step's ring averages make its column
        self.step("sweep")
        self.remove(cell)
        k.set_value(0)
        colm = always_redraw(lambda: Rectangle(width=sp.w / N, height=sp.h, stroke_color=OURS, stroke_width=2)
                             .move_to(sp.P(int(round(k.get_value())) + 0.5, NF / 4, 0.0)))
        sp.im.add_updater(lambda m, dt: sp.set_pixels(upto=int(round(k.get_value()))))
        self.add(colm)
        self.play(k.animate.set_value(N - 1), run_time=6.0, rate_func=linear)
        sp.im.clear_updaters()
        colm.clear_updaters()
        self.remove(colm)
        to_final()

        # ---- the frontier: where SNR = delta; the edge of the red disc at each step
        self.step("frontier")
        fin.set_value(0)
        k.set_value(i0)
        fr = sp.frontier()
        self.play(Create(fr), run_time=1.0)
        f0 = FRONT[RUN][i0]
        circ = DashedVMobject(Circle(radius=f0 / (NF / 2) * R, color=BLACK, stroke_width=3).move_to(B), num_dashes=28)
        halo = Circle(radius=f0 / (NF / 2) * R, color=WHITE, stroke_width=6).move_to(B)
        dot = Dot(sp.P(i0 + 0.5, f0), radius=0.07, color=OURS)
        self.add(halo, circ, dot)
        self.remove(keyg)
        self.add(key(["signal", "noise", "frontier"]).move_to([-0.2, -2.55, 0]))
        self.wait(2.0)
        m2.clear_updaters()
        left.clear_updaters()


# ================================================================== ST02 Waste
class ST02_Waste(Base):
    def construct(self):
        self.step("nyquist")
        sp = Spec(RUN, [-1.7, 0.35, 0], 6.6, 4.6, c=0.0)
        ax = sp.axes()
        fr = sp.frontier()
        cb = cbar_right(sp, label=False)
        self.add(sp.im, ax, fr, cb)
        icons = VGroup()
        for f, n in ((32, 4), (64, 8), (128, 16)):
            side = 0.28 + 0.03 * n
            sq = VGroup(Square(side, stroke_color=GREY_B, stroke_width=1.5),
                        *[Line([-side / 2 + side * j / n, -side / 2, 0], [-side / 2 + side * j / n, side / 2, 0], stroke_width=0.8,
                               color=GREY_B) for j in range(1, n)],
                        *[Line([-side / 2, -side / 2 + side * j / n, 0], [side / 2, -side / 2 + side * j / n, 0], stroke_width=0.8,
                               color=GREY_B) for j in range(1, n)])
            sq.next_to(sp.P(N, f), RIGHT, buff=1.05)
            lab = tx(f"grid {2 * f}" + sup("2") + f" keeps {OM} ≤ {f}", 20, GREY_B).next_to(sq, RIGHT, buff=0.15)
            icons.add(VGroup(sq, lab))
        self.play(LaggedStart(*[FadeIn(i) for i in icons], lag_ratio=0.3), run_time=1.2)
        rule = VGroup(tx("Nyquist: a grid of side <i>n</i>", 22), tx("holds frequencies up to <i>n</i>/2", 22),
                      tx("tokens ∝ <i>n</i>" + sup("2") + " ∝ " + OM + sup("2") + ":", 22), tx("compute grows with tokens", 22)
                      ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).next_to(icons, DOWN, buff=0.5).align_to(icons, LEFT)
        self.add(rule)
        self.step("area")
        self.remove(*[m for g in icons for m in g.get_family()], icons, rule)
        th = ValueTracker(0.0)

        def upd(m, dt):
            c = th.get_value()
            sp.set_pixels(c=c)
            m.become(sp.frontier(c=c))
        fr.add_updater(upd)
        axg = always_redraw(lambda: sp.axes(c=th.get_value()))
        self.remove(ax)
        self.add(axg)
        note = tx("height ∝ compute per step: area = cost", 22, GREY_B).next_to(sp.im, UP, buff=0.18).align_to(sp.im, LEFT)
        self.play(th.animate.set_value(1.0), run_time=2.0)
        fr.clear_updaters()
        axg.clear_updaters()
        sp.c = 1.0
        self.add(note)
        self.step("fullres")
        full = sp.stairs(FULL_CEIL, FULL_C, 5)
        wf = sp.hatch(FRONT[RUN], FULL_CEIL)
        self.play(Create(full), run_time=0.6)
        self.play(FadeIn(wf), run_time=0.7)
        self.add(fr)
        lf = tx("full res · " + col("70.5 s", AMB), 24, FULL_C).next_to(sp.P(N, NF / 2), RIGHT, buff=1.05)
        kw = key(["waste", "frontier"]).next_to(sp.im, DOWN, buff=0.85).align_to(sp.im, LEFT)
        self.add(lf, kw)
        self.step("speed")
        self.play(FadeOut(wf), run_time=0.4)
        s3 = sp.stairs(S3_CEIL, SPEED_C, 5, halo=WHITE)
        ws = sp.hatch(FRONT[RUN], S3_CEIL)
        self.play(Create(s3), run_time=1.0)
        self.play(FadeIn(ws), run_time=0.6)
        self.add(fr, s3)
        cs = PM[RUN]["compute"]["speed3"]
        ls = VGroup(tx("SPEED-3", 24, SPEED_C), tx(f"{cs * 100:.0f}% of full-res compute", 20, AMB)).arrange(
            DOWN, aligned_edge=LEFT, buff=0.08).next_to(sp.P(N, 64), RIGHT, buff=1.05)
        self.add(ls)
        self.step("more_stages")
        ghosts = VGroup()
        for S in (4, 6, 8):
            ks = np.linspace(20, 44, S - 1).round().astype(int)
            sides = np.full(N, 64.0)
            for j, kk in enumerate(ks):
                sides[kk:] = 64 * 4 ** ((j + 1) / (S - 1))
            ghosts.add(sp.stairs(np.minimum(sides, NF) / 2, WHITE, 2).set_stroke(opacity=0.6))
        self.play(LaggedStart(*[Create(g) for g in ghosts], lag_ratio=0.5), run_time=1.6)
        self.add(tx("more stages: less waste,\nbut more hand-set choices", 22, GREY_B).next_to(ls, UP, buff=0.5)
                 .align_to(ls, LEFT))
        self.wait(1.5)


# ================================================================== ST03 Per-sample
class ST03_PerSample(Base):
    def construct(self):
        self.step("morph")
        order = [35, 50, 12, 58]          # smooth -> detailed
        sp = Spec(order[0], [1.35, 0.35, 0], 7.2, 4.4, c=1.0)
        ax = sp.axes()
        cb = cbar_right(sp)
        fr = sp.frontier(order[0])
        th = img(os.path.join(IMGD, f"ours_{order[0]}.jpg"), 3.0).move_to([-4.85, 0.75, 0])
        nm = tx(SHORT[order[0]], 26).next_to(th, DOWN, buff=0.2)

        def mark(idx):
            k0 = int(next(i for i in range(N) if FRONT[idx][i] >= 32))
            d = Dot(sp.P(k0 + 0.5, 32), radius=0.09, color=OURS).set_stroke(BLACK, 2, background=True)
            t = VGroup(tx(f"frontier reaches {OM} = 32", 22, WHITE), tx(f"at step <i>k</i> = {k0 + 1}", 22, OURS)
                       ).arrange(DOWN, buff=0.08).next_to(nm, DOWN, buff=0.15)
            return Group(d, t)

        def share(idx):
            yc, yf = yfrac(S3_CEIL, 1.0), yfrac(np.minimum(FRONT[idx], S3_CEIL), 1.0)
            return float((yc - yf).sum() / yc.sum())

        def waste(idx):
            return Group(sp.hatch(FRONT[idx], S3_CEIL),
                         tx(f"{share(idx) * 100:.0f}% of SPEED-3's compute is still noise", 22, WHITE)
                         .next_to(sp.im, DOWN, buff=0.75))
        mk = mark(order[0])
        wf = waste(order[0])
        s3 = sp.stairs(S3_CEIL, SPEED_C, 4, halo=WHITE)
        s3l = tx("SPEED-3: the same steps for every image", 22, SPEED_C).next_to(sp.im, UP, buff=0.15).align_to(sp.im, RIGHT)
        self.add(sp.im, ax, cb, wf, fr, s3, th, nm, mk, s3l)
        self.wait(1.2)
        for idx in order[1:]:
            th2 = img(os.path.join(IMGD, f"ours_{idx}.jpg"), 3.0).move_to(th.get_center())
            nm2 = tx(SHORT[idx], 26).next_to(th2, DOWN, buff=0.2)
            sp.set_pixels(idx=idx)
            self.play(Transform(fr, sp.frontier(idx)), FadeOut(th), FadeIn(th2),
                      FadeOut(nm), FadeIn(nm2), FadeOut(mk), FadeOut(wf), run_time=0.8)
            wf = waste(idx)
            self.add(wf)
            self.add(fr, s3)
            th, nm = th2, nm2
            mk = mark(idx)
            self.add(mk)
            self.wait(1.5)
        self.step("pair")
        self.clear_all()
        P = {}
        for j, idx in enumerate((LO, HI)):
            s = Spec(idx, [-3.55 + 6.15 * j, -0.05, 0], 5.0, 3.5, c=1.0)
            t = img(os.path.join(IMGD, f"ours_{idx}.jpg"), 1.45)
            t.move_to([s.left + 0.8, s.bottom + s.h - 0.8, 0])
            lab = tx(SHORT[idx] + (" · smooth" if idx == LO else " · detailed"), 26).next_to(s.im, UP, buff=0.2)
            P[idx] = s
            self.add(s.im, s.axes(size=18, ylab=(j == 0)), s.frontier(), t, lab)
        self.add(cbar_right(P[HI], size=16))
        self.step("same_speed")
        for idx, s in P.items():
            st = s.stairs(S3_CEIL, SPEED_C, 4, halo=WHITE)
            self.play(Create(st), run_time=0.7)
            self.add(s.hatch(FRONT[idx], S3_CEIL), s.frontier(), st)
            self.add(tx(f"{share(idx) * 100:.0f}% of SPEED-3's compute is still noise", 22, WHITE)
                     .next_to(s.im, DOWN, buff=0.75))
        self.add(tx("SPEED-3: the same steps for every image", 22, SPEED_C).move_to([-0.48, 2.75, 0]))
        self.wait(1.0)



# ================================================================== ST04 Tracing
class ST04_Tracing(Base):
    def construct(self):
        self.step("ladder")
        sp = Spec(RUN, [1.65, 0.45, 0], 6.2, 4.5, c=1.0)
        self.add(sp.im, sp.axes(), sp.frontier(), cbar_right(sp, gap=0.4))
        ticks = VGroup(*[Line(sp.P(N, f) + RIGHT * 0.05, sp.P(N, f) + RIGHT * 0.2, stroke_width=1.5, color=GREY_B)
                         for f in range(32, 129, 1)])
        self.play(LaggedStart(*[Create(t) for t in ticks], lag_ratio=0.01), run_time=1.0)
        cand = tx("any grid size, not only 2× jumps", 22, GREY_B).next_to(sp.im, UP, buff=0.15).align_to(sp.im, RIGHT)
        self.add(cand)
        self.step("grow")
        oc = ours_ceil(RUN)
        picks = [0, 35, 37, 41, 44, 49]
        k = ValueTracker(0)
        st_live = always_redraw(lambda: sp.stairs(oc, OURS, 5, upto=max(1, int(k.get_value()) + 1), halo=BLACK))
        self.add(st_live)
        thumbs = Group()
        for i in picks:
            g = grid_of(RUN, i)
            thumbs.add(img(xhat(RUN, i), 0.4 + 1.0 * (g - 64) / (256 - 64)))
        x = -6.9
        for m in thumbs:
            m.move_to([x + m.width / 2, -2.25 + m.height / 2, 0])
            x += m.width + 0.08
        labs = VGroup(*[tx(f"{grid_of(RUN, i)}²", 18, AMB).next_to(m, DOWN, buff=0.06) for m, i in zip(thumbs, picks)])
        prev = 0
        for j, i in enumerate(picks):
            self.play(k.animate.set_value(i), run_time=max(0.3, 0.06 * (i - prev)), rate_func=linear)
            self.add(Dot(sp.P(i + 0.5, oc[i]), radius=0.07, color=OURS).set_stroke(BLACK, 2, background=True))
            self.play(FadeIn(thumbs[j]), run_time=0.3)
            self.add(labs[j])
            prev = i
        st_live.clear_updaters()
        self.step("saved")
        self.remove(cand)
        sv = sp.hatch(oc, FULL_CEIL)
        self.play(FadeIn(sv), run_time=0.6)
        self.add(sp.stairs(FULL_CEIL, FULL_C, 4), st_live)
        m = PM[RUN]
        lab = tx("skipped: frequencies that are still noise", 22, WHITE).move_to(sp.P(19, 108))
        self.add(BackgroundRectangle(lab, color=BLACK, fill_opacity=0.75, buff=0.08), lab)
        self.add(tx(f"{m['t_ours']:.0f} s vs {m['t_full']:.0f} s full res", 24, AMB, bold=True).next_to(sp.im, UP, buff=0.15)
                 .align_to(sp.im, RIGHT),
                 tx(fmt_x(m["speedup"]) + " faster", 24, SPD_C, bold=True).next_to(sp.im, UP, buff=0.15)
                 .align_to(sp.im, LEFT))
        self.add(key(["ours", "full", "skipped", "frontier"], 20, direction=DOWN).move_to([-4.9, 1.6, 0]))
        self.wait(1.0)


# ================================================================== ST07 Each image, its own schedule
class ST07_Loop(Base):
    def construct(self):
        self.step("pair_loop")
        Ps = []
        for j, idx in enumerate((LO, HI)):
            s = Spec(idx, [-3.55 + 6.15 * j, -0.05, 0], 5.0, 3.5, c=1.0)
            Ps.append(s)
            t = img(os.path.join(IMGD, f"ours_{idx}.jpg"), 1.4).move_to([s.left + 0.75, s.bottom + s.h - 0.75, 0])
            self.add(s.im, s.axes(size=18, ylab=(j == 0)), s.frontier(), t,
                     s.stairs(S3_CEIL, SPEED_C, 2, dashed=True).set_stroke(opacity=0.8),
                     tx(SHORT[idx], 26).next_to(s.im, UP, buff=0.2))
        self.add(cbar_right(Ps[1], size=16))
        self.add(key(["ours", "speed", "skipped", "frontier"], 20).move_to([-0.48, 2.85, 0]))
        for s, idx in zip(Ps, (LO, HI)):
            st = s.stairs(ours_ceil(idx), OURS, 5, halo=BLACK)
            self.play(Create(st), run_time=1.4)
            self.add(s.hatch(ours_ceil(idx), FULL_CEIL), st)
            m = PM[idx]
            self.add(tx(f"{m['t_ours']:.1f} s · " + fmt_x(m["speedup"]) + " vs full res", 24, SPD_C, bold=True)
                     .next_to(s.im, DOWN, buff=0.75))
        self.step("gallery")
        self.clear_all()
        xs = np.linspace(-5.6, 5.6, len(GALLERY))
        for x, idx in zip(xs, GALLERY):
            s = Spec(idx, [x, 1.65, 0], 1.75, 1.35, c=1.0)
            t = img(os.path.join(IMGD, f"ours_{idx}.jpg"), 1.75).move_to([x, -0.3, 0])
            self.add(s.im, s.frontier(sw=1.5), s.stairs(ours_ceil(idx), OURS, 3, halo=BLACK), t,
                     tx(fmt_x(PM[idx]["speedup"]), 30, SPD_C, bold=True).move_to([x, -1.5, 0]),
                     tx(SHORT[idx], 18, GREY_B).move_to([x, -1.93, 0]))
        self.add(tx("smooth", 22, GREY_B).move_to([-5.6, 2.85, 0]), tx("detailed", 22, GREY_B).move_to([5.6, 2.85, 0]),
                 Arrow([-4.6, 2.85, 0], [4.6, 2.85, 0], color=GREY_B, stroke_width=2, buff=0))
        self.add(tx("speedup vs full resolution, same prompt and seed", 20, DIM).move_to([0, -2.35, 0]),
                 key(["signal", "noise", "frontier", "ours"], 18).move_to([0, -2.82, 0]))
        self.wait(1.5)


# ================================================================== ST08 Results
class ST08_Results(Base):
    def construct(self):
        self.step("spread")
        rows = META["sets"]["cinematic"]["rows"]
        sp = sorted(rows, key=lambda r: r["speedup"])
        lo_x, hi_x = 2.5, 8.0
        X = lambda v: -6.0 + 12.0 * (v - lo_x) / (hi_x - lo_x)            # noqa: E731
        base_y, th = -1.9, 0.3
        bins = {}
        g = Group()
        for r in sp:
            b = int((r["speedup"] - lo_x) // 0.5)
            kk = bins.get(b, 0)
            bins[b] = kk + 1
            x = X(lo_x + 0.5 * b + 0.25) + (kk % 3 - 1) * (th + 0.02)
            y = base_y + th / 2 + (kk // 3) * (th + 0.02)
            g.add(img(os.path.join(IMGD, f"thumb_{r['idx']}.jpg"), th).move_to([x, y, 0]))
        axl = Line([X(lo_x), base_y - 0.05, 0], [X(hi_x), base_y - 0.05, 0], color=GREY_B, stroke_width=2)
        tk = VGroup(*[tx(f"{v}×", 22, SPD_C).next_to([X(v), base_y - 0.05, 0], DOWN, buff=0.12) for v in (3, 4, 5, 6, 7, 8)])
        self.add(axl, tk, tx("speedup vs full resolution, one image per prompt", 22, GREY_B).move_to([0, base_y - 0.95, 0]))
        self.play(LaggedStart(*[FadeIn(m) for m in g], lag_ratio=0.01), run_time=2.0)
        spd = [r["speedup"] for r in rows]
        med = float(np.median(spd))
        ml = DashedLine([X(med), base_y, 0], [X(med), 2.0, 0], color=WHITE, stroke_width=2)
        self.add(ml, tx(f"median {med:.1f}×", 24, WHITE).next_to(ml, UP, buff=0.1))
        self.add(tx(f"{min(spd):.1f}× to {max(spd):.1f}× faster, with no setting changed", 30, bold=True).move_to([0, 2.95, 0]))
        self.step("styles")
        self.clear_all()
        sets = [("lineart", 17, "line art"), ("anime", 0, "anime"), ("pexels", 0, "product photo")]
        sty = {s: {r["idx"]: r for r in META["sets"][s]["rows"]} for s, _, _ in sets}
        for j, (s, i, nm) in enumerate(sets):
            x = -4.4 + 4.4 * j
            a = img(os.path.join(IMGD, f"{s}_full_{i}.jpg"), 2.0).move_to([x - 1.05, 0.5, 0])
            b = img(os.path.join(IMGD, f"{s}_ours_{i}.jpg"), 2.0).move_to([x + 1.05, 0.5, 0])
            r = sty[s][i]
            self.add(a, b, tx(nm, 26, bold=True).move_to([x, 2.05, 0]),
                     tx("full res", 20, GREY_B).next_to(a, DOWN, buff=0.12), tx("ours", 20, OURS).next_to(b, DOWN, buff=0.12),
                     tx(fmt_x(r["speedup"]) + " faster", 30, SPD_C, bold=True).move_to([x, -1.35, 0]))
        allsp = [r["speedup"] for s, _, _ in sets for r in META["sets"][s]["rows"]]
        self.add(tx(f"smooth styles: {min(allsp):.1f}× to {max(allsp):.1f}× faster than full resolution", 22, DIM)
                 .move_to([0, -2.3, 0]))
        self.step("power")
        self.clear_all()
        dt = Z["dec_t"]
        ax = LAx([0.4, 0.35, 0], 8.0, 3.8, (0, 10), (0, 20))
        bars = VGroup(*[Rectangle(width=0.62, height=ax.c2p(0, t)[1] - ax.c2p(0, 0)[1], stroke_width=0, fill_color=OURS,
                                  fill_opacity=0.85).move_to(ax.c2p(kk + 0.5, t / 2)) for kk, t in enumerate(dt)])
        self.add(ax, tx("image detail, from smoothest to most detailed (tenths)", 22, GREY_B).next_to(ax, DOWN, buff=0.6),
                 tx("time per image (s)", 22, GREY_B).next_to(ax, UP, buff=0.15).align_to(ax, LEFT),
                 VGroup(*[tx(str(v), 20, GREY_B).next_to(ax.c2p(0, v), LEFT, buff=0.1) for v in (0, 10, 20)]))
        gs = [grow_bar(b, DOWN, 0.5) for b in bars]
        self.play(LaggedStart(*[q[0] for q in gs], lag_ratio=0.08), run_time=1.4)
        self.remove(*[q[1] for q in gs])
        self.add(bars)
        self.add(tx("6.45×", 30, SPD_C, bold=True).next_to(bars[0], UP, buff=0.15).align_to(bars[0], LEFT)
                 .set_y(bars[1].get_top()[1] + 0.3),
                 tx("3.95×", 30, SPD_C, bold=True).next_to(bars[-1], UP, buff=0.15),
                 tx("smoothest 10%", 20, GREY_B).next_to(bars[0], DOWN, buff=0.1),
                 tx("most detailed 10%", 20, GREY_B).next_to(bars[-1], DOWN, buff=0.1))
        self.add(tx("speedup vs full resolution", 20, DIM).move_to([0, -2.75, 0]))
        self.step("bars")
        self.clear_all()
        data = [("full res", 70.5, FULL_C), ("SPEED-2", 28.98, "#B0BEC5"), ("SPEED-3", 24.9, "#B0BEC5"),
                ("ours", 15.1, OURS)]
        x0, sc = -3.2, 8.4 / 70.5
        for j, (nm, t, c) in enumerate(data):
            y = 1.7 - 1.05 * j
            self.add(tx(nm, 26, c, bold=(nm == "ours")).move_to([x0 - 0.25, y, 0]).align_to([x0 - 0.25, 0, 0], RIGHT))
            bar = Rectangle(width=t * sc, height=0.55, stroke_width=0, fill_color=c, fill_opacity=0.9)
            bar.move_to([x0 + t * sc / 2, y, 0])
            an, st_ = grow_bar(bar, LEFT, 0.4)
            self.play(an)
            self.remove(st_)
            self.add(bar)
            self.add(tx(f"{t:.1f} s", 24, AMB).next_to(bar, RIGHT, buff=0.15))
        self.add(tx("4.68× vs full res", 32, SPD_C, bold=True).move_to([2.6, -2.0, 0]),
                 tx("1.65× vs SPEED-3", 32, SPD_C, bold=True).move_to([-2.6, -2.0, 0]),
                 tx("average time per image", 20, DIM).move_to([0, -2.65, 0]))
        self.wait(1.5)
