"""Spectral Tracing concept clips C5 and C8, v1 (2026-12-06). Storyboard: social/concepts_storyboard.md.

C5_Band        A toy song (numpy: bass from 0 s, chords from 2.5 s, hi-hats from 5 s, 8 s at 16 kHz) as a spectrogram
               (time across, frequency up, the paper's RdBu_r look; white = the quiet threshold). Recorder 1 records the
               whole range (up to 8 kHz) from 0 s: the part above the highest active instrument is hatched as wasted.
               Recorder 2 raises its sample rate as instruments enter (amber staircase just above the active band).
               Both sample counts run live. Then the song's spectrogram morphs into the climber's image spectrogram
               (cinematic 14, linear frequency axis as in M2): the band edge becomes the spectral frontier, the amber
               staircase becomes our real traced latent edge (n/2), the full range becomes full resolution. An analogy
               only: nothing is said about audio results.
C8_Coastlines  Every image with a real final latent spectrum on disk (N counted live, 24): the 7 capture prompts
               (data/sfs_v3.npz P_<idx>) and the project page's 19 example images (project_website_viz viz_data.js,
               samples[].P; 50 and 58 are in both and are drawn once, from sfs_v3). Each thumbnail becomes its own
               spectrogram and its spectral frontier is traced over the 50 steps; then the frontiers leave the tiles and
               fly into one bundle on shared axes (step across, frequency up), coloured by band power.

Numbers and data:
- SNR of ring w at step k = (1 - sigma_k)^2 P[w] / sigma_k^2 with the paper's shared 2K sigmas; frontier = the last ring of
  the run of rings with SNR > delta = 0.01 counted up from ring 1 (project_website_viz/README.md, Definitions).
- C8 colour = grad_col (copied from x_explainers_v6.py, E10_Schedules v6c) of the image's band power rank in the same
  1000 band powers E10 uses (data/dist_atv2/all.npz), so each image gets the colour E10 would give it. Band power = mean
  ln P over rings 32..128 of the VAE-encoded final image (viz_data.js band). The 5 capture prompts without an encode use
  their sfs_v3 latent spectrum plus the offset measured on prompts 50 and 58, which have both (+0.144 in ln P; the page
  README notes that re-encoded spectra read 15 to 25% higher).
- C5: every count is computed from the drawn toy (frame-wise band edge = highest STFT bin above -60 dB of the peak, max
  over the past 0.25 s); full = 16,000 samples/s x 8 s; rising rate = 2 x its top frequency, summed over time. Image side: our
  traced latent sides (sfs_v3 ours_14: 64 -> 256, so 1,024 -> 16,384 tokens) and the measured speedup (sfs_v3.json
  speedup of prompt 14, full res 70.5 s / ours 13.2 s).

    ./render_clips.sh l x_concepts_d_v1.py C5_Band C8_Coastlines     (480p15)   or h (1080p60, copied to clips/)
"""
import os
import sys

SOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SOC)
from x_clips_v6 import *            # noqa: E402,F401,F403  (helpers, Spec, data, waste_pixels, ...)
from x_clips_v6 import SOC          # noqa: E402,F811

NAME = os.path.splitext(os.path.basename(__file__))[0]
os.makedirs(os.path.join(SOC, "media", "images", NAME), exist_ok=True)
for _q in ("480p15", "1080p60"):
    os.makedirs(os.path.join(SOC, "media", "videos", NAME, _q, "partial_movie_files"), exist_ok=True)

# ------------------------------------------------------------------ E10's gradient (copied from x_explainers_v6.py v6c)
GRAD = ["#2FA4FF", "#8C7CFF", "#E455F0", "#FF3D6E", "#FF3333"]   # v6c: smooth (blue) -> detailed (red), all bright


def grad_col(q):
    """v6c: band power rank q in [0, 1] -> a continuous colour along GRAD (linear between stops)."""
    x = float(np.clip(q, 0, 1)) * (len(GRAD) - 1)
    i = min(int(x), len(GRAD) - 2)
    return interpolate_color(ManimColor(GRAD[i]), ManimColor(GRAD[i + 1]), x - i)


def grad_bar(w=2.4, h=0.2, n=80):
    return VGroup(*[Rectangle(width=w / n, height=h, stroke_width=1, stroke_color=grad_col(q), fill_opacity=1, fill_color=grad_col(q))
                    for q in np.linspace(0, 1, n)]).arrange(RIGHT, buff=0)      # same-colour stroke hides the seams


def hatch_cols(lo, hi, upto=1.0, H=720, period=11, width=3):
    """paper-style wasted area (see-through grey under black '/' hatching) where lo[c] < y <= hi[c]; lo, hi = height
    fractions per pixel column (len = image width); only columns left of upto (a fraction of the width)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    W = len(lo)
    y = np.linspace(1, 0, H)[:, None]
    X, Y = np.meshgrid(np.arange(W), np.arange(H))
    stripe = ((X + Y) % period) < width
    m = (y > lo[None]) & (y <= hi[None]) & (hi[None] > lo[None] + 1e-4)
    m[:, int(round(upto * W)):] = False
    out = np.zeros((H, W, 4), np.uint8)
    out[m, :3] = WASTE_GREY
    out[m, 3] = int(255 * WASTE_A)
    out[m & stripe] = (0x1A, 0x1A, 0x1A, 255)
    return out


def stair_pts(o, w, h, ys):
    """corner points of a step line: ys[c] (height fraction) holds over column c of len(ys) equal columns."""
    M = len(ys)
    pts = [o + np.array([0, ys[0] * h, 0])]
    for c in range(1, M):
        if abs(ys[c] - ys[c - 1]) > 1e-6:
            x = o[0] + c / M * w
            pts += [np.array([x, o[1] + ys[c - 1] * h, 0]), np.array([x, o[1] + ys[c] * h, 0])]
    pts.append(o + np.array([w, ys[-1] * h, 0]))
    return pts


def poly(pts, color, sw, op=1.0):
    return VMobject(stroke_color=color, stroke_width=sw, stroke_opacity=op).set_points_as_corners(pts)


# ================================================================== C5: a toy song
SR, DUR = 16000, 8.0
NFFT, HOP = 1024, 256
THR_DB = -60.0                    # "quiet" threshold: the white of the colour map (the analogue of delta)
T_CH, T_HH = 2.5, 5.0             # chords and hi-hats enter (s)
CW = 800                          # pixel columns of the time axis


def toy_song():
    """8 s of a synthetic track at 16 kHz: bass (partials up to 700 Hz) from 0 s, chords (partials up to 2.6 kHz) from
    2.5 s, hi-hats (noise above 2.5 kHz) from 5 s, over a faint hiss."""
    rng = np.random.default_rng(0)
    t = np.arange(int(SR * DUR)) / SR
    y = 1e-4 * rng.standard_normal(len(t))
    beat = 0.5
    for j, f0 in enumerate([55.0, 55.0, 65.41, 73.42] * 4):            # one bass note per beat (A1 A1 C2 D2)
        seg = (t >= j * beat) & (t < (j + 1) * beat)
        tt = t[seg] - j * beat
        env = np.minimum(1, tt / 0.02) * np.minimum(1, (beat - tt) / 0.02) * np.exp(-tt * 2.0)
        y[seg] += 0.5 * env * sum(np.sin(2 * np.pi * f0 * k * tt) / k for k in range(1, int(700 / f0) + 1))
    chords = [[220.0, 261.63, 329.63], [174.61, 220.0, 261.63], [261.63, 329.63, 392.0], [196.0, 246.94, 293.66]]
    L = (DUR - T_CH) / 4
    for j, ch in enumerate(chords):                                      # Am F C G
        t0 = T_CH + j * L
        seg = (t >= t0) & (t < t0 + L)
        tt = t[seg] - t0
        env = np.minimum(1, tt / 0.04) * np.minimum(1, (L - tt) / 0.04) * (0.6 + 0.4 * np.exp(-tt * 1.5))
        for f0 in ch:
            y[seg] += 0.18 * env * sum(np.sin(2 * np.pi * f0 * k * tt) / k ** 0.8 for k in range(1, int(2600 / f0) + 1))
    noise = rng.standard_normal(len(t))
    F = np.fft.rfft(noise)
    fr = np.fft.rfftfreq(len(t), 1 / SR)
    F[(fr < 2500) | (fr > 7950)] = 0
    hh = np.fft.irfft(F, len(t))
    hh /= hh.std()
    for j in range(int((DUR - T_HH) / 0.125)):                           # eighth-note hats
        t0 = T_HH + j * 0.125
        seg = (t >= t0) & (t < t0 + 0.125)
        tt = t[seg] - t0
        y[seg] += 0.12 * hh[seg] * np.minimum(1, tt / 0.003) * np.exp(-tt / 0.045)
    return y


def song_spec():
    """power spectrogram in dB of the peak [frames, bins], the band edge per frame (Hz), the frame times (s)."""
    y = toy_song()
    win = np.hanning(NFFT)
    nfr = 1 + (len(y) - NFFT) // HOP
    S = np.array([np.abs(np.fft.rfft(win * y[i * HOP:i * HOP + NFFT])) ** 2 for i in range(nfr)])
    db = 10 * np.log10(np.maximum(S / S.max(), 1e-14))
    fr = np.fft.rfftfreq(NFFT, 1 / SR)
    act = db > THR_DB
    edge = np.array([fr[np.nonzero(a)[0].max()] if a.any() else 0.0 for a in act])
    k = int(round(0.25 * SR / HOP))                                      # max over the past 0.25 s (hat decays)
    edge = np.array([edge[max(0, i - k):i + 1].max() for i in range(nfr)])
    tc = (np.arange(nfr) * HOP + NFFT / 2) / SR
    return db, edge, tc


def song_px(db, H=360):
    """RGBA, frequency rows (8 kHz at the top) x CW time columns, RdBu_r centred on the threshold (20 dB = one decade
    of the paper's log10 SNR scale, as 10 log10 of power ratios)."""
    nb = db.shape[1]
    rows = np.clip(np.round(np.linspace(1, 0, H) * (nb - 1)), 0, nb - 1).astype(int)
    cols = np.clip(np.round((np.arange(CW) + 0.5) / CW * DUR * SR / HOP - NFFT / (2 * HOP)), 0, db.shape[0] - 1).astype(int)
    v = LD + (db[cols][:, rows].T - THR_DB) / 15.0
    return rgba(snr_rgb(v))


def climber_px(H=360):
    """the climber's spectrogram (linear frequency, as M2) at the same pixel size as song_px."""
    a = snr_rgb(LS[RUN][:, np.clip(np.round(np.linspace(1, 0, H) * (NF // 2)), 1, NF // 2).astype(int)].T)
    return rgba(np.repeat(a, CW // N, axis=1))


class C5_Band(Scene):
    """A toy song's spectrogram; a full-rate recorder wastes the empty top of the range (hatched); a recorder whose rate
    rises as instruments enter does not; the same picture morphs into the climber's spectrogram with our amber trace."""

    def construct(self):
        db, edge, tc = song_spec()
        NYQ = SR / 2
        colt = (np.arange(CW) + 0.5) / CW * DUR                     # time of each pixel column
        e_col = np.interp(colt, tc, edge) / NYQ                       # band edge (height fraction) per column
        top = np.minimum(NYQ, np.ceil((np.maximum.accumulate(np.interp(colt, tc, edge)) + 150) / 500) * 500) / NYQ
        dtc = DUR / CW
        full_n = SR * DUR                                             # 128,000
        cum_full = np.cumsum(np.full(CW, SR * dtc))
        cum_rise = np.cumsum(2 * top * NYQ * dtc)
        rise_n = cum_rise[-1]
        w_full = 1 - float((e_col * NYQ * 2 * dtc).sum()) / full_n    # share of the full recorder's samples above the band
        w_rise = float(((top - np.minimum(e_col, top)) * NYQ * 2 * dtc).sum()) / rise_n

        # image side
        f_img = np.repeat(np.minimum(FRONT[RUN], NF // 2) / (NF // 2), CW // N)
        o_img = np.repeat(np.asarray(Z["ours_14"], float) / NF, CW // N)
        sides = np.asarray(Z["ours_14"], int)
        spd = float(PM[RUN]["speedup"])

        # ---- panel
        PC, PW, PH = np.array([-2.0, 0.25, 0]), 7.2, 4.5
        o = PC - np.array([PW / 2, PH / 2, 0])
        A_px, B_px = song_px(db).astype(float), climber_px().astype(float)
        mt = ValueTracker(0.0)                                        # morph song -> image
        spec = ImageMobject(A_px.astype(np.uint8))
        spec.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        spec.stretch_to_fit_width(PW)
        spec.stretch_to_fit_height(PH)
        spec.move_to(PC)
        frame = Rectangle(width=PW, height=PH, stroke_color="#3A3A3A", stroke_width=1.5).move_to(PC)

        def P(xf, yf):
            return o + np.array([xf * PW, yf * PH, 0])

        def yt(labels):
            g = VGroup()
            for yf, s in labels:
                p = P(0, yf)
                g.add(Line(p, p + LEFT * 0.1, stroke_width=1.5, color=GREY_B), tx(s, 20, GREY_B).next_to(p + LEFT * 0.1, LEFT, buff=0.08))
            return g
        yt_a = yt([(0.0, "0"), (0.5, "4 kHz"), (1.0, "8 kHz")])
        ylab = tx("frequency →", 22, GREY_B).rotate(PI / 2).next_to(frame, LEFT, buff=0.95)
        ent = VGroup()
        for tt, s in ((0.0, "bass"), (T_CH, "+ chords"), (T_HH, "+ hi-hats")):
            p = P(tt / DUR, 0)
            ent.add(Line(p, p + DOWN * 0.12, stroke_width=2, color=GREY_B),
                    tx(s, 20, GREY_B).next_to(p + DOWN * 0.12, DOWN, buff=0.06).align_to(p, LEFT).shift(RIGHT * 0.04))
        xlab = tx("time →", 22, GREY_B).move_to(P(0.5, 0) + DOWN * 0.78)
        title = VGroup(tx("a song", 26), tx("toy", 18, DIM)).arrange(RIGHT, buff=0.18, aligned_edge=DOWN).next_to(frame, UP, buff=0.2)

        # ---- right column: the two recorders, counts with their total from the first frame
        RX = 4.55

        def row(y, swatch, name):
            sw = swatch.copy()
            lab = tx(name, 26, WHITE, bold=True)
            return VGroup(sw, lab).arrange(RIGHT, buff=0.18).move_to([RX, y, 0])
        sw_full = Line(LEFT * 0.22, RIGHT * 0.22, color=WHITE, stroke_width=5)
        sw_rise = Line(LEFT * 0.22, RIGHT * 0.22, color=OURS, stroke_width=5)
        r1 = row(2.15, sw_full, "full sample rate")
        r2 = row(0.05, sw_rise, "rising sample rate")
        n1, n2 = ValueTracker(0), ValueTracker(0)
        c1 = always_redraw(lambda: tx(f"{int(round(n1.get_value())):,} of {int(full_n):,} samples", 22, AMB).next_to(r1, DOWN, buff=0.2))
        c2 = always_redraw(lambda: tx(f"{int(round(n2.get_value())):,} of {int(full_n):,} samples", 22, AMB).next_to(r2, DOWN, buff=0.2))

        self.add(spec, frame, yt_a, ylab, ent, xlab, title, r1, r2, c1, c2)
        self.wait(1.8)

        # ---- recorder 1: the whole range from 0 s; the empty top is hatched as the playhead passes
        ph = ValueTracker(0.0)
        hlo, hhi = ValueTracker(0.0), ValueTracker(0.0)              # 0 = song arrays, 1 = image arrays (morph)
        lo_a, hi_a = e_col.copy(), np.ones(CW)
        state = {"hi": hi_a, "rise_upto": 0.0}

        def hatch_now():
            a = mt.get_value()
            lo = (1 - a) * lo_a + a * f_img
            hi_s = state["hi"].copy()
            if state["rise_upto"] > 0:
                c = int(round(state["rise_upto"] * CW))
                hi_s[:c] = top[:c]
            hi = (1 - a) * hi_s + a * o_img
            return hatch_cols(lo, hi, upto=1.0 if a > 0 else ph.get_value())
        hat = ImageMobject(hatch_cols(lo_a, hi_a, 0.0))
        hat.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        hat.stretch_to_fit_width(PW)
        hat.stretch_to_fit_height(PH)
        hat.move_to(PC)
        hat.add_updater(lambda m, dt: setattr(m, "pixel_array", hatch_now()))
        topl = always_redraw(lambda: Line(P(0, 1), P(max(1e-3, ph.get_value()), 1), color=WHITE, stroke_width=5))
        head = always_redraw(lambda: Line(P(ph.get_value(), 0), P(ph.get_value(), 1), color=WHITE, stroke_width=2.5))
        n1.add_updater(lambda m, dt: m.set_value(cum_full[min(CW - 1, int(ph.get_value() * CW))] if ph.get_value() > 0 else 0))
        self.add(hat, topl, head, n1)
        self.play(ph.animate.set_value(1.0), run_time=2.6, rate_func=linear)
        n1.clear_updaters()
        n1.set_value(full_n)
        hat.clear_updaters()
        topl.clear_updaters()
        self.remove(head)
        wl1 = tx(f"{w_full * 100:.0f}% of them wasted", 22, GREY_B).next_to(c1, DOWN, buff=0.14)
        wtag = tx("wasted", 30, WHITE, bold=True).set_stroke(BLACK, 5, background=True).move_to(P(0.3, 0.7))
        self.add(wl1, wtag)
        self.wait(1.6)

        # ---- recorder 2: the rate rises as instruments enter; the hatch above its top goes away as it passes
        self.remove(wtag)
        ph2 = ValueTracker(0.0)
        amber = always_redraw(lambda: poly(stair_pts(o, PW * max(1e-3, ph2.get_value()),
                                                     PH, top[:max(1, int(round(ph2.get_value() * CW)))]), OURS, 5))

        def hupd(m, dt):
            state["rise_upto"] = ph2.get_value()
            m.pixel_array = hatch_now()
        hat.add_updater(hupd)
        head2 = always_redraw(lambda: Line(P(ph2.get_value(), 0), P(ph2.get_value(), 1), color=OURS, stroke_width=2.5))
        n2.add_updater(lambda m, dt: m.set_value(cum_rise[min(CW - 1, int(ph2.get_value() * CW))] if ph2.get_value() > 0 else 0))
        self.add(amber, head2, n2)
        self.play(ph2.animate.set_value(1.0), run_time=2.6, rate_func=linear)
        n2.clear_updaters()
        n2.set_value(rise_n)
        hat.clear_updaters()
        amber.clear_updaters()
        self.remove(head2)
        wl2 = tx(f"{w_rise * 100:.0f}% of them wasted", 22, GREY_B).next_to(c2, DOWN, buff=0.14)
        self.add(wl2)
        self.wait(1.8)

        # ---- the same picture for an image: song -> the climber's spectrogram, band edge -> frontier, amber -> ours
        self.remove(wl1, wl2, ent)
        c1.clear_updaters()
        c2.clear_updaters()
        top_a = top.copy()
        spec.add_updater(lambda m, dt: setattr(m, "pixel_array", ((1 - mt.get_value()) * A_px + mt.get_value() * B_px).astype(np.uint8)))
        hat.add_updater(lambda m, dt: setattr(m, "pixel_array", hatch_now()))
        amber.add_updater(lambda m, dt: m.become(poly(stair_pts(o, PW, PH, (1 - mt.get_value()) * top_a + mt.get_value() * o_img), OURS, 5)))
        self.play(mt.animate.set_value(1.0), FadeOut(xlab), run_time=1.8, rate_func=smooth)
        for m in (spec, hat, amber):
            m.clear_updaters()
        thumb = img(os.path.join(IMGD, f"ours_{RUN}.jpg"), 1.4)
        self.remove(yt_a, title, r1, r2, c1, c2)
        yt_b = yt([(0.0, "0"), (0.5, "64"), (1.0, "128")])
        xlab2 = tx("step →", 22, GREY_B).move_to(P(0.5, 0) + DOWN * 0.3)
        title2 = tx("an image", 26).next_to(frame, UP, buff=0.2)
        r1b = row(2.15, sw_full, "full resolution")
        r2b = row(0.05, sw_rise, "Spectral Tracing")
        c1b = tx(f"{TOK(NF):,} tokens every step", 22, AMB).next_to(r1b, DOWN, buff=0.2)
        c2b = tx(f"{TOK(sides.min()):,} → {TOK(sides.max()):,} tokens", 22, AMB).next_to(r2b, DOWN, buff=0.2)
        thumb.move_to([RX, -2.25, 0])
        self.add(yt_b, xlab2, title2, r1b, r2b, c1b, c2b)
        self.play(FadeIn(thumb), run_time=0.5)
        self.wait(1.0)
        sp = tx(f"{spd:.1f}× faster than full res", 24, SPD_C, bold=True).next_to(c2b, DOWN, buff=0.22)
        self.add(sp)
        self.wait(2.6)


# ================================================================== C8: every image, its own frontier
VIZ_JS = "/home/bchao/wavelet-diffusion/project_website_viz/static/viz"
CAPS = [14, 50, 12, 35, 58, 99, 54]


def _front_run(P):
    """frontier per step: the last ring of the run of rings with SNR > delta, counted up from ring 1."""
    P = np.asarray(P, float).copy()
    P[NF // 2] = P[NF // 2 - 1]
    snr = (1 - SIGMA[:, None]) ** 2 * P[None] / SIGMA[:, None] ** 2
    out = np.zeros(N)
    for k in range(N):
        w = 0
        while w < NF // 2 and snr[k, w + 1] > DELTA:
            w += 1
        out[k] = w
    return out


def _images():
    """[(key, thumb path, P, band)] for every image with a real final latent spectrum, sorted smooth -> detailed."""
    s = open(os.path.join(VIZ_JS, "viz_data.js")).read()
    viz = json.loads(s[s.index("{"):s.rindex("}") + 1])["samples"]
    vb = {x["id"]: x for x in viz}
    # offset between the encoded-image band (viz) and the sfs_v3 latent band, measured where both exist (50, 58)
    lb = lambda P: float(np.log(np.asarray(P, float)[32:NF // 2 + 1]).mean())   # noqa: E731
    off = float(np.mean([vb[f"cin-{i}"]["band"] - lb(Z[f"P_{i}"]) for i in (50, 58)]))
    out = []
    for i in CAPS:
        band = vb[f"cin-{i}"]["band"] if f"cin-{i}" in vb else lb(Z[f"P_{i}"]) + off
        out.append((f"cap-{i}", os.path.join(IMGD, f"ours_{i}.jpg"), np.asarray(Z[f"P_{i}"], float), band))
    for x in viz:
        if x["id"] in ("cin-50", "cin-58"):
            continue
        out.append((x["id"], os.path.join(VIZ_JS, "samples", f"{x['id']}.jpg"), np.asarray(x["P"], float), float(x["band"])))
    return sorted(out, key=lambda r: r[3]), off


def tile_spec_px(P, H=150, colw=3):
    P = np.asarray(P, float).copy()
    P[NF // 2] = P[NF // 2 - 1]
    with np.errstate(divide="ignore"):
        ls = np.log10(np.maximum((1 - SIGMA[:, None]) ** 2 * P[None] / SIGMA[:, None] ** 2, 1e-12))
    a = snr_rgb(ls[:, np.clip(np.round(np.linspace(1, 0, H) * (NF // 2)), 1, NF // 2).astype(int)].T)
    return rgba(np.repeat(a, colw, axis=1))


class C8_Coastlines(Scene):
    """Every image with a real spectrum: thumbnails -> their spectrograms -> each frontier traced -> one bundle."""

    def construct(self):
        ims, _ = _images()
        n = len(ims)
        b1000 = np.sort(np.load(os.path.join(SOC, "data", "dist_atv2", "all.npz"))["band"])
        qs = [np.searchsorted(b1000, r[3]) / (len(b1000) - 1) for r in ims]
        cols_ = [grad_col(q) for q in qs]
        fronts = [_front_run(r[2]) for r in ims]

        NC, NR, S, G = 8, 3, 1.42, 0.24
        GW, GH = NC * S + (NC - 1) * G, NR * S + (NR - 1) * G
        GC = np.array([0, 0.45, 0])
        cen = [GC + np.array([-GW / 2 + S / 2 + (j % NC) * (S + G), GH / 2 - S / 2 - (j // NC) * (S + G), 0]) for j in range(n)]

        th_px = [to_rgba(load_px(r[1], 150)).astype(float) for r in ims]
        sp_px = [tile_spec_px(r[2]).astype(float) for r in ims]
        tiles = Group()
        for j in range(n):
            m = ImageMobject(th_px[j].astype(np.uint8))
            m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
            m.height = S
            m.move_to(cen[j])
            tiles.add(m)
        bars = VGroup(*[Rectangle(width=S, height=0.06, stroke_width=0, fill_color=cols_[j], fill_opacity=1)
                        .move_to(cen[j] + DOWN * (S / 2 + 0.09)) for j in range(n)])
        cnt = tx(f"{n} images", 26, AMB, bold=True)
        key0 = VGroup(tx("smooth", 22, grad_col(0), bold=True), grad_bar(2.0, 0.18), tx("detailed", 22, grad_col(1), bold=True)) \
            .arrange(RIGHT, buff=0.12)
        foot = VGroup(cnt, key0).arrange(RIGHT, buff=0.8).move_to([0, GC[1] - GH / 2 - 0.75, 0])
        self.add(tiles, bars, foot)
        self.wait(1.6)

        # ---- each image becomes its spectrogram (step across, frequency up)
        a = ValueTracker(0.0)

        def blend(m, dt, j):
            v = a.get_value()
            m.pixel_array = ((1 - v) * th_px[j] + v * sp_px[j]).astype(np.uint8)
        for j, m in enumerate(tiles):
            m.add_updater(lambda m, dt, j=j: blend(m, dt, j))
        self.play(a.animate.set_value(1.0), run_time=1.0, rate_func=smooth)
        for m in tiles:
            m.clear_updaters()
        self.wait(0.3)

        # ---- the frontier of each, traced over the steps at once
        k = ValueTracker(0.0)

        def tline(j, upto, color=None, sw=2.6):
            o = cen[j] - np.array([S / 2, S / 2, 0])
            ys = np.minimum(fronts[j][:upto], NF // 2) / (NF // 2)
            pts = stair_pts(o, S * upto / N, S, np.repeat(ys, 1))
            if color is None:
                return VGroup(poly(pts, WHITE, sw + 2.4), poly(pts, BLACK, sw))
            return poly(pts, color, sw + 0.6)
        tr = always_redraw(lambda: VGroup(*[tline(j, max(1, int(round(k.get_value())))) for j in range(n)]))
        self.add(tr)
        self.play(k.animate.set_value(N), run_time=2.6, rate_func=linear)
        tr.clear_updaters()
        self.wait(1.2)

        # ---- the frontiers leave their tiles (now coloured by band power) and fly into one bundle
        col_lines = VGroup(*[tline(j, N, cols_[j]) for j in range(n)])
        self.play(FadeOut(tiles), FadeOut(bars), ReplacementTransform(tr, col_lines), run_time=0.8)
        o2, W2, H2 = np.array([-4.3, -2.35, 0]), 8.6, 4.9
        ax = VGroup(Line(o2, o2 + RIGHT * W2, color=GREY_B, stroke_width=2), Line(o2, o2 + UP * H2, color=GREY_B, stroke_width=2))
        ticks = VGroup()
        for s_, xf in (("1", 0.5 / N), ("50", (N - 0.5) / N)):
            p = o2 + RIGHT * xf * W2
            ticks.add(tx(s_, 20, GREY_B).next_to(p, DOWN, buff=0.1))
        for s_, yf in (("64", 0.5), ("128", 1.0)):
            p = o2 + UP * yf * H2
            ticks.add(Line(p, p + LEFT * 0.1, stroke_width=1.5, color=GREY_B), tx(s_, 20, GREY_B).next_to(p + LEFT * 0.1, LEFT, buff=0.08))
        axl = VGroup(tx("step →", 22, GREY_B).move_to(o2 + RIGHT * W2 / 2 + DOWN * 0.38),
                     tx("frequency →", 22, GREY_B).rotate(PI / 2).move_to(o2 + LEFT * 0.85 + UP * H2 / 2))
        targets = VGroup(*[poly(stair_pts(o2, W2, H2, np.minimum(fronts[j], NF // 2) / (NF // 2)), cols_[j], 2.6, 0.88)
                           for j in range(n)])
        foot.generate_target()
        foot.target.move_to([0, -3.35, 0])
        self.play(Create(ax), FadeIn(ticks), FadeIn(axl), MoveToTarget(foot), run_time=0.6)
        self.play(LaggedStart(*[Transform(col_lines[j], targets[j]) for j in range(n)], lag_ratio=0.07), run_time=2.8)
        head = tx("every image, its own frontier", 32, WHITE, bold=True).move_to([0, 3.3, 0])
        self.add(head)
        self.wait(4.0)
