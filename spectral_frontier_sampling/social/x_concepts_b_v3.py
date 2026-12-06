"""Spectral Tracing concept clips C2 and C3 (rows C2, C3 of concepts_storyboard.md), v3 (2026-12-06).

v3 changes from v2 (Brian, 2026-12-06: "it's weird to be adding rows and cols randomly. Better just morph cleanly
(uniformly) from one res to the next res"):
- Every growth is a uniform resample of the whole token grid, like resizing the latent (what the sampler does). When the
  grid grows from m to m' tokens per side, all tokens shrink together and the grid re-tiles to the new count: the tile
  size goes continuously from 1/m to 1/m' of the panel, the old layout fades out and the new one fades in, and the colors
  go to the new block means. The image stays in place. No rows or columns slide in, no amber teeth.
- The grids are the real token grids, not a 1/4 toy: m = n/2 tokens per side (32 ... 128), drawn as one image per frame
  (numpy, rounded tiles with a 0.2-cell gap, anti-aliased). The "toy grid" labels are gone.
- Tile colors are the block means of our real x0-hat at that step (data/capture_v3/14/x0_<step>_n<latent>.png), so the
  picture sharpens as the steps run. Both C3 panels use our x0-hat (only the grid differs; there is no SPEED-3 x0-hat
  capture for the climber).
- One step clock s in [0, 50]: the interval [k, k + 1] is step k (0-based). In it the colors go from x0-hat k-1 on the
  grid of step k-1 to x0-hat k on the grid of step k; when the two grids differ, that interval is a growth (morph).
  Counts switch to the new value when the growth starts.
- C2: the grid starts at step 19 (the x0-hat already shows the climber; poster) and follows our 11 growths. Each growth
  grows the amber disc on the 2D spectrum to the new n/2 (radius in rings, the band glows amber while it is added).
- C3: starts at step 19 like C2 (both runs are on the same 32 x 32 grid until then, so both bars start at the same
  2.2%; the step-0 x0-hat is a blur and made a poor poster). Left "2x stages" = SPEED-3 (latent 64, 128, 256; growths in steps 27 and 36, 1,024 -> 4,096 -> 16,384 tokens);
  right "Spectral Tracing" = our 11 growths. The compute bars and numbers are those of v2: per-step FLOP model of the
  paper (x_clips_v6.cost), accumulated step by step, ours 17.2%, SPEED-3 34.7% (asserted against sfs_v3.json), then the
  purple "~2x less compute than 2x stages" (ratio of the two drawn totals, 2.01). The concept is now "small steps vs
  big jumps"; the scene keeps the name C3_Zipper for the clip library.

Data: data/sfs_v3.npz (ours_14, speed3: latent side per step), data/capture_v3/14/ (x0-hat per step, final.png for the
2D spectrum, as v1/v2).

    ./render_clips.sh l x_concepts_b_v3.py C2_TwoViews C3_Zipper    (480p15)   or h (1080p60, copied to clips/)
"""
import os
import sys

SOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SOC)
from x_clips_v6 import *            # noqa: E402,F401,F403  (house helpers, colors, data)
from x_clips_v6 import SOC          # noqa: E402,F811
from x_concepts_b_v2 import SpecDisc, Swap, label, fmt_tok, OURS_H, S3_H, EV_OURS, EV_S3   # noqa: E402
from x_concepts_c_v1 import blockmean, x0_files                                    # noqa: E402

NAME = os.path.splitext(os.path.basename(__file__))[0]
os.makedirs(os.path.join(SOC, "media", "images", NAME), exist_ok=True)
for _q in ("480p15", "1080p60"):
    os.makedirs(os.path.join(SOC, "media", "videos", NAME, _q, "partial_movie_files"), exist_ok=True)

GAP = 0.2                     # house token gap (share of a cell)
SRC_PX = 1024                 # x0-hat resampled to this size before the block means
SPEED_W = "#E0E0E0"


# ------------------------------------------------------------------ block means of the real x0-hat (cached)
_X0 = x0_files(RUN)
_BM = {}


def bm(k, m):
    """m x m token colors of our x0-hat at step k (0-based): the mean of each token's pixels."""
    k = int(np.clip(k, 0, N - 1))
    if (k, m) not in _BM:
        from PIL import Image
        im = Image.open(_X0[k][0]).convert("RGB").resize((SRC_PX, SRC_PX), Image.BOX)
        _BM[(k, m)] = blockmean(np.asarray(im, np.float32) / 255.0, m)
    return _BM[(k, m)]


# ------------------------------------------------------------------ token mosaic with a free tile size
def mosaic(col, px, fill):
    """m x m tiles on a px x px image; each tile is a rounded square of side fill x cell centred in its cell
    (fill >= 1: no gap). Anti-aliased by a signed distance; black between tiles."""
    m = col.shape[0]
    cell = px / m
    x = np.arange(px) + 0.5
    ix = np.minimum((x // cell).astype(int), m - 1)
    img = col[ix][:, ix]
    if fill >= 1:
        return img
    u = np.abs(x - (ix + 0.5) * cell)
    s = fill * cell / 2
    r = 0.1 * fill * cell
    qx, qy = u[None, :] - (s - r), u[:, None] - (s - r)
    d = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2) + np.minimum(np.maximum(qx, qy), 0) - r
    return img * np.clip(0.5 - d, 0, 1)[..., None]


def sstep(a, b, x):
    q = np.clip((x - a) / (b - a), 0, 1)
    return q * q * (3 - 2 * q)


def panel(side, s, px):
    """the token panel at clock s for a schedule side[k] (latent side per step): a uniform morph in growth steps."""
    k = int(np.clip(np.floor(s), 0, N - 1))
    p = float(np.clip(s - k, 0, 1))
    m0, m1 = int(side[max(k - 1, 0)]) // 2, int(side[k]) // 2
    c0, c1 = bm(k - 1, m0), bm(k, m1)
    if m0 == m1:                                      # no growth: the colors follow the x0-hat
        return mosaic((1 - p) * c0 + p * c1, px, 1 - GAP)
    e = sstep(0, 1, p)
    # tile size goes continuously from 1/m0 to 1/m1 of the panel, on both layouts
    f_old = (1 - GAP) * (1 + (m0 / m1 - 1) * e)       # old tiles shrink around their own centres
    # new tiles start at the old tile size, capped so the gaps never close (no blur flash in a 2x growth)
    f_new = min(0.95, (1 - GAP) * (m1 / m0 + (1 - m1 / m0) * e))
    a = sstep(0.35, 0.7, p)                           # quick swap mid-way: the old tiles shrink, then the new settle
    out = a * mosaic(c1, px, f_new)
    if a < 1:
        out = out + (1 - a) * mosaic(c0, px, f_old)
    return out


def tok_panel(side, center, S, clock):
    """the panel as one image, snapped to whole screen pixels (size and edges) so no column is doubled."""
    ppu = config.pixel_height / config.frame_height
    px = int(round(S * ppu))
    S = px / ppu
    x0 = round((center[0] - S / 2 + config.frame_width / 2) * ppu) / ppu - config.frame_width / 2
    y0 = round((center[1] - S / 2 + config.frame_height / 2) * ppu) / ppu - config.frame_height / 2
    im = ImageMobject(rgba(panel(side, clock.get_value(), px)))
    im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    im.height = S
    im.move_to([x0 + S / 2, y0 + S / 2, 0])
    im.add_updater(lambda m, dt: setattr(m, "pixel_array", rgba(panel(side, clock.get_value(), px))))
    return im


class Clock:
    """a piecewise-linear map from video time to the step clock s, built segment by segment."""

    def __init__(self, s0):
        self.t, self.s = [0.0], [float(s0)]
        self.grow = []                                  # (t_start, t_end) of each growth interval

    def run(self, s1, dur, grow=False):
        t0 = self.t[-1]
        self.t.append(t0 + dur)
        self.s.append(float(s1))
        if grow:
            self.grow.append((t0, t0 + dur))

    def hold(self, dur):
        self.run(self.s[-1], dur)

    def at(self, T):
        return float(np.interp(T, self.t, self.s))

    @property
    def end(self):
        return self.t[-1]


def half_at(H, s):
    """real tokens per side shown by the counts: the new value from the start of a growth step."""
    return int(H[int(np.clip(np.floor(s), 0, N - 1))])


# ================================================================== C2
class C2_TwoViews(Scene):
    """Left our real token grid on the climber, right the 2D spectrum with the amber disc of radius n/2.
    Each uniform growth of the grid grows the disc."""
    S = 4.8
    A = np.array([-3.5, 0.3, 0])
    B = np.array([3.5, 0.3, 0])

    def construct(self):
        S, A, B = self.S, self.A, self.B
        side = np.asarray(Z["ours_14"], int)
        ev = {i: (h0, h1) for i, h0, h1 in EV_OURS}
        first = EV_OURS[0][0]                           # step 20
        S0 = first - 1                                  # start (poster) at step 19
        ck = Clock(S0)
        ck.hold(1.3)
        for k in range(S0, N):
            if k in ev:
                d, h = (0.7, 0.45) if k == first else (0.5, 0.2) if k <= 38 else (0.45, 0.15)
                ck.run(k + 1, d, grow=True)
                ck.hold(h)
            else:
                ck.run(k + 1, 0.07 if first < k < 35 else 0.15 if k < 41 else 0.12)
        ck.hold(2.2)

        clock = ValueTracker(ck.at(0))
        T = ValueTracker(0.0)

        def disc_state():
            """disc radius (rings), the band being added and its amber glow, at the clock."""
            s = clock.get_value()
            k = int(np.clip(np.floor(s), 0, N - 1))
            if k in ev and s > k:                           # inside a growth: the disc grows with the grid
                h0, h1 = ev[k]
                R = h0 + (h1 - h0) * sstep(0, 1, s - k)
                return R, (h0, R), min(1.0, (s - k) / 0.15)        # the band lights up as the ring passes
            t = T.get_value()
            past = [j for j, g in enumerate(ck.grow) if g[1] <= t + 1e-9]
            R = float(OURS_H[k])
            if not past:
                return R, None, 0.0
            _, h0, h1 = EV_OURS[past[-1]]                   # the last band fades over 0.35 s after its growth
            return R if k not in ev else float(ev[k][0]), (h0, h1), float(np.clip(1 - (t - ck.grow[past[-1]][1]) / 0.35, 0, 1))

        pool = tok_panel(side, A, S, clock)
        sd = SpecDisc(B, S)

        def upd_spec(m, dt=0):
            R, band, g = disc_state()
            m.pixel_array = sd.px(R, band, g)

        upd_spec(sd.im)
        ring = always_redraw(lambda: sd.ring(disc_state()[0]))
        cnt_l = Swap(lambda: fmt_tok(half_at(OURS_H, clock.get_value())),
                     lambda m: m.next_to(A + DOWN * S / 2, DOWN, buff=0.3))
        cnt_r = Swap(lambda: f"frequencies up to {half_at(OURS_H, clock.get_value())} of {NF // 2}",
                     lambda m: m.next_to(B + DOWN * S / 2, DOWN, buff=0.3))
        lab_l = label("latent tokens", A[0], A[1] + S / 2 + 0.3)
        lab_r = label("2D spectrum", B[0], B[1] + S / 2 + 0.3)
        sd.im.add_updater(upd_spec)
        self.add(pool, sd.im, ring, lab_l, lab_r, cnt_l, cnt_r)
        clock.add_updater(lambda m, dt: m.set_value(ck.at(T.get_value())))
        self.add(clock)
        self.play(T.animate.set_value(ck.end), run_time=ck.end, rate_func=linear)


# ================================================================== C3
class C3_Zipper(Scene):
    """Small steps vs big jumps (name kept for the clip library). Two real token grids on the climber, one step clock.
    Left: SPEED-3's 2x stages (two big uniform growths). Right: our schedule (11 small uniform growths).
    Under each grid a running "compute so far" bar (v2)."""
    S = 4.3
    A = np.array([-3.4, 0.6, 0])
    B = np.array([3.4, 0.6, 0])

    def construct(self):
        S, A, B = self.S, self.A, self.B
        s_ours = np.asarray(Z["ours_14"], int)
        s_s3 = np.asarray(Z["speed3"], int)
        g_ours = {i for i, _, _ in EV_OURS}
        g_s3 = {i for i, _, _ in EV_S3}
        S0 = EV_OURS[0][0] - 1                          # start at step 19 like C2 (the climber shows; poster)
        ck = Clock(S0)
        ck.hold(1.2)
        for k in range(S0, N):
            if k in g_s3:
                ck.run(k + 1, 0.6, grow=True)
                ck.hold(0.15)
            elif k in g_ours:
                ck.run(k + 1, 0.55 if k == EV_OURS[0][0] else 0.45, grow=True)
                ck.hold(0.1)
            else:
                ck.run(k + 1, 0.06 if k < 20 else 0.15 if k < 41 else 0.12)
        t_run = ck.end
        ck.hold(0.7)

        # compute so far: per-step FLOP model relative to a full-res step, summed and divided by the 50 full-res steps
        c_s3 = np.array([cost(2 * h) for h in S3_H]) / N
        c_ours = np.array([cost(2 * h) for h in OURS_H]) / N
        tot_s3, tot_ours = float(c_s3.sum()), float(c_ours.sum())
        cum_s3 = np.concatenate([[0], np.cumsum(c_s3)])
        cum_ours = np.concatenate([[0], np.cumsum(c_ours)])
        sh = PM[RUN]["compute"]
        assert abs(tot_s3 - sh["speed3"]) < 1e-4 and abs(tot_ours - sh["ours"]) < 1e-4, (tot_s3, tot_ours, sh)

        clock = ValueTracker(float(S0))
        T = ValueTracker(0.0)

        def done(cum):
            s = clock.get_value()
            k = int(np.clip(np.floor(s), 0, N))
            if k >= N:
                return float(cum[N])
            return float(cum[k] + (s - k) * (cum[k + 1] - cum[k]))

        pl = tok_panel(s_s3, A, S, clock)
        pr = tok_panel(s_ours, B, S, clock)
        lab_l = label("2× stages", A[0], A[1] + S / 2 + 0.27)
        lab_r = label("Spectral Tracing", B[0], B[1] + S / 2 + 0.27, color=AMB)
        cnt_l = Swap(lambda: fmt_tok(half_at(S3_H, clock.get_value())),
                     lambda m: m.next_to(A + DOWN * S / 2, DOWN, buff=0.25))
        cnt_r = Swap(lambda: fmt_tok(half_at(OURS_H, clock.get_value())),
                     lambda m: m.next_to(B + DOWN * S / 2, DOWN, buff=0.25))

        BY, BH = A[1] - S / 2 - 0.98, 0.17

        def bar(c, cum, color):
            x0 = c[0] - S / 2
            track = Rectangle(width=S, height=BH, stroke_width=0, fill_color="#3A3A3A", fill_opacity=1).move_to([c[0], BY, 0])
            b = always_redraw(lambda: Rectangle(width=max(1e-3, S * done(cum)), height=BH, stroke_width=0,
                                                fill_color=color, fill_opacity=1).move_to([x0, BY, 0], aligned_edge=LEFT))
            val = Swap(lambda: f"{100 * done(cum):.1f}% of full-res compute",
                       lambda m: m.next_to([c[0], BY - BH / 2, 0], DOWN, buff=0.16), size=24, color=color)
            return track, b, val

        tl, bl, vl = bar(A, cum_s3, SPEED_W)
        tr, br, vr = bar(B, cum_ours, AMB)
        self.add(pl, pr, lab_l, lab_r, cnt_l, cnt_r, tl, tr, bl, br, vl, vr)
        clock.add_updater(lambda m, dt: m.set_value(ck.at(T.get_value())))
        self.add(clock)
        self.play(T.animate.set_value(ck.end), run_time=ck.end, rate_func=linear)
        for m in (pl, pr, bl, br, vl, vr, cnt_l, cnt_r, clock):
            m.clear_updaters()

        # the earned number: the ratio of the two drawn totals
        r = tot_s3 / tot_ours
        rs = "2" if round(r, 1) == 2.0 else f"{r:.1f}"
        spd = tx(f"≈{rs}× less compute than 2× stages", 26, SPD_C, bold=True).next_to(vr, DOWN, buff=0.26)
        self.add(spd)
        self.wait(2.6)
