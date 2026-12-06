"""Spectral Tracing code clip E14_Code (2026-12-05): the keep-or-grow loop that wraps any flow-matching DiT sampler.

Idea from the thread editor's add-on notes (Gemini Neon, 2026-12-05, "Code tip" for a co-author post): walk through the
minimal keep-or-grow loop that wraps any DiT sampler with no stage hyperparameters.

1. A plain flow-matching Euler sampler in a code card (left). Right: its latent at full size, 16,384 of 16,384 tokens.
2. The diff: the full-size noise line is struck out, the kept lines slide apart, and 7 amber lines are typed in.
   When `n = N // 4` is typed, the latent on the right shrinks to scale (1,024 of 16,384 tokens).
3. The `keep_or_grow` call opens into its own card over a dimmed frame: cross-power on the frequency rings, then the
   test of paper Eq. (trace), n' = min{m >= n : P_hat_{m/2}(t) < F(t')}. Footer: what it costs and what it does not need.
4. The loop runs on the climber (cinematic 14, paper Fig. 1): every step shows x_t to scale and "keep" or "grow";
   on a grow step the `if m > n:` block lights up. Ends on the final image and the measured speedup over full res.

The code is a faithful sketch of the release sampler (wavelet-diffusion experiments/fractional_expansion/run_online.py
generate_cont + online_cont.ContRule, cont_mode config): start side N/4 from the lowest DCT coefficients of one full-size noise draw,
the decision at step i uses x_t and x0hat = x_t - t v of that step and the floor at the next time t', the latent grows
at the start of the next step by SPEED's noise expansion (DCT pad + noise, time re-aligned), candidate sides step by 2.
Left out on purpose (noted in clips_storyboard.md): the 2x cap per expansion (it does not bind on this sample), the
forced full-size last step, and the residual factor u inside `estimate` (the shipped test is ln P_hat + ln u - sd^2).

Numbers: tokens (n/2)^2 (2x2 patches); schedule `ours_14` (data/sfs_v3.npz, equals cont_mode/14.json);
5.3x = 70.5 s / 13.2 s total_s (figure_prompts/cinematic/4klsdb/2k/{fullres,cont_mode}/14.json).

v2 (2026-12-05, own QA of the v1 480p sheets): code font 20 -> 22; the card starts at the size of the plain sampler
and grows with the diff (v1 showed an empty card in the poster frame), everything centred vertically; the pop-out card
keeps its amber function name (v1 lost it: TransformFromCopy target under the card); counts, step and "+k lines" are
swapped, not morphed (v1 showed garbled digits); the verdict is "grow → n²" and fits the right panel; shorter holds.

v6c (Brian, 2026-12-06, at 22.8 s: "what is low band here? i thought code just init small noise grid"): line 2 was
`x = low_band(randn(N, N), n)  # same noise`. It is now `x = randn(n, n)  # n×n noise grid`, so the struck line differs
only in N -> n. Both give the same thing in distribution: the release code keeps the lowest n×n DCT coefficients of one
full-size draw, and those are i.i.d. N(0, 1), so the result is a plain n×n noise grid. The release code uses the full
draw only so that one seed gives the same noise as the plain sampler and `grow` adds the next frequencies of that draw.
Still 7 added lines.

    ./render_clips.sh l x_code_e14_v2.py E14_Code     (480p15)   or h (1080p60, copied to clips/)
"""
import os
import sys

SOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SOC)
from x_clips_v6 import *            # noqa: E402,F401,F403  (helpers, Arm, data, colors)
from x_clips_v6 import SOC          # noqa: E402,F811

from pygments.lexers import PythonLexer   # noqa: E402
from pygments.token import Comment, Keyword, Name, String   # noqa: E402

NAME = os.path.splitext(os.path.basename(__file__))[0]
os.makedirs(os.path.join(SOC, "media", "images", NAME), exist_ok=True)
for _q in ("480p15", "1080p60"):
    os.makedirs(os.path.join(SOC, "media", "videos", NAME, _q, "partial_movie_files"), exist_ok=True)

MONO = "Source Code Pro"
KW_C = "#58C4DD"        # keywords (3b1b blue)
CM_C = "#7A7A7A"        # comments
TX_C = "#E6E6E6"        # plain code
DEL_C = "#FF5252"       # removed line
CARD_C, CARD_E = "#0D0D0D", "#2E2E2E"
OURS_NAMES = {"keep_or_grow", "grow"}
FS, LS = 22, 1.0
CW = FS / 120            # Source Code Pro advance per character (measured: 0.1667 at 20)

BASE = [
    ("def sample(dit, ts):", None),
    ("    x = randn(N, N)", "# full size"),
    ("    t = ts[0]", None),
    ("    for t_next in ts[1:]:", None),
    ("        v = dit(x, t)", "# one DiT call"),
    ("        x = x + (t_next - t) * v", "# Euler step"),
    ("        t = t_next", None),
    ("    return x", None),
]
OURS_CODE = [
    ("def sample(dit, ts):", None),
    ("    n = N // 4", "# start small"),
    ("    x = randn(n, n)", "# n×n noise grid"),
    ("    t = ts[0]", None),
    ("    for t_next in ts[1:]:", None),
    ("        v = dit(x, t)", "# one DiT call"),
    ("        x0 = x - t * v", "# clean estimate"),
    ("        m = keep_or_grow(x, x0, t, t_next, n)", None),
    ("        x = x + (t_next - t) * v", "# Euler step"),
    ("        t = t_next", None),
    ("        if m > n:", None),
    ("            x, t = grow(x, m, t)", "# pad with noise"),
    ("            n = m", None),
    ("    return x", None),
]
ADDED = [1, 2, 6, 7, 10, 11, 12]
B2O = {0: 0, 2: 3, 3: 4, 4: 5, 5: 8, 6: 9, 7: 13}     # base line -> ours line (base line 1 is replaced)
KOG = [
    ("def keep_or_grow(x, x0, t, t_next, n):", None),
    ("    # signal power on each frequency ring, from this step", None),
    ("    C = ring_mean(fft2(x) * fft2(x0).conj()).real / (1 - t)", None),
    ("    for m in range(n, N + 1, 2):", "# this size, then larger"),
    ("        # edge of an m×m latent still under the noise floor?", None),
    ("        if estimate(C, ring=m // 2) < floor(t_next):", None),
    ("            return m", "# keep (m = n) or grow to m"),
    ("    return N", None),
]
COMMENT_COL = 34
KOG_COL = 38


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def markup(code):
    """pygments tokens -> Pango markup in the house colors (one line, no newline)."""
    out = []
    for tt, v in PythonLexer().get_tokens(code):
        v = v.rstrip("\n")
        if not v:
            continue
        e = esc(v)
        if tt in Comment or tt in Comment.Single:
            out.append(f'<span foreground="{CM_C}"><i>{e}</i></span>')
        elif tt in Keyword or tt in Name.Builtin:
            out.append(f'<span foreground="{KW_C}">{e}</span>')
        elif tt in Name and v in OURS_NAMES:
            out.append(f'<span foreground="{OURS}"><b>{e}</b></span>')
        elif tt in String:
            out.append(f'<span foreground="{OURS}">{e}</span>')
        else:
            out.append(f'<span foreground="{TX_C}">{e}</span>')
    return "".join(out)


def join(code, cm, col):
    return code if cm is None else code.ljust(col) + cm


class CodeBlock(VGroup):
    """one MarkupText for the whole block (Pango keeps indents and baselines), split into lines. Every line starts with
    a gutter bar glyph: hidden for plain lines, amber for added lines; its centre gives the line's y."""

    def __init__(self, rows, col=COMMENT_COL, fs=FS):
        super().__init__()
        self.plain = [join(c, m, col) for c, m in rows]
        body = "\n".join("│ " + markup(p) for p in self.plain)
        t = MarkupText(body, font=MONO, font_size=fs, line_spacing=LS)
        g = list(t.submobjects)
        self.lines, k = [], 0
        for p in self.plain:
            n = 1 + len(p.replace(" ", ""))
            self.lines.append(VGroup(*g[k:k + n]))
            k += n
        assert k == len(g), (k, len(g))
        self.bars = [ln[0] for ln in self.lines]
        for b in self.bars:
            b.set_opacity(0)
        self.text = t
        self.add(t)
        self.cw = fs / 120

    def y(self, i):
        return self.bars[i].get_center()[1]

    def pitch(self):
        return abs(self.y(1) - self.y(0))

    def glyphs(self, i):
        return VGroup(*self.lines[i][1:])

    def span(self, i, sub):
        p = self.plain[i]
        a = p.index(sub)
        s = len(p[:a].replace(" ", "")) + 1
        return VGroup(*self.lines[i][s:s + len(sub.replace(" ", ""))])

    def anchor(self):
        """the left edge of the gutter bar of line 0 (both blocks align here)"""
        return self.bars[0].get_left() * np.array([1, 0, 0]) + np.array([0, self.y(0), 0])


def line_bg(blk, i, x0, w, color, op):
    return Rectangle(width=w, height=blk.pitch(), stroke_width=0, fill_color=color, fill_opacity=op).move_to(
        [x0 + w / 2, blk.y(i), 0])


def bar(blk, i, color):
    h = blk.pitch() * 0.92
    return Rectangle(width=0.06, height=h, stroke_width=0, fill_color=color, fill_opacity=1).move_to(
        [blk.bars[i].get_center()[0], blk.y(i), 0])


# ================================================================== E14
def card_for(nlines, pitch, W, top, pad):
    H = nlines * pitch + 2 * pad
    return RoundedRectangle(width=W, height=H, corner_radius=0.14, stroke_color=CARD_E, stroke_width=2,
                            fill_color=CARD_C, fill_opacity=1)


class E14_Code(Scene):
    CARD_L = -6.85
    RX, RY, S = 5.17, 0.75, 3.0          # right panel: centre and full-size side of the latent square
    PAD = 0.28

    def construct(self):
        ours = Arm("cont_mode", Z["ours_14"])
        sides = [int(s) for s in ours.sides]
        full0 = to_rgba(load_px(f"{PREV}/fullres/14/xt_00_n256.png"))
        pad = self.PAD

        # ---------------- blocks and cards: the final card is centred at y = 0, the plain one too
        new, old = CodeBlock(OURS_CODE), CodeBlock(BASE)
        P = new.pitch()
        W = max(len(p) for p in new.plain) * CW + 2 * CW + 2 * pad
        Hn, Ho = len(OURS_CODE) * P + 2 * pad, len(BASE) * P + 2 * pad
        card_n = card_for(len(OURS_CODE), P, W, 0, pad).move_to([self.CARD_L + W / 2, 0, 0])
        card = card_for(len(BASE), P, W, 0, pad).move_to([self.CARD_L + W / 2, 0, 0])
        new.shift(np.array([self.CARD_L + pad, Hn / 2 - pad - P / 2, 0]) - new.anchor())
        old.shift(np.array([self.CARD_L + pad, Ho / 2 - pad - P / 2, 0]) - old.anchor())
        X0, WI = self.CARD_L + 0.04, W - 0.08                     # line-background extent inside the card
        lab = tx("any flow-matching sampler", 26, GREY_B).next_to(card, UP, buff=0.18, aligned_edge=LEFT)
        dy = (Hn - Ho) / 2

        # ---------------- right panel: the latent, to scale
        img = ImageMobject(full0)
        img.height = self.S
        img.move_to([self.RX, self.RY, 0])
        frame_lab = tx("latent, to scale", 22, GREY_B).move_to([self.RX, self.RY + self.S / 2 + 0.3, 0])
        CY = self.RY - self.S / 2 - 0.33

        def count(n):
            return tx(f"{TOK(n):,} of {TOK(256):,} tokens", 22, AMB).move_to([self.RX, CY, 0])

        def swap(a, b):
            self.remove(a)
            self.add(b)
            return b

        cnt = count(256)
        sub_ = tx("at every step", 20, GREY_B).next_to(cnt, DOWN, buff=0.12)

        self.add(card, old, lab, img, frame_lab, cnt, sub_)
        self.wait(2.0)

        # ---------------- the diff
        plus = tx("+ Spectral Tracing", 26, OURS, bold=True).next_to(lab, RIGHT, buff=0.3)
        self.play(FadeIn(plus, shift=0.1 * RIGHT), run_time=0.5)
        rm_bg = line_bg(old, 1, X0, WI, DEL_C, 0.16)
        rm_bar = bar(old, 1, DEL_C)
        g1 = old.glyphs(1)
        strike = Line(g1.get_left() + LEFT * 0.05, g1.get_right() + RIGHT * 0.05, color=DEL_C, stroke_width=3)
        self.add(rm_bg)
        self.bring_to_back(rm_bg)
        self.bring_to_back(card)
        self.play(FadeIn(rm_bg), FadeIn(rm_bar), g1.animate.set_opacity(0.55), run_time=0.4)
        self.play(Create(strike), run_time=0.35)
        self.wait(0.25)
        moves = [ReplacementTransform(old.glyphs(b), new.glyphs(o)) for b, o in B2O.items()]
        self.play(FadeOut(VGroup(g1, strike, rm_bar, rm_bg)), *moves, Transform(card, card_n),
                  VGroup(lab, plus).animate.shift(UP * dy), run_time=0.9)
        nlines = tx("+0 lines", 24, OURS).next_to(card_n, UP, buff=0.18, aligned_edge=RIGHT)

        for k, i in enumerate(ADDED):
            bg = line_bg(new, i, X0, WI, OURS, 0.09)
            br = bar(new, i, OURS)
            self.add(bg)
            self.bring_to_back(bg)
            self.bring_to_back(card)
            g = new.glyphs(i)
            nlines = swap(nlines, tx(f"+{k + 1} line{'s' if k else ''}", 24, OURS).next_to(card_n, UP, buff=0.18, aligned_edge=RIGHT))
            rt = 0.26 + 0.01 * len(g)
            self.play(FadeIn(br), ShowIncreasingSubsets(g), run_time=rt, rate_func=linear)
            if i == 1:                                    # n = N // 4: the latent starts at 64 x 64
                small = ImageMobject(ours.fr[0])
                small.height = self.S * sides[0] / 256
                small.move_to(img)
                self.play(FadeTransform(img, small), FadeOut(cnt), FadeOut(sub_), run_time=0.5)
                cnt = count(sides[0])
                self.play(FadeIn(cnt), run_time=0.25)
                img = small
            self.wait(0.06)
        self.wait(0.9)

        # ---------------- keep_or_grow opens
        call = new.span(7, "keep_or_grow")
        box = SurroundingRectangle(call, color=OURS, buff=0.05, corner_radius=0.05, stroke_width=2.5)
        self.play(Create(box), run_time=0.45)
        dim = Rectangle(width=config.frame_width + 1, height=config.frame_height + 1, stroke_width=0,
                        fill_color=BLACK, fill_opacity=0.84)
        kog = CodeBlock(KOG, col=KOG_COL)
        KW_ = max(len(p) for p in kog.plain) * CW + 2 * CW + 2 * pad
        KH = len(KOG) * kog.pitch() + 2 * pad
        kcard = RoundedRectangle(width=KW_, height=KH, corner_radius=0.14, stroke_color=OURS, stroke_width=2,
                                 fill_color=CARD_C, fill_opacity=1).move_to([0, 0.7, 0])
        kog.shift(np.array([kcard.get_left()[0] + pad, kcard.get_top()[1] - pad - kog.pitch() / 2, 0]) - kog.anchor())
        name = kog.span(0, "keep_or_grow")
        self.play(FadeIn(dim), GrowFromPoint(kcard, box.get_center()), run_time=0.6)
        self.play(ReplacementTransform(call.copy(), name), run_time=0.5)
        rest0 = VGroup(*[m for m in kog.glyphs(0) if m not in name.submobjects])
        for i in range(len(KOG)):
            g = kog.glyphs(i) if i else rest0
            self.play(ShowIncreasingSubsets(g), run_time=0.2 + 0.009 * len(g), rate_func=linear)
        f1 = tx("two FFTs per step  ·  no extra DiT calls  ·  no training", 26, WHITE)
        f2 = tx("no stage sizes and no switch steps to tune", 26, OURS)
        foot = VGroup(f1, f2).arrange(DOWN, buff=0.2).next_to(kcard, DOWN, buff=0.4)
        self.play(FadeIn(f1, shift=0.1 * UP), run_time=0.45)
        self.wait(0.5)
        self.play(FadeIn(f2, shift=0.1 * UP), run_time=0.45)
        self.wait(2.0)
        self.play(FadeOut(VGroup(kcard, kog, name, foot, dim)), FadeOut(box), run_time=0.55)

        # ---------------- the loop runs
        hl = line_bg(new, 7, X0, WI, WHITE, 0.10)
        blk = VGroup(*[line_bg(new, i, X0, WI, OURS, 0.28) for i in (10, 11, 12)])
        self.add(hl)
        self.bring_to_back(hl)
        self.bring_to_back(card)
        SY, VY = CY - 0.4, CY - 0.95
        step_t = tx(f"step 1 of {N}", 22, GREY_B).move_to([self.RX, SY, 0])
        verdict = tx("keep", 32, WHITE, bold=True).move_to([self.RX, VY, 0])
        self.play(FadeIn(step_t), FadeIn(verdict), run_time=0.3)
        for k in range(N):
            n, n2 = sides[k], (sides[k + 1] if k + 1 < N else sides[k])
            img.pixel_array = ours.fr[k]
            img.height = self.S * n / 256
            img.move_to([self.RX, self.RY, 0])
            grow_ = n2 > n
            step_t = swap(step_t, tx(f"step {k + 1} of {N}", 22, GREY_B).move_to([self.RX, SY, 0]))
            verdict = swap(verdict, (tx(f"grow → {n2}²", 32, OURS, bold=True) if grow_
                                     else tx("keep", 32, WHITE, bold=True)).move_to([self.RX, VY, 0]))
            if not grow_:
                self.wait(0.08 if k < 19 else 0.12)
                continue
            self.add(blk)
            self.bring_to_back(blk)
            self.bring_to_back(card)
            hl.set_fill(OURS, 0.22)
            self.wait(0.12)
            nxt = ImageMobject(ours.fr[k + 1])
            nxt.height = self.S * n / 256
            nxt.move_to(img)
            img = swap(img, nxt)
            cnt = swap(cnt, count(n2))
            self.play(img.animate.set_height(self.S * n2 / 256), run_time=0.28)
            self.remove(blk)
            hl.set_fill(WHITE, 0.10)
            self.wait(0.05)
        # final image, then the earned number
        fin = ImageMobject(ours.fin)
        fin.height = self.S
        fin.move_to(img)
        self.play(FadeTransform(img, fin), FadeOut(verdict), FadeOut(hl), run_time=0.6)
        sp = TIME["fullres"]["total_s"] / TIME["cont_mode"]["total_s"]
        res = tx(f"{sp:.1f}× faster", 38, SPD_C, bold=True).move_to([self.RX, VY, 0])
        res2 = tx("than full resolution", 20, GREY_B).next_to(res, DOWN, buff=0.1)
        self.play(FadeIn(res, scale=1.1), FadeIn(res2), run_time=0.5)
        self.wait(2.6)
