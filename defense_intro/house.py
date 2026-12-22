"""House style for project animations: 3Blue1Brown-style paper teasers in manim.

Distilled from the finished teasers in project_animations (foveated diffusion v8 and its 1-min v4,
SPEED v8, the holography teasers, the LoT sandbox clips). Copy this file next to the animation
script and start the script with `from house import *`.

Switches (environment variables, read once at import):
    CAPTIONS=0   slide-deck mode: no captions, no "k · title" headers, no part cards.
                 The presenter talks over each section. Default 1 (teaser mode).
"""
from manim import *
import numpy as np
from PIL import Image
import os
import re

config.background_color = BLACK

# ------------------------------------------------------------------ style constants
FONT = "CMU Serif"
MATHFONT = "Latin Modern Math"          # CMU Serif lacks × ⊙ − → ≈ …

HR = "#448AFF"       # 1×1 / full-resolution token, "ours"
LR = "#00C853"       # 2×2 token
LR3 = "#1B7F3B"      # 4×4 token
LR4 = "#0E5A2A"      # 8×8 token
EXTENT_COLOR = {1: HR, 2: LR, 4: LR3, 8: LR4}
DIM = "#8A8A8A"      # secondary text, source labels
GHOST = "#3A3A3A"    # inactive outlines
RED = "#FF5252"      # failures, naive baselines
AMBER = "#FFCA28"    # headline numbers, token counts
PURPLE = "#E040FB"   # speedups ("≈2.5× faster"), video numbers
LORA = "#FF7043"     # LoRA tag
BOX = "#1E2A33"      # diagram box fill
BOX_STROKE = "#90A4AE"

TITLE_Y, SUBTITLE_Y = 2.75, 1.95
HEADER_Y = 3.62
CAPTION_Y = -3.5
CAPTION_W = 13.2
CONTENT_TOP, CONTENT_BOTTOM = 3.2, -2.9      # content lives here, captions below it
PANEL_X, PANEL_W = 3.4, 4.6                  # default two-panel layout: centres ±3.4, panels 4.6 wide

CAPTIONS = os.environ.get("CAPTIONS", "1") != "0"
HEADERS = CAPTIONS
PART_CARDS = CAPTIONS
END_HOLD = 0.3       # hold on the finished visual at the end of a section

# Glyphs routed to Latin Modern Math. Keep √ out: its radical renders oversized there.
MATHCH = set("×⊙→≈∼−∈𝒩ℒ𝔼′≪≤≥‖·↓↑∇∑∫ℱℋ𝒫𝒰")


# ------------------------------------------------------------------ text (no LaTeX: Pango markup)
def mathify(s):
    return "".join(f'<span font_family="{MATHFONT}">{c}</span>' if c in MATHCH else c for c in s)


def sub(x):
    return f'<span rise="-3000"><small><small>{x}</small></small></span>'


def sup(x):
    return f'<span rise="4500"><small><small>{x}</small></small></span>'


def col(x, c):
    return f'<span foreground="{c}">{x}</span>'


def tx(s, size=30, color=WHITE, bold=False, italic=False):
    """All on-screen text. Use sub()/sup() for indices, never Unicode ₁ ² digits."""
    if bold:
        s = f"<b>{s}</b>"
    if italic:
        s = f"<i>{s}</i>"
    return MarkupText(mathify(s), font=FONT, font_size=size, color=color)


def fit_width(m, w):
    if m.width > w:
        m.scale_to_fit_width(w)
    return m


def count_of(n, total, color=AMBER, size=28, pct=True):
    """Token counts always name the total: "1,027 of 4,096 tokens (25%)"."""
    s = f"{n:,} of {total:,} tokens" + (f" ({100 * n / total:.0f}%)" if pct else "")
    return tx(s, size, color)


def speedup_text(x, size=34, label="faster"):
    return tx(f"≈{x:.1f}× {label}", size, PURPLE, bold=True)


def big_number(s, qualifier=None, color=AMBER):
    """Payoff number (84 bold) with a dim qualifier line under it ("with 25% of the tokens")."""
    g = VGroup(tx(s, 84, color, bold=True))
    if qualifier:
        g.add(tx(qualifier, 26, DIM))
    return g.arrange(DOWN, buff=0.2)


def source_label(s):
    """Tiny dim provenance label under a results beat: "paper Fig. 7a", "toy simulation"."""
    return tx(s, 19, DIM)


# ------------------------------------------------------------------ tokens
def token(side, fill=HR, stroke=None, sw=0.0, op=1.0):
    """Rounded square token. The outline sits inside the edge, so outlined and filled
    tokens of the same grid share outer edges (manim stroke_width 1 = 0.01 units)."""
    side = side - 0.01 * sw
    return RoundedRectangle(
        width=side, height=side, corner_radius=min(0.1 * side, 0.03),
        fill_color=fill, fill_opacity=op,
        stroke_color=stroke if stroke else fill, stroke_width=sw)


class TokenGrid:
    """n×n token grid with ONE constant gap for every token size.

    A k×k merged token is k·c − gap wide (never k·0.8c), so the outer edges of a 2×2 block of
    fine tokens are exactly the edges of the merged token. The user checks this zoomed in."""

    def __init__(self, n, size, center=ORIGIN, gap=0.2):
        self.n, self.size, self.c = n, size, size / n
        self.gap = gap * self.c
        self.center = np.array([center[0], center[1], 0.0])

    def side(self, k=1):
        return k * self.c - self.gap

    def at(self, i, j, k=1):
        """Centre of the k×k block whose top-left cell is (row i, column j)."""
        return self.center + np.array(
            [(j + k / 2) * self.c - self.size / 2, self.size / 2 - (i + k / 2) * self.c, 0])

    def tok(self, i, j, k=1, fill=None, **kw):
        return token(self.side(k), fill or EXTENT_COLOR.get(k, LR4), **kw).move_to(self.at(i, j, k))

    def full(self, fill=HR, **kw):
        """All fine tokens as a dict (i, j) → token. VGroup(*d.values()) to add them."""
        return {(i, j): self.tok(i, j, 1, fill, **kw) for i in range(self.n) for j in range(self.n)}

    def merge(self, fine, leaves, colors=None, **kw):
        """Merge fine tokens in place: every k×k group of `fine` becomes its one merged token,
        1×1 leaves stay. Returns (animations, {leaf: token}). Play the animations together, or
        with LaggedStart for a sweep. Never morph the whole grid in one ReplacementTransform:
        the tokens fly across the frame."""
        anims, out = [], {}
        for i, j, k in leaves:
            fill = None if colors is None else colors[i][j]
            if k == 1:
                out[(i, j, k)] = fine[(i, j)]
                continue
            new = self.tok(i, j, k, fill, **kw)
            group = VGroup(*[fine[(i + di, j + dj)] for di in range(k) for dj in range(k)])
            anims.append(ReplacementTransform(group, new))
            out[(i, j, k)] = new
        return anims, out

    def layout(self, leaves, colors=None, **kw):
        """leaves: list of (i, j, k). colors: None = extent colours, or an n×n array of mean
        colours (colourised tokens: the token shows the content it covers)."""
        out = VGroup()
        for i, j, k in leaves:
            fill = None if colors is None else colors[i][j]
            out.add(self.tok(i, j, k, fill, **kw))
        return out


def patch_colors(path, n):
    """n×n mean colours of an image (box filter), for colourised tokens."""
    a = np.asarray(Image.open(path).convert("RGB").resize((n, n), Image.BOX)) / 255.0
    return [[rgb_to_color(a[i, j]) for j in range(n)] for i in range(n)]


def noise_colors(n, seed=0):
    """Grey-ish noise tokens for the 'start from noise' beat."""
    rng = np.random.default_rng(seed)
    g = np.clip(0.5 + 0.2 * rng.standard_normal((n, n, 1)), 0.1, 0.9)
    v = np.clip(0.5 + 0.2 * rng.standard_normal((n, n, 3)), 0.08, 0.92)
    v = 0.75 * g + 0.25 * v
    return [[rgb_to_color(v[i, j]) for j in range(n)] for i in range(n)]


# ------------------------------------------------------------------ diagram parts
def P(c):
    """A point from [x, y] or [x, y, z]: helpers accept both."""
    c = np.asarray(c, dtype=float)
    return np.append(c, 0.0) if c.shape == (2,) else c


def arrow(a, b, buff=0.1, color=WHITE, sw=3):
    return Arrow(a, b, buff=buff, color=color, stroke_width=sw,
                 max_tip_length_to_length_ratio=0.18, tip_length=0.16)


def coder(label, center, w=0.62, h=0.95, widen_right=True):
    """VAE encoder (wide → narrow) or decoder (narrow → wide) trapezoid."""
    s, t = h / 2, h / 4
    if widen_right:
        pts = [[-w / 2, t, 0], [w / 2, s, 0], [w / 2, -s, 0], [-w / 2, -t, 0]]
    else:
        pts = [[-w / 2, s, 0], [w / 2, t, 0], [w / 2, -t, 0], [-w / 2, -s, 0]]
    center = P(center)
    p = Polygon(*pts, color="#B0BEC5", stroke_width=2, fill_color="#37474F", fill_opacity=1).move_to(center)
    return VGroup(p, tx(label, 28).move_to(center))


def dit_box(center, w=1.5, h=2.0, lora=False, label="DiT"):
    r = RoundedRectangle(width=w, height=h, corner_radius=0.15, fill_color=BOX, fill_opacity=1,
                         stroke_color=BOX_STROKE, stroke_width=2).move_to(P(center))
    g = VGroup(r, tx(label, 34).move_to(r.get_center() + (UP * 0.2 if lora else 0)))
    if lora:
        tag = RoundedRectangle(width=w * 0.62, height=0.38, corner_radius=0.08,
                               fill_color=LORA, fill_opacity=1, stroke_width=0)
        tag.move_to(r.get_bottom() + UP * 0.4)
        g.add(tag, tx("LoRA", 20, BLACK, bold=True).move_to(tag))
    return g


def img(path, h):
    """Image at height h. No outline rectangle: thin frames read as white crop borders."""
    m = ImageMobject(path)
    m.set(height=h)
    return m


def panel(content, label=None, below=None, buff=0.22):
    """One centred panel: white label above, amber count (or any mobject) below."""
    g = Group(content)
    if label is not None:
        lab = tx(label, 26) if isinstance(label, str) else label
        g.add(lab.next_to(content, UP, buff=buff))
    if below is not None:
        g.add(below.next_to(content, DOWN, buff=buff))
    return g


def grow_bar(bar, run_time=0.8):
    """Bars grow left to right at full height. GrowFromEdge scales the height too
    (a thin rectangle that expands), which the user rejected."""
    start = bar.copy().stretch(1e-3, 0, about_edge=LEFT)
    return Transform(start, bar, run_time=run_time), start


# ------------------------------------------------------------------ scene base
class Base(Scene):
    """Captions, headers, sections and title / end cards with the house pacing."""

    def setup(self):
        self.cap = None
        self.hdr = None

    # --- header "k · title" (5-min teasers only)
    def header(self, s):
        if not HEADERS:
            return
        if self.hdr is not None:
            self.remove(self.hdr)
        self.hdr = tx(s, 24, DIM).to_corner(UL, buff=0.35).set_y(HEADER_Y)
        self.add(self.hdr)

    # --- captions: one per beat, bottom centre, held long enough to read
    def _hold_caption(self):
        if self.cap is not None:
            left = self.cap_need - (self.renderer.time - self.cap_t0)
            if left > 0.05:
                self.wait(left)

    @staticmethod
    def _split(s):
        """Split at the space nearest the middle that lies outside every markup element."""
        opened, spaces, n, k = 0, [], 0, 0
        while k < len(s):
            if s[k] == "<":
                end = s.index(">", k)
                opened += -1 if s[k + 1] == "/" else 1
                k = end + 1
                continue
            if opened == 0 and s[k] == " ":
                spaces.append((k, n))
            n += 1
            k += 1
        if not spaces:
            return [s]
        k = min(spaces, key=lambda p: abs(p[1] - n / 2))[0]
        return [s[:k], s[k + 1:]]

    def caption(self, s, wait=None, size=28):
        """Text appears instantly (self.add), never written or faded in. The next caption
        or uncaption() first waits until this one was up for len/16 + 0.8 s."""
        if not CAPTIONS:
            return None
        self._hold_caption()
        s = re.sub(r"(\d) × (\d)", "\\1\u00a0×\u00a0\\2", s)   # never wrap inside "16 × 16"
        if self.cap is not None:
            self.remove(self.cap)
        c = tx(s, size)
        if c.width > CAPTION_W:
            c = VGroup(*[tx(p, size - 2) for p in self._split(s)]).arrange(DOWN, buff=0.12)
            fit_width(c, CAPTION_W)
        c.move_to([0, CAPTION_Y, 0])
        if c.get_bottom()[1] < -3.85:
            c.shift(UP * (-3.85 - c.get_bottom()[1]))
        self.cap = c
        self.cap_t0 = self.renderer.time
        self.cap_need = len(re.sub(r"<[^>]+>", "", s)) / 16.0 + 0.8
        self.add(c)
        if wait:
            self.wait(wait)
        return c

    def uncaption(self):
        if not CAPTIONS:
            return
        self._hold_caption()
        if self.cap is not None:
            self.remove(self.cap)
            self.cap = None

    # --- slide-deck beats
    def sec(self, name, hold=END_HOLD):
        """End the current section on its finished visual, then start section `name`.
        Call it right BEFORE a fade-out, so the fade-out opens the next section.
        Render with --save_sections to get one mp4 per beat."""
        self.wait(hold)
        self.next_section(name)

    # --- cards
    def title_screen(self, title, subtitle=None, emblem=None, hold=3.0):
        """Bold title (72) and subtitle (32) over a small animated emblem of the running example."""
        t = fit_width(tx(title, 72, bold=True), 12.5).set_y(TITLE_Y)
        g = Group(t)
        if subtitle:
            g.add(fit_width(tx(subtitle, 32, DIM), 12.5).set_y(SUBTITLE_Y))
        self.add(g)
        if emblem is not None:
            self.play(FadeIn(emblem), run_time=0.6)
        self.wait(hold)
        return g

    def title_card(self, num, title, hold=2.4):
        """Part card ("Part 2 · The method"): 5-min teasers only, at the three acts."""
        if not PART_CARDS:
            return
        g = VGroup(tx(num, 30, DIM), fit_width(tx(title, 50, bold=True), 12.5)).arrange(DOWN, buff=0.3)
        self.add(g)
        self.wait(hold)
        self.remove(g)

    def end_card(self, title, tagline, authors, url=None, tag_color=AMBER, hold=5.0):
        g = VGroup(fit_width(tx(title, 60, bold=True), 12.5),
                   fit_width(tx(tagline, 32, tag_color), 12.5),
                   fit_width(tx(authors, 26), 12.5))
        if url:
            g.add(tx(url, 24, DIM))
        g.arrange(DOWN, buff=0.35)
        self.add(g)
        self.wait(hold)
        return g

    def clear_all(self, keep=(), run_time=0.6):
        """Fade out everything except `keep` (0.5–0.6 s between beats)."""
        self.uncaption()
        keep = set(keep) | {self.hdr}
        mobs = [m for m in self.mobjects if m not in keep]
        if mobs:
            self.play(*[FadeOut(m) for m in mobs], run_time=run_time)
