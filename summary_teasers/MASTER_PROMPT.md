# Master prompt: summary teaser videos

A summary teaser is a short clip (default 10 s) that shows one research theme through several papers. Each paper
gets an equal time slot with its demo video, a paper figure, and an exact text overlay. The agent renders several
style variants and serves them on a picker website.

This prompt merges the three prompts and the forwarded brief that made `world_models/` (Sep 26, 2026) with the plan
and lessons the agent wrote down there (`world_models/storyboard.md`, `world_models/CLAUDE.md`, `wm_common.py`,
`render_styles.sh`). For the original wording, read `examples/world_models.md`.

## How to use

1. Copy everything below the line into a new Claude session started in `~/project_animations`.
2. Fill in the `BRIEF` block. Delete optional lines that you do not need.
3. Send it. The agent does not ask questions. It reports a picker link when all variants render.

---

/manim Make a 3Blue1Brown-style summary teaser video in a new folder of `~/project_animations`. Follow the house style
of the other project animations in this folder (use the /project-animations skill). The clip shows one theme through
the papers in the brief, very compactly. Each paper slot must show three things: the high-level idea, figures
extracted from the paper, and, most important, demo videos from the project website or GitHub. Use /paper-finder to
find every paper and ingest it fully before you plan the video. Do not ask me anything. Make all decisions yourself
and record them in `storyboard.md`.

```
BRIEF
Folder name:        <topic_slug>                      (for example: world_models)
Theme:              <one line, for example: "world models">
Context / audience: <where the clip plays, for example: "10 s segment of a promo video about Marlowe; I talk over it">
Reference look:     <optional, for example: "something like Atlas, but with my project content">
Length:             10 s                              (equal slot per paper)
Style variants:     10
Final render:       1080p, 60 fps, trimmed to exactly <length x 60> frames
Font:               sans serif (Lato)

Papers, in play order (overlay text is exact: "Title; Venue"):
1. <short name> | <project page or GitHub URL> | "<Overlay title>; <Venue>"
2. <short name> | <URL>                         | "<Overlay title>; <Venue>"
3. <short name> | <URL>                         | "<Overlay title>; <Venue>"
4. <short name> | <URL>                         | "<Overlay title>; <Venue>"
```

### Steps

1. Create `~/project_animations/<topic_slug>/`. Work only inside it.
2. Run /paper-finder for every paper. Save the PDF, extracted text, project-page HTML, GitHub README, a summary per
   paper, `memory-bank.md`, `mind-graph.md`, and `references.bib` under `<topic_slug>/<topic-slug>/`.
3. Download the demo videos from each project page or GitHub into `data/videos/`. Save the full paper figures that
   show the idea (usually Fig. 1) into `data/figs/`.
4. Watch the demo videos. For each paper, pick the strongest 2 to 4 s window that shows the paper's one idea. Note
   the source file, in point, out point, crop, and playback speed. Look for insets (for example a headset view in a
   corner) that a caption must not cover.
5. Give each paper one control word, one icon, one verb, and one accent color. Example from world models: Camera
   ("steer it"), Hands ("touch it"), Time ("freeze time"), Memory ("remember it").
6. Write `storyboard.md` as the ground truth. It must contain:
   - a beats table: time range, paper and control word, demo clip (file, in to out, speed, crop), figure crops;
   - the transition rule: 0.26 to 0.42 s, centred on each slot boundary;
   - the exact overlay text from the brief, copied character for character;
   - the style list, one line per variant.
7. Write `scratch/prep_assets.py`. It extracts each demo window to `data/clips/<key>/%04d.jpg` (30 fps, 1920 px
   wide, cropped) and each figure crop to `data/figcrops/*.png`.
8. Write one shared module, `<short>_common.py`. It holds everything the styles share: segment data with the exact
   overlay text, palette, `VideoCard`, control icons and chips, concept glyphs, captions, figure stacks, and a
   `TimedScene` with an absolute clock (`goto(t)`, `play_t`, `play_until`).
9. Write one scene per file in `styles/animation_<short>_sNN_<style>.py`. Start each file with a docstring that
   describes its look. All styles share the same beats, text, and assets. Use the style menu below as the starting
   set. If the theme suggests a better variant, swap one in.
10. Write `render_styles.sh [l|h] [NN ...]`. It renders all styles in parallel (`l` = 480p15, `h` = 1080p60). In
    `h` mode, it trims each video to the exact frame count with ffmpeg (libx264, crf 14, yuv420p, faststart). Finals go
    to `media/final/<Topic>_sNN_<style>_<res>.mp4`, logs to `media/logs/`.
11. Render at 480p15 first. Make a 12-frame contact sheet of each video with `scratch/qa.sh <video> <out.jpg>`. Look
    at every sheet. Fix text overlaps, frozen clips, and covered insets. Then render at 1080p60.
12. Build `site/` (`index.html`, symlinks to the finals, poster frames) and a range-capable `site/serve.py`
    (needed for video seeking). Serve it and give me the link `http://apollo.stanford.edu:<port>/`.
13. Write `<topic_slug>/CLAUDE.md`: environment, render commands, code layout, asset pipeline, QA, site.
14. Commit code, docs, and paper-finder text records. Do not commit media, images, or PDFs (`.gitignore` already
    excludes them). Push to `origin`.

### Style menu (proven on world_models)

| NN | Style | Look |
|----|-------|------|
| 01 | chips | Header formula `THEME = base model + [A] + [B] + [C] + [D]`. The active chip lights up and animates its icon. Demo on a rounded card, figures in a right column, lower-third caption. |
| 02 | full-bleed stories | Demo fills the frame. Story-style progress bars across the top fill in the paper color. Large lower-left caption on a dark ramp, figure as picture-in-picture top-right. Horizontal whip-slide between papers. |
| 03 | equation + brace | A 3b1b formula across the top, for example `frames = G( past \| camera, hands, time, memory )`. Each paper lights its argument, and a brace points down into the demo. |
| 04 | grid zoom | Opens on a 2x2 wall of all demos with the theme in the middle. A virtual camera zooms into each paper (neighbors dimmed), then pulls back out to the wall. |
| 05 | carousel | All demos on a horizontal track. The active one is centred and bright, neighbors dimmed. Figure as a corner sticker, caption centred below with page dots. |
| 06 | paper to demo | Split screen. The paper figure on a white sheet feeds an arrow (with the animated icon) into the demo. Title top-left, step tracker along the bottom. |
| 07 | paper white | Light theme: off-white page, ink text, deeper accents. Venue pill, demo card with soft shadow, number-line tracker whose dot walks across the controls. |
| 08 | concept glyph to video | Each paper opens with a large 3b1b glyph of its idea. The demo grows out of the glyph, which shrinks into a corner badge. |
| 09 | frustum | A wireframe camera projects a frustum onto the demo. Rays recolor and a light pulse runs down them at each paper change. |
| 10 | kinetic type | Full-bleed demo, dimmed while the title types on word by word in heavy sans. The title glides to a lower-third, the footage brightens, and the figure pops in. Thin progress line at the bottom. |

### House style

- Dark background `#0E1016`, text `#ECEFF4`, muted `#8A93A3`. Style 07 is the only light variant.
- One accent per paper from the 3b1b palette: blue `#58C4DD`, gold `#F0AC5F`, teal `#5CD0B3`, purple `#B79CF6`.
- Font Lato everywhere. No LaTeX is installed, so build formulas from `Text`, not `MathTex`.
- The demo video is the hero of every slot. Figures and icons support it. They never replace it.
- Overlay text must match the brief exactly. Do not reword titles or venues.
- Slots are equal length. Where it fits, the last beat shows all controls lit together.

### Known pitfalls

- Environment: if you render, use conda env `imp_tome` with
  `LD_PRELOAD=/lib/x86_64-linux-gnu/libffi.so.7` (imp_tome ships libffi 8 only, and system pango needs 7).
- Playing video in manim: drive position, size, opacity, and darkening of the clip through ValueTrackers in an
  updater. If you `FadeIn` or `Transform` the `ImageMobject` itself, the clip freezes. Keep videos at z-index -2
  under the overlays.
- Pre-scale clip frames once to the largest width they appear at. Otherwise renders are slow.
- Parallel renders share the text cache and can lose a race on a cached SVG. The render script retries 3 times.
- manim pads a few frames at the end. Trim with ffmpeg to the exact frame count.
- Full-bleed styles: check each demo for corner insets before you place captions.
