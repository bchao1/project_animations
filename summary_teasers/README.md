# Summary teasers

Short clips (default 10 s) that show one research theme through several papers: equal slots, a demo video per
paper, a paper figure, and exact text overlays. The agent renders several style variants and serves a picker site.

- `MASTER_PROMPT.md`: the prompt to paste into a new session. Fill in its `BRIEF` block.
- `examples/world_models.md`: the original prompts behind `../world_models/`, and the same request as a filled brief.

Each new teaser gets its own folder at the top of `project_animations/` (for example `world_models/`), not inside
this folder.

Teasers made so far:

- `../world_models/`: world models, four papers, 10 s, manim (2026-09-26).
- `../token_efficient/`: token-efficient generation (Foveated, LoT, SPEED, Spectral Tracing), 8 s at 1536 x 1024. It follows a fixed brand brief (Arial, cardinal red title, off-white diagonal dividers), so it composites frames in numpy instead of manim (2026-12-16).
