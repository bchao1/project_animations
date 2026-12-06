"""Write x_posts.md from posts.py (text) and the clip plan below."""
import posts
V13 = "v13"  # media/videos/animation_sfs_v13/1080p60/<Scene>.mp4; beats = slide sections in slides_v13
CLIPS = {  # post id: (file, length, source, shows, status)
 "M1": ("post1_race.mp4", "~10 s", "NEW: climber (cinematic 14), full res and ours side by side on one wall clock. Ours is done at 13.2 s, full res at 70.5 s. End on the final image (Fig. 1 right, animated)", "Ours finishes while full res is still noise", "needs new render (previews exist for ours)"),
 "M2": ("post2_spectrogram.mp4", "~14 s", "v14 ST01 `xt` + `ring` + `sweep` + `frontier` -> ST03 `morph` (Fig. 2a and 2c, animated)", "Image -> FFT -> one ring = one point -> one column per step, then the frontier moves per image", "cut from v14 (paper colors, red signal and blue noise)"),
 "M3": ("post3_waste.mp4", "~11 s", "v14 ST02 `nyquist` + `area` + `fullres` + `speed` + `more_stages` (Fig. 2b, animated)", "Side n holds up to n/2, area = compute, full res and 2x stages hatch wasted noise", "cut from v14"),
 "M4": ("post4_trace.mp4", "~12 s", "Fig. 3 (keep vs grow), animated. Fallback: v13 S06 `test` -> v14 ST07 `pair_loop`", "Estimate at Nyquist below the floor: keep, above: grow, then two images trace their own staircases", "Fig. 3 animation needs a new render. v14 has no estimator scene"),
 "M5": ("post5_results.mp4", "~12 s", "Fig. 4 2K rows (astronaut, snow), wipe across the 6 columns -> Fig. 6 videos (Self-Forcing viaduct, Wan2.2 rider), full res over ours", "Time-matched baselines vs ours with speed badges, then video", "rendered `clips/M5_Results.mp4` has a SPEED column and a SPEED \"stray shadow\" note: re-render without SPEED"),
 "M6": ("post6_4k (4 images)", "-", "Text crops #15 and #3 (Cinematic Text 4K page). 6-arm grids #26 and #10 (Klein 4K Baselines page). Or Fig. 4 4K rows", "Full res misspells and gets edge bands, TeaCache doubles the helmet, RALU ripples, ours clean", "images exist. Use 4 images, not a video, so readers can zoom"),
 "M7": ("post7_stacks.mp4", "~9 s", "Fig. 7: each method alone (top) -> + ours (bottom), one pair at a time with its speedup badge", "Distilled 2.5x, TeaCache 2.8x, SpargeAttn 4.0x", "new edit from Fig. 7 source images"),
 "B1": ("q1_1_question.mp4", "~8 s", "S05 `unknown` + `xhat_now`", "True frontier hidden, then the model's clean guess at step 12", "cut from v13"),
 "B2": ("q1_2_estimate.mp4", "~10 s", "S05 `rings` -> S06 `extrapolate`", "Ring powers of the guess, then band out to the latent's edge", "cut from v13"),
 "B3": ("q1_3_small_steps.mp4", "~8 s", "S04 `ladder` + `cap`", "Any grid size allowed, then a 64 -> 256 jump crossed out", "cut from v13"),
 "A1": ("q2_1_cost.mp4", "~6 s", "S02 `nyquist` + `area`", "Grid side n holds frequencies up to n/2, then height = compute", "cut from v13"),
 "A2": ("q2_2_ablation.mp4", "~8 s", "NEW: 2 bars, adaptive 2-stage 2.80x vs ours 4.73x, over S04 `saved`", "Timing alone vs timing + small steps", "needs new render"),
 "A3": ("q2_3_limit.mp4", "~6 s", "Fig. 6 Self-Forcing clip (prompt 39), full res vs ours", "4-step video, 1.42x", "from paper video run"),
 "C1": ("q3_1_emblem.mp4", "~9 s", "v14 S00 emblem (re-render, name 'Spectral Tracing') -> S03 `same_speed`", "Spectrogram fills, staircase hugs the frontier, then one fixed schedule (no SPEED label) on two images", "needs re-render"),
 "C2": ("q3_2_gallery.mp4", "~8 s", "S07 `gallery` -> S08 `spread`", "Six images, each with its own staircase", "cut from v13, then numbers on screen are cinematic-set, not paper"),
 "C3": ("q3_3_highres.mp4", "~7 s", "Wan2.2 at 4x native pixels (supp video run), full res vs ours", "High-res video side by side, 1.90x", "from supp video run"),
}
TITLES = {1: "Hook + name", 2: "Reading the spectrogram", 3: "Key idea", 4: "How", 5: "Results", 6: "Beyond native resolution", 7: "Stacks with others", 8: "Credits"}
L = []
w = L.append
w("# Spectral Tracing: X launch set (draft 3, 2026-12-04)\n")
w("Assumptions (defaults I used, each one is yours to change):\n")
w("- Master account `@GordonWetzstein`. Quote threads: `@BrianCChao`, Austin (`@<austin>`), and one senior co-author (`@<author3>`).")
w("- Author list, order and handles are placeholders. The paper is anonymous, so they are not in it.")
w("- arXiv and project-page links are placeholders. The paper is under CVPR 2027 review.")
w("- Every number comes from the current paper text (`sec/1_intro.tex`, `sec/4_experiments.tex`, commit 6847109), except post 6.")
w("- Post 6 (4K) comes from research-repo findings `2026-11-11_klein-4k-cinematic-v2.md` (6.75x, 58 prompts) and `2026-11-12_cinematic-text-2k.md` (4K section: OCR exact string 29/50 ours vs 20/50 full res). The baseline failures at 4K are a visual call on 8 prompts, with no metric.")
w("- Footage: the v13 teaser scenes (`media/videos/animation_sfs_v13/1080p60/`). Its title cards say \"Spectral Frontier Sampling\", so no clip uses S00 or S09 from v13.\n")
w("- Draft 3 makes the launch stand alone: no post names SPEED, the hook leads with per-image detail, not DiT cost. Draft 2 text is in git history.")
w("- Order idea: open with the two-staircase clip (C1 emblem) and move the race to post 5, so the first seconds do not look like the SPEED launch video.\n")
w("Rebuild this file with `python3 build_md.py`. The post text lives in `posts.py`.\n")
w("## Clips\n")
w("| Post | File | Length | Source (scene, beat) | Shows | Status |")
w("|---|---|---|---|---|---|")
for k, (f, l, s, sh, st) in CLIPS.items(): w(f"| {k} | `{f}` | {l} | {s} | {sh} | {st} |")
w("\n## Master thread: @GordonWetzstein, weekday 8:30 am PT\n")
for k, v in posts.M.items():
    c = CLIPS.get(f"M{k}")
    w(f"### {k}/{len(posts.M)} {TITLES[k]} ({posts.xlen(v)} chars), clip: {c[0] + ', ' + c[1] if c else 'none'}\n")
    w("```text\n" + v + "\n```\n")
meta = {"brian": ("@BrianCChao", "Origin -> deep dive", "+40 min", "B"),
        "austin": ("@<austin>", "Skeptic -> evidence", "+15 min", "A"),
        "author3": ("@<author3>", "Question -> vision", "+1 h 45 min", "C")}
for i, (a, t) in enumerate(posts.Q.items(), 1):
    h, lane, dt, p = meta[a]; n = len(t)
    w(f"## Quote thread {i}: {h}, lane: {lane}, {dt}\n")
    for k, v in t.items():
        c = CLIPS[f"{p}{k}"]
        q = f" quotes master 1/{len(posts.M)}" if k == 1 else ""
        w(f"### [{k}/{n}]{q} ({posts.xlen(v)} chars), clip: {c[0]}, {c[1]}\n")
        w("```text\n" + v + "\n```\n")
w("## Reply only (do not post in a thread)\n")
w("If someone asks how this differs from SPEED:\n")
w("```text\n" + posts.REPLY_SPEED + "\n```\n")
open("x_posts.md", "w").write("\n".join(L))
print("wrote x_posts.md")
