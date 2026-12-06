"""Run Gemini (Antigravity CLI, agy-paid) on the X thread text.

Rule (Brian, 2026-12-05): every thread TEXT task goes to Gemini through agy-paid.
  plan  -> Gemini 4 Neon      (analysis, planning, "what should this post say")
  edit  -> Gemini 4 Hydrogen  (rewrites and edits that change post text)
Claude Code only orchestrates: it reads the editor page's database, calls this script,
and writes the result back to the page.

Usage (state = state.json, or the folder that ArtifactData list wrote with out_dir):
  python3 gemini.py plan   --state DB_DIR --task task.txt [--out out.md]
  python3 gemini.py edit   --state DB_DIR [--out edits.json]
  python3 gemini.py rewrite --state DB_DIR --task task.txt [--out out.md]   # Hydrogen, free-form rewrite task
  python3 gemini.py match  --state DB_DIR [--out match.json]                # Neon: best clip per post, or a new-clip spec

Thread first, clips second (Brian, 2026-12-05): every task sees the rendered clips as good options to use, but the
story leads. Where no clip shows a post's point, Gemini proposes a new clip spec (stored in the post's clipNote).
`match` re-pairs every post with the best clip. --no-clips hides the clip list for a pure text pass.
  python3 gemini.py writes --state DB_DIR --edits edits.json --out writes.json   # proposals batch for ArtifactData

Loop for "apply the comments":
  1. ArtifactData list posts, comments, threads with out_dir=DB_DIR
  2. gemini.py edit -> edits.json (Hydrogen)
  3. gemini.py writes -> writes.json, then ArtifactData batch with those writes.
     Writes never touch post text (Brian, 2026-12-06): each edit becomes a doc in `proposals`
     {post, before, text, by, note, label, comments, status: open, at}. The page shows Current | Proposed side by side
     and Brian picks: "Use proposed" saves the old text to versions and updates the post, "Keep current" rejects it.
     Comments an edit handles get status "proposed" with Hydrogen's note (done on use, open again on reject).
     Pass --versions comments/abc=1 with the versions the list result printed.

state.json = {"threads": [...], "posts": [...], "comments": [...]} as stored by the editor page.
Prompts and answers go to editor/runs/ (git-ignored: they hold unpublished paper text).
"""
import argparse, datetime, json, os, re, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
PAPER = Path("/home/bchao/wavelet-diffusion/submission/adaptive-speed-cvpr2027/sec")
CLIP_README = HERE.parent / "clips" / "README.txt"
AGY = os.path.expanduser("~/.local/bin/agy-paid")
MODELS = {"plan": "gemini-4-neon-high", "match": "gemini-4-neon-high", "edit": "gemini-4-hydrogen-high", "rewrite": "gemini-4-hydrogen-high"}

STYLE = """Writing rules for every post:
- Plain English: short sentences, active voice, plain words. No em-dashes, no semicolons.
- No hype words (game-changing, revolutionary, seamless) and no hashtags.
- Emoji only as the thread emoji on master post 1 and as link bullets in the credits post.
- One idea, one clip and, where the paper has one, one number per post. Each post must make sense alone on the timeline.
- Never invent or round numbers. Use only numbers from the paper text or the FACTS list below.
- Keep @handles, links and placeholders such as @<author4> exactly as they are.
- The master thread (Gordon's account) must read as a standalone new method. Gordon launched the earlier paper
  SPEED (Spectral Progressive Diffusion) on X in May 2026; the master thread must not read as its sequel.
  Brian's own quote thread may name SPEED as his earlier work (his choice)."""

FACTS = """FACTS outside the paper text (from research notes; usable as written):
- 4096x4096 (above FLUX.2 [klein]'s 4 MP training size): ours 6.75x faster than full resolution over 58 prompts.
  Text in 4K images: exact OCR string match 29/50 ours vs 20/50 full resolution.
- Speedup grows with resolution. One prompt (the clip E11 walk-through): 1.4x at 1K, 4.7x at 2K, 6.5x at 4K.
  Mean over the 58 shared cinematic prompts: 1.65x at 1K, 4.77x at 2K, 6.75x at 4K (E11 ending shows these).
- Smoothest 5% of prompts: 5.45x. Most detailed 5%: 3.94x (2K, FLUX.2 [klein]).
- Ablation: per-image timing on a fixed 2-stage ladder reaches 2.80x; tracing the frontier in small steps reaches 4.73x.
- Wan2.2-TI2V-5B at 4x its native pixel count: 1.90x. Self-Forcing (4-step, 720p): 1.42x.
- Full resolution spends 83% of its compute on noise-dominated frequencies (clip M3).
- Overhead: a couple of FFTs per step, no extra network calls, no training.
- 2K image quality: comparable to full resolution; at the same speed it beats TeaCache, Bottleneck Sampling and RALU.
- Stacking: 2.5x faster than 4-step distilled FLUX.2 [klein] alone, 2.8x faster than TeaCache alone, 4.0x faster than SpargeAttn alone.
- Video: 1.46x on Wan2.2-TI2V-5B (bidirectional), 1.42x on Self-Forcing (autoregressive), comparable video quality.
- M1_Race clip: climber prompt, full resolution 70.5 s vs ours 13.2 s (5.3x) on one wall clock.
- SPEED = Spectral Progressive Diffusion (Xiao, Chao, Yariv, Wetzstein, arXiv 2605.18736), Brian's earlier paper.
  Its venue is confirmed by Brian (2026-12-06): NeurIPS 2026."""


def paper_text():
    out = []
    for f in ["0_abstract.tex", "1_intro.tex"]:
        lines = [l for l in (PAPER / f).read_text().splitlines() if not l.lstrip().startswith("%")]
        t = "\n".join(lines)
        t = re.sub(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", "", t, flags=re.S)
        out.append(f"--- {f} ---\n{t.strip()}")
    return "\n\n".join(out).replace("\\method", "Spectral Tracing").replace("\\abbrv", "Spectral Tracing")


def clip_catalog():
    t = CLIP_README.read_text()
    a, b = t.find("Main thread clips"), t.find("Render the clips again")
    return t[a:b].strip()


def load_state(path):
    path = Path(path)
    if path.is_file():
        return json.loads(path.read_text())
    st = {"threads": [], "posts": [], "comments": [], "versions": []}
    for col in st:
        for f in sorted((path / col).glob("*.json")) if (path / col).is_dir() else []:
            d = json.loads(f.read_text())
            body = d.get("data", d)
            st[col].append({"id": d.get("id", f.stem), "_version": d.get("version"), **body})
    return st


def thread_text(state):
    by_thread = {t["id"]: t for t in state.get("threads", [])}
    posts = sorted(state["posts"], key=lambda p: (by_thread.get(p["thread"], {}).get("order", 9), p.get("order", 0)))
    n_in = {}
    for p in posts: n_in[p["thread"]] = n_in.get(p["thread"], 0) + 1
    seen = {}
    lines, cur = [], None
    for p in posts:
        if p["thread"] != cur:
            cur = p["thread"]; th = by_thread.get(cur, {})
            lines.append(f"\n=== Thread: {th.get('name', cur)} ({th.get('account', '')}) ===")
        seen[p["thread"]] = seen.get(p["thread"], 0) + 1
        lines.append(f"\n[post id {p['id']}] {seen[p['thread']]}/{n_in[p['thread']]}  clip: {p.get('clip') or 'none'}\n{p['text']}")
    return "\n".join(lines)


def run(mode, prompt, out):
    RUNS.mkdir(exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    (RUNS / f"{stamp}_{mode}_prompt.txt").write_text(prompt)
    cmd = [AGY, "--model", MODELS[mode], "--mode", "plan", "-p", prompt, "--output-format", "json"]
    r = subprocess.run(cmd, cwd=RUNS, capture_output=True, text=True, timeout=1800)
    try:
        res = json.loads(r.stdout)
    except json.JSONDecodeError:
        sys.exit(f"agy failed ({r.returncode}):\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    text = res.get("response", "")
    (RUNS / f"{stamp}_{mode}_answer.txt").write_text(text)
    if out:
        Path(out).write_text(text)
    print(text)
    print(f"\n[{MODELS[mode]} | {res.get('duration_seconds', 0):.0f} s | tokens {res.get('usage', {}).get('total_tokens')}"
          f" | run {stamp}]", file=sys.stderr)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["plan", "edit", "writes", "rewrite", "match"])
    ap.add_argument("--no-clips", action="store_true", help="hide the clip list for a pure text pass")
    ap.add_argument("--edits")
    ap.add_argument("--versions", default="", help="writes: col/id=version,... from the ArtifactData list result "
                    "(out_dir files do not carry the version)")
    ap.add_argument("--label", default="", help="writes: short tag shown on each proposal, e.g. 'x-thread skill rewrite'")
    ap.add_argument("--by", default="gemini-hydrogen", help="writes: author id shown on each proposal")
    ap.add_argument("--state", required=True)
    ap.add_argument("--task", help="plan: file or text with the question")
    ap.add_argument("--out")
    a = ap.parse_args()
    state = load_state(a.state)
    if a.mode == "writes":
        vers = dict(kv.split("=") for kv in a.versions.split(",") if "=" in kv)
        for col in ("posts", "comments"):
            for d in state[col]:
                if f"{col}/{d['id']}" in vers: d["_version"] = int(vers[f"{col}/{d['id']}"])
        return make_writes(state, json.loads(Path(a.edits).read_text()), a.out or "writes.json", a.label, a.by)
    ctx = (f"You are helping write an X (Twitter) launch for the research paper 'Spectral Tracing' "
           f"(CVPR 2027 submission). Do not edit any files. Answer in the chat only.\n\n{STYLE}\n\n{FACTS}\n\n"
           f"PAPER TEXT (abstract and introduction):\n{paper_text()}\n\n"
           + (f"VIDEO CLIPS already rendered (all good options to use; the thread's story leads, and a post may "
              f"instead ask for a new clip when none of these shows its point):\n{clip_catalog()}\n\n"
              if (not a.no_clips or a.mode == "match") else "")
           + f"CURRENT THREADS:\n{thread_text(state)}\n")
    if a.mode == "match":
        task = ("Pair every post of the main thread and Brian's thread with the clip that shows what the post says. "
                "A clip may be used once. If no clip shows the post's point well, say so and write a short spec for a "
                "new clip (what the viewer sees in the first 2 s, then the beats, about 10 to 20 s). Credits and "
                "sign-off posts need no clip. Return ONLY one JSON object: {\"posts\": [{\"post\": \"<id>\", "
                "\"clip\": \"<clip name or empty>\", \"fit\": \"good|weak|none\", \"new_clip\": \"<spec or empty>\"}]}")
        text = run("match", ctx + "\n\nTASK:\n" + task, None)
        m = re.search(r"\{.*\}", text, re.S)
        Path(a.out or "match.json").write_text(json.dumps(json.loads(m.group(0)), indent=1, ensure_ascii=False))
        return
    if a.mode in ("plan", "rewrite"):
        task = Path(a.task).read_text() if a.task and os.path.exists(a.task) else (a.task or "")
        run(a.mode, ctx + "\n\nTASK:\n" + task, a.out)
    else:
        open_c = [c for c in state.get("comments", []) if c.get("status", "open") == "open"]
        if not open_c:
            sys.exit("no open comments")
        cl = "\n".join(
            f"- comment {c['id']} on post {c['post']} ({c.get('target', 'text')}"
            + (f", video {c.get('clip')} at {c.get('t', 0):.1f} s" if c.get('target') == 'video' else "")
            + (f", about the words: \"{c['quote']}\"" if c.get('quote') else "") + f"): {c['body']}"
            for c in open_c)
        task = (f"Brian left these comments on the posts:\n{cl}\n\nRewrite only the posts these comments touch. "
                "For a video comment, change the text only if the comment asks for a text change; otherwise "
                "leave the post text unchanged and say what to change in the clip. Return ONLY one JSON object, "
                "no prose around it:\n{\"edits\": [{\"post\": \"<post id>\", \"text\": \"<full new post text>\", "
                "\"comments\": [\"<comment ids handled>\"], \"note\": \"<one plain sentence on what changed>\"}], "
                "\"clip_notes\": [{\"comment\": \"<id>\", \"note\": \"<what to change in the clip>\"}]}")
        if a.task:  # e.g. a Neon plan for structural comments; Hydrogen follows it
            plan = Path(a.task).read_text() if os.path.exists(a.task) else a.task
            task += "\n\nPLAN TO FOLLOW (from the planning model; it decides structure, you write the text):\n" + plan
        text = run("edit", ctx + "\n\nTASK:\n" + task, None)
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            sys.exit("no JSON in the Hydrogen answer")
        edits = json.loads(m.group(0))
        Path(a.out or "edits.json").write_text(json.dumps(edits, indent=1, ensure_ascii=False))
        print(f"wrote {a.out or 'edits.json'}", file=sys.stderr)


def make_writes(state, edits, out, label="", by="gemini-hydrogen"):
    """Turn Hydrogen's edits into one ArtifactData batch of proposals (files next to `out`). Post text is never written."""
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    posts = {p["id"]: p for p in state["posts"]}; coms = {c["id"]: c for c in state["comments"]}
    d = Path(out).resolve().parent / (Path(out).stem + "_docs"); d.mkdir(exist_ok=True)
    writes, k = [], 0
    def put(op, col, doc, data, ver=None):
        nonlocal k
        k += 1; f = d / f"{k:03d}_{col}_{doc}.json"; f.write_text(json.dumps(data, ensure_ascii=False))
        w = {"op": op, "collection": col, "doc_id": doc, "file_path": str(f)}
        if ver: w["if_version"] = ver
        writes.append(w)
    stamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    for e in edits.get("edits", []):
        p = posts.get(e["post"])
        if not p or not e.get("text") or e["text"].strip() == (p.get("text") or "").strip():
            continue
        handled = [cid for cid in e.get("comments", []) if cid in coms]
        put("set", "proposals", f"p{stamp}-{p['id']}", {"post": p["id"], "before": p.get("text", ""), "text": e["text"],
            "by": by, "note": e.get("note", ""), "label": label, "comments": handled, "status": "open", "at": now})
        for cid in handled:
            c = coms.pop(cid)
            put("update", "comments", cid, {"status": "proposed", "reply": "Proposal ready: " + e.get("note", "see the proposal above the post."),
                "replyBy": by}, c.get("_version"))
    for n in edits.get("clip_notes", []):
        c = coms.get(n.get("comment"))
        if c:
            put("update", "comments", c["id"], {"reply": "Clip change needed: " + n.get("note", ""), "replyBy": by},
                c.get("_version")); coms.pop(c["id"])
    Path(out).write_text(json.dumps(writes, indent=1))
    print(f"wrote {out}: {len(writes)} writes ({sum(w['collection'] == 'proposals' for w in writes)} proposals)", file=sys.stderr)


if __name__ == "__main__":
    main()
