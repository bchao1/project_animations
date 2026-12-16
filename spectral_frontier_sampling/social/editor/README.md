# Thread editor for the Spectral Tracing X launch

The editor is a claude.ai artifact page: https://claude.ai/artifact/2sqnkUM7CyPiYDb4XyCdqR (private to Brian).
The page has three tabs. Threads: each post's text beside its clip, with comments on the text or on a clip at a timestamp. Co-author posts: other people add their own posts that quote a post of the two threads (posts with `thread: "community"`, plus `account` and `quotes`). Clip library: all 20 clips, unused and used, with "Put in post". A post can also hold `clipNote`, a spec for a clip that still needs to be made.

## Who writes the text

Rule from Brian (2026-12-05): Gemini writes all thread text. Claude Code only orchestrates.

| Task | Model | Command |
|---|---|---|
| Planning, analysis, "what should this post say" | Gemini 4 Neon (`gemini-4-neon-high`) | `python3 gemini.py plan` |
| Edits and rewrites of post text | Gemini 4 Hydrogen (`gemini-4-hydrogen-high`) | `python3 gemini.py edit` |
| Page code, clips, data plumbing | Claude Code | |

Both models run through `~/.local/bin/agy-paid` (the Antigravity CLI on the Gemini API key).

## Files

| File | Role |
|---|---|
| `index.html` | The page source. Publish it with the Artifact tool, and keep the `clips/*.mp4` files published beside it. |
| `gemini.py` | Builds the prompt (paper abstract and intro, facts, clip list, current threads), runs Gemini, and turns edits into database writes. |
| `seed_state.json` | The first state of the page (Brian's 2026-12-05 drafts plus draft 3 from `posts.py`). |
| `runs/` | Prompts and answers. Git ignores this folder because it holds unpublished paper text. |

## Page database

| Collection | One document per | Fields |
|---|---|---|
| `threads` | thread | `name`, `account`, `lane`, `order` |
| `posts` | post | `thread` (master, brian or community), `order`, `text`, `clip`, `clipNote`, `account` and `quotes` (community only), `source`, `ref` (earlier draft), `updatedAt`, `updatedBy` |
| `comments` | comment | `post`, `target` (text or video), `quote`, `clip`, `t` (seconds), `body`, `status` (open, proposed, done, dismissed), `reply`, `replyBy` |
| `versions` | saved old text | `post`, `text`, `by`, `note`, `at` |
| `proposals` | proposed new text for one post | `post`, `before` (the post text when proposed), `text`, `by`, `note`, `label`, `comments` (ids it handles), `status` (open, accepted, rejected), `at`, `decidedBy`, `decidedAt` |
| `notes` | Gemini planning note | `title`, `body` (Markdown), `by`, `model`, `at` |

## Apply the comments

1. Read the database with ArtifactData `list` and `out_dir=<dir>` for `posts`, `comments` and `threads`.
2. Run `python3 gemini.py edit --state <dir> --out edits.json`. Hydrogen rewrites the posts that open comments touch.
3. Run `python3 gemini.py writes --state <dir> --edits edits.json --versions comments/<id>=<v> --label "<short tag>" --out writes.json`. Take the versions from the list result, because the `out_dir` files do not include them.
4. Send `writes.json` as one ArtifactData `batch`.

Rule from Brian (2026-12-06): an edit never overwrites a post. The batch adds one `proposals` document per changed post and sets each handled comment to `proposed`. The page shows the proposal above its post: the current text on the left and the proposed text on the right, with removed words in red and added words in green. Brian picks one of three buttons:

- Use proposed: the page saves the current text to `versions`, writes the proposed text to the post, and sets the comments to `done`.
- Use, then edit: the same, and the cursor goes into the post text.
- Keep current: the proposal becomes `rejected`, and its comments open again.

When a post has more than one open proposal, the page shows each one. Using one rejects the others. "Past proposals" under a post lists the decided ones, with "Show again".

For a planning question, write the question to a file and run `python3 gemini.py plan --state <dir> --task <file> --out note.md`. Then save the answer as a `notes` document.

## Size limit

One version of the page holds at most 256 MiB of files, and one file at most 15 MB. On 2026-12-06 Brian had the
fun teasers F1 to F10 and six of the seven Goldilocks clips removed (only `C4_Goldilocks_p14` stays). The page then
holds 33 clips, about 205 MB, so about 63 MB is free. F11_Dolls3D is the dolls v3 master itself (14.0 MB, 60 fps). On 2026-12-07 F12_Lanterns and F13_SnowGlobes were added (Claude's vague teasers from `fun_teasers/vague_claude/`, c1). Their masters are 22 MB and 17 MB, so the page copies are 2-pass encodes at 5 Mbit/s (about 13.7 MB each). Later that day F14_Dolls3Dv4 (dolls v4, the realistic look, a 2-pass copy at 5 Mbit/s, 13.7 MB) and F15_StackingCups (the c1 master, 11.5 MB) were added. The page now holds 37 clips, about 258 MB (246 MiB), so only about 10 MiB is free. On 2026-12-09 M8_Video was replaced by v7 (lossless frames, per-clip speedups; the page copy is a 2-pass
encode at 6.1 Mbit/s, 13.7 MB, up from 9.0 MB). The page then held 37 clips and the page file, about 232.7 MB, so
about 35 MB is free. The full-quality master is `clips/M8_Video_master.mp4`.

On 2026-12-09 E17_Ideogram8K (6.5 MB) was added for post brian2-07 (page version 33), so about 28 MB is free.
