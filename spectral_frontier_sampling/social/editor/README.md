# Thread editor for the Spectral Tracing X launch

The editor is a claude.ai artifact page: https://claude.ai/artifact/2sqnkUM7CyPiYDb4XyCdqR (private to Brian).
Each post shows its text beside its video clip. Brian types in a post, picks a clip, and leaves comments on the text or on a clip at a timestamp.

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
| `posts` | post | `thread`, `order`, `text`, `clip`, `source`, `ref` (earlier draft), `updatedAt`, `updatedBy` |
| `comments` | comment | `post`, `target` (text or video), `quote`, `clip`, `t` (seconds), `body`, `status` (open, done, dismissed), `reply`, `replyBy` |
| `versions` | saved old text | `post`, `text`, `by`, `note`, `at` |
| `notes` | Gemini planning note | `title`, `body` (Markdown), `by`, `model`, `at` |

## Apply the comments

1. Read the database with ArtifactData `list` and `out_dir=<dir>` for `posts`, `comments` and `threads`.
2. Run `python3 gemini.py edit --state <dir> --out edits.json`. Hydrogen rewrites the posts that open comments touch.
3. Run `python3 gemini.py writes --state <dir> --edits edits.json --versions posts/<id>=<v>,comments/<id>=<v> --out writes.json`. Take the versions from the list result, because the `out_dir` files do not include them.
4. Send `writes.json` as one ArtifactData `batch`. The page shows the new text at once, keeps the old text under History, and marks each comment done with Hydrogen's note.

For a planning question, write the question to a file and run `python3 gemini.py plan --state <dir> --task <file> --out note.md`. Then save the answer as a `notes` document.
