# Edit brief: Spectral Tracing X launch posts

You edit the X (Twitter) launch posts for the paper "Spectral Tracing". The paper is under CVPR 2027 review. The posts go out on Gordon Wetzstein's account (master thread) and on three co-author accounts (quote threads).

## Files

| File | Role |
|---|---|
| `posts.py` | The post text. Edit only this file for text changes. |
| `build_md.py` | The clip plan (`CLIPS`) and the layout of `x_posts.md`. Edit it only for clip changes. |
| `x_posts.md` | Generated output. Do not edit it by hand. |

After each edit, run these two commands in this folder:

1. Run `python3 posts.py`. It prints the character count of each post. X counts each URL as 23 characters.
2. Run `python3 build_md.py`. It writes `x_posts.md`.

The check for master post 1 must print `True`. That check needs "Spectral Tracing", "Introducing" and a "?" in the first 280 characters.

## The main goal: the launch must stand alone

Spectral Tracing builds on the earlier SPEED paper (Spectral Progressive Diffusion). Gordon launched SPEED on X on 2026-05-19. The new launch must read as a new method, not as a follow-up to SPEED. It must also show that the method is different, but it must not explain the difference from SPEED.

Follow these rules:

1. Do not write the name SPEED in any post. The only exception is `REPLY_SPEED` in `posts.py`. That text is a reply for people who ask, and it never goes in a thread.
2. Do not open with the cost of DiT compute or with "progressive samplers". The SPEED launch opened that way.
3. Do not use these phrases from the SPEED launch: "scaling crisis", "hitting a wall", "spectral autoregression", "plug-and-play", "do we need high resolution at every step".
4. Do not write "dataset average", "dataset fit" or "dataset statistics". Only SPEED times its stages from a dataset fit, so these words point at SPEED.
5. Lead with what is new. Each image has its own spectral frontier (the highest frequency that has come out of the noise). The sampler reads that frontier while it samples and grows the latent in small steps. It has no fixed stages.
6. When you contrast the method with older methods, say "fixed schedules" or "fixed stages" for the whole group. Better: say what Spectral Tracing does, and do not describe what others do wrong.

## Facts and numbers

Do not invent or round numbers. Each number in the posts comes from the paper source:

- `/home/bchao/wavelet-diffusion/submission/adaptive-speed-cvpr2027/sec/0_abstract.tex`
- `/home/bchao/wavelet-diffusion/submission/adaptive-speed-cvpr2027/sec/1_intro.tex`
- `/home/bchao/wavelet-diffusion/submission/adaptive-speed-cvpr2027/sec/4_experiments.tex`

The numbers in post 6 (4K: 6.75x, text spelled right more often) come from research notes, not from the paper. Keep them as they are.

The file `/home/bchao/slides/assets/papers/sfs/CONTEXT.md` gives background on the method. It is from 2026-10-29. It uses an old method name ("SFS") and has numbers that changed later. Use it to understand the method. Do not take numbers from it.

## How the first drafts were written

Claude wrote the drafts with the `x-thread` skill: `/home/bchao/paper-agents/x-thread/SKILL.md`. That file gives the beat sheet for the master thread, the "lanes" for the quote threads (origin, skeptic, question) and a checklist. Use the lanes and the checklist.

Two parts of the skill conflict with the main goal. Do not use them:

1. The hook pattern in beat 1 ("[Task] is hitting a wall / scaling crisis because ..."). It comes from the SPEED launch.
2. "Set B" in `references/exemplars.md`. That set is the full SPEED launch. Set A (Foveated Diffusion) is a good model for voice and length.

## Writing style

The author wants plain English. The full rules are in `/home/bchao/.claude/skills/simple-english/SKILL.md`. The most important rules are:

1. Use short sentences, active voice and plain words.
2. Do not use em-dashes or semicolons.
3. Do not use hype words ("game-changing", "revolutionary", "seamless") or hashtags.
4. Use emoji only as 🧵 on master post 1 and 📄 🌐 as link bullets.
5. Make each content post 250 to 500 characters.
6. Make sure that each post makes sense alone on the timeline: one idea, one clip, one number.

## Clips

Each content post has a clip. The plan is the `CLIPS` table in `build_md.py`. Some rendered clips still show SPEED on screen. `clips/M5_Results.mp4` has a SPEED column, and C1 needs a new render. These rows already have notes. If you change a post, make sure that its clip still matches the text.

## Do not

- Do not commit or push. The `project_animations` repo is public. The author reviews and commits.
- Do not change author handles, links or placeholders such as `@<austin>`.
- Do not edit files outside this folder.
