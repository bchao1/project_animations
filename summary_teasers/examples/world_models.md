# Example: world models (Sep 26, 2026)

The original prompts that produced `world_models/`, verbatim from the Claude prompt history. The filled `BRIEF`
at the end shows the same request in master-prompt form.

## Prompt 1 (Sep 26, 11:06)

> /manim make a 3b-1b-style 10-second animation illustrating these concepts and papers very compactly. since we only
> have 10 s. it should be both the high level idea, extractions of the paper figs, and most importantyl demo videos on
> their websites or github if there is any. complete instructions here. use /paper-finder to find the papers and fully
> ingest them before making the video.

Pasted with prompt 1 (the request that was forwarded to me):

> Hi Brian, I'd love to get your help making a 10 second long video clip that illustrates the concept of a world
> model. So something like atlas but with some of my own project content. this is for a video where I talk about a
> bunch of stuff advertising marlow but in these 10 seconds I'm talking about world models.
>
> So something like a few seconds of a video from cameraCtrl (2): https://hehao13.github.io/Projects-CameraCtrl-II/
> then a few seconds of : https://codeysun.github.io/generated-reality/
> then space-time control: https://github.com/19reborn/BulletTime
> and maybe spatial memory: https://spmem.github.io/
> If you could instruct your agent to generate a single 10 second long clip with a few secs each of these concepts,
> ideally with text overlay (sans serif fonts please) "Camera-controlled World Generation; ICLR 2025, ICCV 2025",
> "Interactive World Generation with Hand-object Interaction; CVPR 2026", "Space-time Controlled World Generation;
> CVPR 2026", "World Models with Spatial Memory; NeurIPS 2025"

## Prompt 2 (Sep 26, 11:17)

> you can make 10 verisions in total with different styles, but all using /manim and the core 3b1b style so that i can
> pick. final render all 1080p 60fps. no need to ask me anything, just run 10 styles and so i can pick later

## Prompt 3 (Sep 26, 21:15)

> can you make the videos into a website so that i can pick and serve it and give me a link

## Same request as a filled BRIEF

```
BRIEF
Folder name:        world_models
Theme:              world models
Context / audience: 10 s segment of a promo video about Marlowe; the speaker talks over it
Reference look:     something like Atlas, but with my project content
Length:             10 s
Style variants:     10
Final render:       1080p, 60 fps, trimmed to exactly 600 frames
Font:               sans serif (Lato)

Papers, in play order (overlay text is exact: "Title; Venue"):
1. CameraCtrl / CameraCtrl II | https://hehao13.github.io/Projects-CameraCtrl-II/ | "Camera-controlled World Generation; ICLR 2025, ICCV 2025"
2. Generated Reality          | https://codeysun.github.io/generated-reality/     | "Interactive World Generation with Hand-object Interaction; CVPR 2026"
3. BulletTime                 | https://github.com/19reborn/BulletTime            | "Space-time Controlled World Generation; CVPR 2026"
4. Spatial Memory             | https://spmem.github.io/                          | "World Models with Spatial Memory; NeurIPS 2025"
```

Result: `world_models/storyboard.md` (beats and exact text), 10 styles in `world_models/styles/`, picker site in
`world_models/site/`.
