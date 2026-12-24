# Night Garden

This is a standalone Matryoshka teaser for Spectral Tracing. The old project supplied the storyboard and shared brief. The model, lacquer art, renderer, and score live in this folder.

## Render

The Rhoda `anim` environment supplies NumPy, SciPy, Pillow, ModernGL, and FFmpeg. The launcher needs Mesa llvmpipe, Landlock ABI 4 or newer, and libseccomp.

```bash
cd /home/bchao/project_animations/matryoshka_codex
/home/bchao/miniforge3/envs/anim/bin/python sandbox.py
```

The master is `media/Night_Garden_v1_1080p60.mp4`. The clip runs for 20.5 seconds. The picture and the last chord fade together. The renderer uses Mesa on the CPU.

For stills, pass `--size 640x360 --stills 0 4.5 8.5 12.8 18.5`. The stills go in `scratch/stills/`. Read [storyboard.md](storyboard.md) for the beats and source schedule.

## Isolation

Run through `sandbox.py`. It allows writes in this folder and read access to the runtime and system files. Landlock blocks the rest of the home directory. Seccomp blocks new sockets and connections. The build uses no artwork or code from the earlier cut.
