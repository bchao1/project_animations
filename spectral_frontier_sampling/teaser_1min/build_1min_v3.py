"""Spectral Tracing 1-min teaser v3: cut the picked X launch clips into one video (2026-12-23).

Each segment: trim a clip, speed it up, place it so its content sits in the band y = 30..965 px (the house caption
sits at y = -3.5, about 1012 px), overlay the caption PNGs from animation_st_1min_v3.py (CaptionPNGs), and fade
in/out 0.3 s through black. The title and end cards are the manim renders T0_Title and T9_End.

    python build_1min_v3.py [h]      (needs ffmpeg from the anim env; run by ./render.sh)

v3: c9 one line (captions_v3.json).
v2: hook captions end before the clip's own "4.7× faster on average" label (v1 overlapped it); c2 and c9
are one line (v1's two-line captions rose into the clip labels).

Clip boxes (content top/bottom px) were measured on 2026-12-23 with scratch/extent.py.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CLIPS = os.path.join(HERE, "..", "social", "clips")
NAME = "animation_st_1min_v3"
RES = "1080p60"
MAN = os.path.join(HERE, "media", "videos", NAME, RES)
CAPS = os.path.join(HERE, "media", "captions_v3")
SEG = os.path.join(HERE, "media", "segments_v3")
OUT = os.path.join(HERE, "media", "final", "SpectralTracing_1min_v3_1080p60.mp4")
W, H, FPS = 1920, 1080, 60
BAND = (30, 965)
FADE = 0.3

# parts: (file, start s, end s, speed); box: content (top, bottom) px of the source clip; caps: (id, t0, t1) in
# output seconds of the segment (t1 None = to the end).
SEGMENTS = [
    dict(name="title", parts=[(os.path.join(MAN, "T0_Title.mp4"), 0, None, 1.0)], box=None, caps=[], fade=False),
    dict(name="hook", parts=[("M0_RaceWall.mp4", 1.8, 15.58, 1.2)], box=(40, 1060),
         caps=[("c1", 0.0, 4.6), ("c2", 4.6, 9.0)]),
    dict(name="spectrogram", parts=[("M2_Spectrogram.mp4", 0.5, 20.6, 1.35)], box=(196, 764),
         caps=[("c3", 0.0, 6.8), ("c4", 6.8, 11.0), ("c5", 11.0, None)]),
    dict(name="waste", parts=[("M3_Waste.mp4", 9.5, 17.2, 1.0)], box=(172, 892),
         caps=[("c6", 0.3, None)]),
    dict(name="trace", parts=[("M4_Trace.mp4", 1.3, 19.5, 1.3)], box=(132, 980),
         caps=[("c7", 0.0, 7.0), ("c8", 7.0, None)]),
    dict(name="results", parts=[("M5_Results.mp4", 0.4, 2.9, 1.0), ("M5_Results.mp4", 8.6, 12.9, 1.0)],
         box=(92, 1060), caps=[("c9", 0.0, None)]),
    dict(name="end", parts=[(os.path.join(MAN, "T9_End.mp4"), 0, None, 1.0)], box=None, caps=[], fade=False),
]


def probe_dur(f):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f],
                       capture_output=True, text=True, check=True)
    return float(r.stdout.strip())


def place(box):
    top, bot = box
    span = BAND[1] - BAND[0]
    s = min(1.0, span / (bot - top))
    w, h = int(round(W * s / 2) * 2), int(round(H * s / 2) * 2)
    y = BAND[0] + (span - s * (bot - top)) / 2 - s * top
    return s, (W - w) // 2, int(round(y)), w, h


def build(seg, k):
    inputs, chains, labels, dur = [], [], [], 0.0
    for j, (f, a, b, sp) in enumerate(seg["parts"]):
        f = f if os.path.isabs(f) else os.path.join(CLIPS, f)
        b = probe_dur(f) if b is None else b
        inputs += ["-i", f]
        d = (b - a) / sp
        dur += d
        pf = f"[{j}:v]trim=start={a}:end={b},setpts=(PTS-STARTPTS)/{sp},fps={FPS}"
        if len(seg["parts"]) > 1:      # short dip to black between two cuts of one segment
            pf += f",fade=t=in:st=0:d={FADE},fade=t=out:st={d - FADE:.3f}:d={FADE}"
        chains.append(pf + f"[p{j}]")
        labels.append(f"[p{j}]")
    n = len(seg["parts"])
    if n > 1:
        chains.append("".join(labels) + f"concat=n={n}:v=1:a=0[cat]")
        src = "[cat]"
    else:
        src = "[p0]"
    if seg["box"] is not None:
        s, x, y, w, h = place(seg["box"])
        chains.append(f"{src}scale={w}:{h}:flags=lanczos[sc]")
        chains.append(f"color=black:s={W}x{H}:r={FPS}:d={dur:.3f}[bg]")
        chains.append(f"[bg][sc]overlay={x}:{y}:shortest=1[v0]")
    else:
        chains.append(f"{src}null[v0]")
    cur = "[v0]"
    for i, (cid, t0, t1) in enumerate(seg["caps"]):
        t1 = dur if t1 is None else t1
        inputs += ["-loop", "1", "-framerate", str(FPS), "-i", os.path.join(CAPS, f"{cid}.png")]
        ii = n + i
        chains.append(f"{cur}[{ii}:v]overlay=0:0:shortest=1:enable='between(t,{t0},{t1})'[v{i + 1}]")
        cur = f"[v{i + 1}]"
    post = "format=yuv420p"
    if seg.get("fade", True):
        post = f"fade=t=in:st=0:d={FADE},fade=t=out:st={dur - FADE:.3f}:d={FADE}," + post
    chains.append(f"{cur}{post}[out]")
    out = os.path.join(SEG, f"{k:02d}_{seg['name']}.mp4")
    cmd = ["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", ";".join(chains), "-map", "[out]",
           "-t", f"{dur:.3f}", "-r", str(FPS), "-c:v", "libx264", "-preset", "slow", "-crf", "16",
           "-pix_fmt", "yuv420p", out]
    subprocess.run(cmd, check=True)
    print(f"{seg['name']:12s} {probe_dur(out):6.2f} s  (cut {dur:.2f} s)")
    return out


def main():
    os.makedirs(SEG, exist_ok=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    outs = [build(s, k) for k, s in enumerate(SEGMENTS)]
    lst = os.path.join(SEG, "list.txt")
    with open(lst, "w") as fh:
        fh.writelines(f"file '{o}'\n" for o in outs)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                    "-movflags", "+faststart", OUT], check=True)
    print(f"wrote {OUT}  {probe_dur(OUT):.1f} s")


if __name__ == "__main__":
    main()
