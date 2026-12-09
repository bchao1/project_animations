"""Render the square X-thread gallery from decoded x_t frames without overlays."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "social" / "data"
KEYS = ("s7c-43", "s7c-48", "s7c-52", "s7c-6")
SIZE = 1024
GAP = 24
SIDE = (SIZE - 3 * GAP) // 2
FPS = 60
HOLD_SECONDS = 2
FULL_SIDE = 512

# One display clock for all samples, with more time for the dense late growth.
CLOCK_T = [0.0, 0.55, 1.55, 3.35, 6.45, 7.2]
CLOCK_STEP = [0, 11, 24, 36, 46, 50]


def smooth(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


class Sample:
    def __init__(self, key, sides):
        self.sides = [*sides, FULL_SIDE]
        self.steps = len(sides)
        self.previews = [
            self.load(DATA / "m1g" / key / f"xt_{step:02d}.jpg")
            for step in range(self.steps)
        ]
        self.previews.append(self.load(DATA / "m1g" / key / "final.jpg").resize(
            (SIDE, SIDE), Image.Resampling.LANCZOS
        ))

    @staticmethod
    def load(path):
        with Image.open(path) as image:
            return image.convert("RGB")

    def panel(self, step):
        if step >= self.steps:
            return self.previews[-1]
        k = min(int(step), self.steps - 1)
        fraction = step - k
        previous, current = self.sides[k], self.sides[k + 1]
        # Ease into the next recorded size over the last part of the step.
        eased = smooth((fraction - 0.26) / 0.74)
        size = round(SIDE * (previous + (current - previous) * eased) / FULL_SIDE)
        panel = Image.new("RGB", (SIDE, SIDE), "#161618")
        old_image = self.previews[k].resize((size, size), Image.Resampling.LANCZOS)
        new_image = self.previews[k + 1].resize((size, size), Image.Resampling.LANCZOS)
        origin = (SIDE - size) // 2
        panel.paste(Image.blend(old_image, new_image, smooth(fraction)), (origin, origin))
        return panel


def render(samples, preview, output):
    rate = 15 if preview else FPS
    size = SIZE // 2 if preview else SIZE
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{size}x{size}",
        "-framerate", str(rate), "-i", "-", "-an",
        "-c:v", "libx264", "-threads", "4", "-preset", "fast" if preview else "slow",
        "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
    ]
    if not preview:
        command += [
            "-an", "-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "29",
            "-threads", "4", "-row-mt", "1", "-deadline", "good", "-cpu-used", "3",
            "-pix_fmt", "yuv420p", str(output.with_suffix(".webm")),
        ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for frame_index in range(round(rate * (CLOCK_T[-1] + HOLD_SECONDS))):
            t = frame_index / rate
            step = float(np.interp(t, CLOCK_T, CLOCK_STEP))
            frame = Image.new("RGB", (SIZE, SIZE), "#09090b")
            for index, sample in enumerate(samples):
                x = GAP + index % 2 * (SIDE + GAP)
                y = GAP + index // 2 * (SIDE + GAP)
                frame.paste(sample.panel(step), (x, y))
            if preview:
                frame = frame.resize((size, size), Image.Resampling.LANCZOS)
            encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise subprocess.CalledProcessError(encoder.returncode, command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "personal_website_video.mp4")
    args = parser.parse_args()
    metadata = json.loads((DATA / "m1g" / "meta.json").read_text())
    samples = [Sample(key, metadata[key]["sides"]) for key in KEYS]
    if args.preview and args.output == parser.get_default("output"):
        parser.error("--preview requires a separate --output path")
    render(samples, args.preview, args.output)


if __name__ == "__main__":
    main()
