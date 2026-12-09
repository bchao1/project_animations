"""Render the square X-thread gallery from decoded x_t frames and measured speedups."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "social" / "data"
KEYS = ("s7c-43", "s7c-48", "s7c-52", "s7c-6")
SIZE = 1024
GAP = 24
SIDE = (SIZE - 3 * GAP) // 2
FPS = 60
HOLD_START = 7.8
HOLD_SECONDS = 2
FULL_SIDE = 512
AMBER = "#ffca28"
PURPLE = "#ea93ff"

# One display clock for all samples, with more time for the dense late growth.
CLOCK_T = [0.0, 0.55, 1.55, 3.35, 6.45, 7.2]
CLOCK_STEP = [0, 11, 24, 36, 46, 50]


def smooth(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


class Sample:
    def __init__(self, key, sides, speedup, font, small_font, speed_font):
        self.sides = [*sides, FULL_SIDE]
        self.steps = len(sides)
        self.previews = [
            self.load(DATA / "m1g" / key / f"xt_{step:02d}.jpg")
            for step in range(self.steps)
        ]
        self.previews.append(self.load(DATA / "m1g" / key / "final.jpg").resize(
            (SIDE, SIDE), Image.Resampling.LANCZOS
        ))
        self.badges = {}
        for side in set(self.sides):
            badge = Image.new("RGBA", (173, 77))
            draw = ImageDraw.Draw(badge)
            draw.text((14, 18), "Latent grid", font=small_font, fill="#e4e0d9", anchor="lt")
            draw.text((14, 40), f"{side} × {side}", font=font, fill=AMBER, anchor="lt")
            self.badges[side] = badge

        self.speed_badge = Image.new("RGBA", (226, 88))
        draw = ImageDraw.Draw(self.speed_badge)
        draw.rounded_rectangle((0, 0, 225, 87), 11, fill=(12, 12, 14, 232))
        draw.text((14, 13), f"{speedup:.2f}× faster", font=speed_font, fill=PURPLE, anchor="lt")
        draw.text((14, 55), "vs. full resolution", font=small_font, fill="#e4e0d9", anchor="lt")
        self.finished_panel = self.result_panel(1)

    def result_panel(self, opacity):
        panel = self.previews[-1].copy()
        mask = self.speed_badge.getchannel("A").point(lambda alpha: round(alpha * opacity))
        panel.paste(self.speed_badge, (20, SIDE - 108), mask)
        return panel

    @staticmethod
    def load(path):
        with Image.open(path) as image:
            return image.convert("RGB")

    def trace_point(self, step, side):
        return 184 + 234 * step / self.steps, 60 - 44 * (side - self.sides[0]) / (
            FULL_SIDE - self.sides[0]
        )

    def panel(self, step, opacity):
        if step == self.steps and opacity <= 0:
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
        if opacity <= 0:
            return panel

        # Draw a staircase through the measured states on the same scale in each tile.
        # Only the square itself uses eased motion during the step boundary.
        badge = Image.new("RGBA", (436, 77))
        draw = ImageDraw.Draw(badge)
        draw.rounded_rectangle((0, 0, 435, 76), 11, fill=(12, 12, 14, 232))
        shown_side = current if step >= self.steps else previous
        badge.alpha_composite(self.badges[shown_side])
        draw.line(((184, 16), (418, 16)), fill="#464448", width=1)
        draw.line(((184, 60), (418, 60)), fill="#464448", width=1)
        points = [self.trace_point(0, self.sides[0])]
        for j in range(1, int(step) + 1):
            points.append(self.trace_point(j, self.sides[j - 1]))
            points.append(self.trace_point(j, self.sides[j]))
        endpoint = self.trace_point(step, shown_side)
        points.append(endpoint)
        draw.line(points, fill=AMBER, width=2)
        x, y = endpoint
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=AMBER)
        mask = badge.getchannel("A").point(lambda alpha: round(alpha * opacity))
        panel.paste(badge, (20, SIDE - 97), mask)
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
        for frame_index in range(round(rate * (HOLD_START + HOLD_SECONDS))):
            t = frame_index / rate
            step = float(np.interp(t, CLOCK_T, CLOCK_STEP))
            opacity = 1 - smooth((t - 7.2) / 0.4)
            speed_opacity = smooth((t - 7.6) / (HOLD_START - 7.6))
            frame = Image.new("RGB", (SIZE, SIZE), "#09090b")
            for index, sample in enumerate(samples):
                x = GAP + index % 2 * (SIDE + GAP)
                y = GAP + index // 2 * (SIDE + GAP)
                if t >= HOLD_START:
                    panel = sample.finished_panel
                elif speed_opacity > 0:
                    panel = sample.result_panel(speed_opacity)
                else:
                    panel = sample.panel(step, opacity)
                frame.paste(panel, (x, y))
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
    speed_metadata = json.loads((DATA / "m1ga" / "meta.json").read_text())
    font_path = subprocess.check_output(
        ["fc-match", "CMU Serif", "-f", "%{file}"], text=True
    )
    math_font_path = subprocess.check_output(
        ["fc-match", "Latin Modern Math", "-f", "%{file}"], text=True
    )
    font = ImageFont.truetype(math_font_path, 30)
    small_font = ImageFont.truetype(font_path, 20)
    speed_font = ImageFont.truetype(math_font_path, 36)
    samples = [
        Sample(key, metadata[key]["sides"], speed_metadata[key]["spd"], font, small_font, speed_font)
        for key in KEYS
    ]
    if args.preview and args.output == parser.get_default("output"):
        parser.error("--preview requires a separate --output path")
    render(samples, args.preview, args.output)


if __name__ == "__main__":
    main()
