"""Write a score and on-beat sound effects for a vague teaser."""

import argparse
import importlib.util
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'matryoshka' / 'v2_3d')]
from audio_v3 import bell, clack, pop, reverb
from common import SR, Track, note, pluck

# The keys, event cues and materials follow the action in each scene's timeline.
SCORES = {
    'darkroom': (-2, 'T_RESOLVE', 'T_LAND', 'T_HANG', 'drop'),
    'doorframe': (2, 'T_RESOLVE', 'T_MARK', 'T_GLINT', 'wood'),
    'glassblowing': (0, 'T_GLINT', 'T_LAND', 'T_SHOW', 'glass'),
    'goldfish': (5, 'T_END', 'T_LAND', 'T_WAVE', 'drop'),
    'hermit_crab': (3, 'T_WAVE', 'T_LAND', 'T_GLINT', 'wood'),
    'nautilus': (-3, 'T_RES', 'T_LAND', 'T_LIT', 'drop'),
    'pearl': (7, 'T_RESOLVE', 'T_LAND', 'T_RING', 'glass'),
    'planet': (-5, 'T_HOP', 'T_LAND', 'T_OUT', 'drop'),
    'snowflake': (4, 'T_RESOLVE', 'T_LAND', 'T_LADDER', 'glass'),
    'sunflower': (2, 'T_HOP', 'T_LAND', 'T_PETAL', 'wood'),
}

MELODY = ('D5', 'F5', 'A5', 'G5', 'F5', 'E5', 'D5', 'A4',
          'F5', 'G5', 'A5', 'D6', 'C6', 'A5', 'G5', 'E5')


def build(slug, output):
    spec = importlib.util.spec_from_file_location('clip_timeline', HERE / slug / 'timeline.py')
    timeline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(timeline)
    key, end, land, glint, material = SCORES[slug]
    resolve = getattr(timeline, end)
    beat = timeline.BEAT
    eighth = beat / 2
    track = Track(timeline.DUR)

    def add(wave, time, pan=0):
        if not np.isclose(round(time / eighth) * eighth, time):
            raise ValueError(f'{slug}: {time}s is off the eighth-note grid')
        track.add(wave, time, pan=pan)

    def pitch(name):
        return note(name) * 2 ** (key / 12)

    for i, name in enumerate(MELODY[:6]):
        add(bell(pitch(name), vol=0.046), 0.5 + i * 1.0, pan=(-1) ** i * 0.17)
    for i, name in enumerate(MELODY):
        time = 6.0 + i * beat
        add(pluck(pitch(name), 0.68, vol=0.12, seed=i), time, pan=0.2)
        if i % 4 == 0:
            bass = ('D3', 'A2', 'F3', 'A2')[i // 4]
            add(pluck(pitch(bass), 1.7, vol=0.19, seed=90 + i), time, pan=-0.21)

    for i, time in enumerate(t for t in getattr(timeline, land) if t is not None):
        size_pitch = max(0.56, 1.22 - 0.043 * i)
        if material == 'wood':
            hit = clack(size_pitch, vol=0.025, seed=20 + i)
        elif material == 'glass':
            hit = bell(pitch('A5') * size_pitch, dur=0.9, vol=0.039)
        else:
            hit = pop(size_pitch, vol=0.025)
        add(hit, time, pan=0.2 * np.sin(i))

    for i, time in enumerate(t for t in getattr(timeline, glint) if t < resolve):
        name = ('D5', 'F5', 'A5', 'D6')[i % 4]
        add(bell(pitch(name), dur=0.9, vol=0.027), time, pan=0.3 * np.sin(i))

    if slug == 'goldfish':
        for times in timeline.T_BUMP:
            for time in times:
                add(bell(pitch('E6'), dur=0.48, vol=0.024), time)
    elif slug == 'glassblowing':
        add(clack(vol=0.032), timeline.T_CRACK)
        add(bell(pitch('F5'), dur=1.0, vol=0.037), timeline.T_DROP)

    for i, name in enumerate(('D5', 'F5', 'A5', 'G5', 'F5', 'E5', 'C#5')):
        time = resolve - (7 - i) * beat
        add(pluck(pitch(name), 0.66, vol=0.10, seed=100 + i), time, pan=0.19)
    for i, name in enumerate(('D3', 'A3', 'D4', 'F4', 'A4', 'D5')):
        add(pluck(pitch(name), 2.3, vol=0.12, damp=0.998, seed=120 + i), resolve)
    add(bell(pitch('D6'), dur=2.3, vol=0.065), resolve)

    track.buf = reverb(track.buf, sec=1.65, wet=0.26)
    time = np.arange(len(track.buf)) / SR
    fade = np.clip((time - timeline.T_FADE0) / (timeline.DUR - timeline.T_FADE0), 0, 1)
    track.buf *= (0.5 + 0.5 * np.cos(np.pi * fade))[:, None]
    output.parent.mkdir(parents=True, exist_ok=True)
    track.write(output, timeline.DUR)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clip', choices=SCORES)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    build(args.clip, args.output)
