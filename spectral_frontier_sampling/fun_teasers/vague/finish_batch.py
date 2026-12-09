"""Encode each master as soon as its scheduled GPU render finishes writing frames."""

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
FFPROBE = Path('/home/bchao/miniforge3/envs/anim/bin/ffprobe')


def load_timeline(path):
    spec = importlib.util.spec_from_file_location('timeline', path)
    timeline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(timeline)
    return timeline


def verify_master(slug, timeline):
    master = HERE / slug / 'media' / 'final' / f'ST_{slug}_v1_1080p60.mp4'
    probe = subprocess.check_output([str(FFPROBE), '-v', 'error', '-show_streams',
                                     '-show_format', '-of', 'json', str(master)], text=True)
    info = json.loads(probe)
    video = next(stream for stream in info['streams'] if stream['codec_type'] == 'video')
    audio = next(stream for stream in info['streams'] if stream['codec_type'] == 'audio')
    output = info['format']
    actual = (video['width'], video['height'], video['avg_frame_rate'], video['nb_frames'], audio['codec_name'])
    expected = (1920, 1080, '60/1', str(timeline.NFRAMES), 'aac')
    if actual != expected or abs(float(output['duration']) - timeline.DUR) > 1 / timeline.FPS:
        raise ValueError(f'Unexpected master format for {slug}: {actual}, {output["duration"]} s')
    print(f'{master} | {output["duration"]} s | {output["size"]} bytes', flush=True)


def finish(slugs, timeout):
    pending = {slug: load_timeline(HERE / slug / 'timeline.py') for slug in slugs}
    deadline = time.monotonic() + timeout * 3600
    errors = set()
    print('Waiting for ' + ', '.join(pending), flush=True)
    while pending and time.monotonic() < deadline:
        for slug, timeline in list(pending.items()):
            frames = HERE / slug / 'media' / 'frames_v1'
            if not (frames / f'f_{timeline.NFRAMES - 1:04}.png').is_file():
                continue
            if any(not (frames / f'f_{i:04}.png').is_file() for i in range(timeline.NFRAMES)):
                continue
            try:
                subprocess.run(['bash', str(HERE / 'encode.sh'), slug], check=True)
                verify_master(slug, timeline)
            except (subprocess.CalledProcessError, ValueError) as error:
                print(f'{slug}: {error}', flush=True)
                errors.add(slug)
            del pending[slug]
        if pending:
            time.sleep(30)
    if pending:
        print('Timed out while waiting for: ' + ', '.join(pending), flush=True)
    return bool(pending or errors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clips', metavar='clip', nargs='+', choices=sorted(p.parent.name for p in HERE.glob('*/timeline.py')))
    parser.add_argument('--timeout', type=float, default=16, help='hours to wait for frame output')
    args = parser.parse_args()
    raise SystemExit(finish(args.clips, args.timeout))
