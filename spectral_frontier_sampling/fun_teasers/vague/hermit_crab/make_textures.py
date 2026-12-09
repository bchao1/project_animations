"""Paint the shells with the beach run's real step estimates."""

from pathlib import Path
import sys

from PIL import Image, ImageOps

import timeline as tl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from common import final, x0


def save(texture, path):
    image = Image.fromarray(texture)
    # The beach run puts the umbrella at the right. Keep the same crop at every step.
    side = image.width
    image = image.crop(tuple(round(side * edge) for edge in (0.48, 0.18, 0.98, 0.68)))
    # Reflect the painting so both edges of the wrap meet without a seam.
    wrap = Image.new('RGB', (image.width, 2 * image.height))
    wrap.paste(image, (0, 0))
    wrap.paste(ImageOps.flip(image), (0, image.height))
    wrap.save(path)


if __name__ == '__main__':
    out = HERE / 'data' / 'tex'
    out.mkdir(parents=True, exist_ok=True)
    for step in range(tl.BORN[0] + 1):
        save(x0(tl.IDX, step, 512), out / f's00_p{step:02d}.png')
    for slot in range(1, tl.NSH - 1):
        step = tl.BORN[slot]
        texture = x0(tl.IDX, step, min(1024, 8 * tl.SIZES[slot]))
        save(texture, out / f's{slot:02d}_p{step:02d}.png')
    save(final(tl.IDX, 1024), out / f's{tl.NSH - 1:02d}_final.png')
