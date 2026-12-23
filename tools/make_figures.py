"""Visual-comparison figures: one row per sample, one column per method, zoomed crops of equal size.
usage: python tools/make_figures.py <spec.json> <out.png>
spec = {"methods": ["Noisy", "BM3D", ...], "rows": [{"files": {"Noisy": path, ...}, "box": [y, x, size],
        "psnr": {"Noisy": "28.48 dB", ...}}], "tile": 300}
Every tile has the same size; the PSNR is written in a strip below the tile (left empty for the reference).
A method without a file in a row draws a light-grey tile labelled "n/a"."""
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_DIRS = ['/usr/share/fonts/truetype/liberation', '/usr/share/fonts/truetype/dejavu', '/Library/Fonts',
             '/System/Library/Fonts/Supplemental', 'C:/Windows/Fonts']


def font(names, size):
    for d in FONT_DIRS:
        for n in names:
            p = os.path.join(d, n)
            if os.path.exists(p):
                return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def tile(path, box, size):
    if path is None or not os.path.exists(path):
        t = np.full((size, size, 3), 235, np.uint8)
        cv2.putText(t, 'n/a', (size // 2 - 28, size // 2 + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (120, 120, 120), 2)
        return t
    im = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    y, x, s = box
    return cv2.resize(im[y:y + s, x:x + s], (size, size), interpolation=cv2.INTER_NEAREST)


def main(spec_path, out):
    spec = json.load(open(spec_path))
    methods, rows = spec['methods'], spec['rows']
    size, gap, head, strip = spec.get('tile', 300), 8, 50, 40
    f_head = font(['LiberationSans-Bold.ttf', 'DejaVuSans-Bold.ttf', 'Arial Bold.ttf', 'arialbd.ttf'], 30)
    f_lab = font(['LiberationSans-Regular.ttf', 'DejaVuSans.ttf', 'Arial.ttf', 'arial.ttf'], 27)
    W = len(methods) * size + (len(methods) - 1) * gap
    H = head + len(rows) * (size + strip) + (len(rows) - 1) * gap
    canvas = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(canvas)
    for j, m in enumerate(methods):
        tw = d.textlength(m, font=f_head)
        d.text((j * (size + gap) + (size - tw) / 2, 8), m, font=f_head, fill='black')
    for i, r in enumerate(rows):
        y0 = head + i * (size + strip + gap)
        for j, m in enumerate(methods):
            x0 = j * (size + gap)
            canvas.paste(Image.fromarray(tile(r['files'].get(m), r['box'], size)), (x0, y0))
            txt = r.get('psnr', {}).get(m)
            if txt:
                tw = d.textlength(txt, font=f_lab)
                d.text((x0 + (size - tw) / 2, y0 + size + 5), txt, font=f_lab, fill='black')
    canvas.save(out)
    print('wrote', out, canvas.size)


if __name__ == '__main__':
    main(*sys.argv[1:3])
