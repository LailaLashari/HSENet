"""Visual-comparison figures: one row per sample, one column per method, zoomed crops.
usage: python tools/make_figures.py <spec.json> <out.png>
spec = {"methods": ["Noisy", "BM3D", ...], "rows": [{"label": "...", "files": {"Noisy": path, ...},
        "box": [y, x, size]}], "title_fontsize": 22}
A missing file draws an empty grey tile labelled "n/a" (e.g. no clean reference for DND)."""
import json, sys
import cv2, numpy as np


def tile(path, box, size):
    if path is None:
        t = np.full((size, size, 3), 235, np.uint8)
        cv2.putText(t, 'n/a', (size // 2 - 28, size // 2 + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (120, 120, 120), 2)
        return t
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    y, x, s = box
    c = im[y:y + s, x:x + s]
    return cv2.resize(c, (size, size), interpolation=cv2.INTER_NEAREST)


def main(spec_path, out):
    spec = json.load(open(spec_path))
    methods, size, gap, head = spec['methods'], spec.get('tile', 220), 6, 40
    rows = spec['rows']
    W = len(methods) * size + (len(methods) - 1) * gap
    H = head + len(rows) * size + (len(rows) - 1) * gap
    canvas = np.full((H, W, 3), 255, np.uint8)
    for j, m in enumerate(methods):
        (tw, th), _ = cv2.getTextSize(m, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
        cv2.putText(canvas, m, (j * (size + gap) + (size - tw) // 2, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2,
                    cv2.LINE_AA)
    for i, r in enumerate(rows):
        for j, m in enumerate(methods):
            y0, x0 = head + i * (size + gap), j * (size + gap)
            canvas[y0:y0 + size, x0:x0 + size] = tile(r['files'].get(m), r['box'], size)
            if m in r.get('psnr', {}):
                txt = r['psnr'][m]
                cv2.rectangle(canvas, (x0, y0 + size - 26), (x0 + size, y0 + size), (255, 255, 255), -1)
                (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                cv2.putText(canvas, txt, (x0 + (size - tw) // 2, y0 + size - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(out, canvas)
    print('wrote', out, canvas.shape)


if __name__ == '__main__':
    main(*sys.argv[1:3])
