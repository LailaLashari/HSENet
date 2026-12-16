"""
07_make_tables.py  --  turn results/summary.csv into the paper tables (traceable numbers only)

Every number printed here comes from a *_per_image.csv written by 04/05, so each table cell can be
traced to a file. mean ± std is over IMAGES (say so in the captions).
Compute columns are normalised to ONE 256x256 image for every method:
  GFLOPs(256) : HSENet = FLOPs of one 128x128 tile x 4 (pixel-equivalent); torch models measured at 256
  Latency     : inference-only, batch 1, after warm-up, synchronised (04/05 benchmark)
Outputs results/tables.md and results/tables.csv.
"""
import math
import os
import sys

import pandas as pd

res = sys.argv[1] if len(sys.argv) > 1 else 'results'
s = pd.read_csv(os.path.join(res, 'summary.csv')).drop_duplicates(['tag', 'key'], keep='last')
w = s.pivot(index='tag', columns='key', values='value')


def first(r, *keys):
    for k in keys:
        if k in r and pd.notna(r[k]) and str(r[k]) != '':
            return r[k]
    return None


def num(x, d=2, scale=1.0):
    try:
        v = float(x) * scale
        return '-' if math.isnan(v) else f'{v:.{d}f}'
    except (TypeError, ValueError):
        return '-'


rows = []
for tag, r in w.iterrows():
    method, ds = (tag.split('__') + [''])[:2]
    gfl = first(r, 'gflops_at_256')
    if gfl is None and first(r, 'gflops_per_tile') is not None:
        t = float(first(r, 'tile') or 128)
        gfl = float(r['gflops_per_tile']) * (256.0 / t) ** 2
    rows.append(dict(dataset=ds, method=method, n=first(r, 'n_images'),
                     psnr=first(r, 'psnr_mean'), psnr_sd=first(r, 'psnr_std'),
                     ssim=first(r, 'ssim_mean'), ssim_sd=first(r, 'ssim_std'), fom=first(r, 'fom_mean'),
                     params_M=(float(first(r, 'params')) / 1e6 if first(r, 'params') is not None else None),
                     gflops_256=gfl,
                     latency_ms=first(r, 'latency_256_image_ms', 'latency_256_ms'),
                     end_to_end_s=first(r, 'seconds_mean'),
                     device=first(r, 'devices', 'device')))
T = pd.DataFrame(rows)
T.to_csv(os.path.join(res, 'tables.csv'), index=False)

out = []
for ds, g in T.groupby('dataset'):
    out += [f'\n### {ds}  (n = {num(g["n"].iloc[0], 0)} images)\n',
            '| Method | PSNR (dB) | SSIM | FOM (Pratt, ↑) | Params (M) | GFLOPs / 256² image | Latency / 256² image (ms) | Device |',
            '|---|---|---|---|---|---|---|---|']
    for _, r in g.sort_values('psnr', key=lambda c: c.astype(float)).iterrows():
        out.append(f"| {r.method} | {num(r.psnr)} ± {num(r.psnr_sd)} | {num(r.ssim, 4)} ± {num(r.ssim_sd, 4)} | "
                   f"{num(r.fom, 4)} | {num(r.params_M)} | {num(r.gflops_256, 1)} | {num(r.latency_ms, 1)} | "
                   f"{'-' if pd.isna(r.device) else r.device} |")
md = '\n'.join(out)
print(md)
open(os.path.join(res, 'tables.md'), 'w').write(md + '\n')
