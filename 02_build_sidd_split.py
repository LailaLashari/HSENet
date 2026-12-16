"""
02_build_sidd_split.py  --  Reviewer points 1 + 2: a leakage-free split at NATIVE resolution

Replaces: dataset/Patches.py (random 256 crops) + the cv2.resize(...,(128,128)) in load_images()
          + train_test_split(...) on patches in New_ConeNet_v7.ipynb.

What it does
  * Source: SIDD_Small_sRGB_Only/Data  (160 scene instances, 1 noisy/GT pair each; the folder name
    <instance>_<scene>_<phone>_<ISO>_... gives the scene number).
  * Split by IDENTIFIER, never by patch:
      - test_scenes (default 009, 010): every capture of these scenes is held out completely
        -> "scene-disjoint" test set (full images, evaluated by 04_eval_hsenet.py --dataset scene_test)
      - from the remaining instances, val_frac of the INSTANCES go to validation (early stopping)
      - the rest is training
    All patches of one capture (noisy + GT) stay in one partition.
  * Patches are 128x128 crops cut at native resolution -- NO resizing anywhere.
  * The official SIDD validation set (1280 blocks from 40 captures that are not in SIDD Small/Medium)
    is the main benchmark test set; it is read directly from the .mat files by 04/05.

Outputs (in --out):
  train/input, train/groundtruth, val/input, val/groundtruth   PNG patches  <instance>__<k>.png
  manifest_instances.csv   instance -> scene, phone, ISO, split   (quote this in the paper)
  manifest_patches.csv     patch -> instance, scene, split, y, x
"""
import argparse
import csv
import os
from collections import Counter, defaultdict

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--src', default='data/SIDD_Small_sRGB_Only/Data')
ap.add_argument('--out', default='data/SIDD_scene_split')
ap.add_argument('--test_scenes', nargs='*', default=['009', '010'])
ap.add_argument('--val_frac', type=float, default=0.10)
ap.add_argument('--patches_per_image', type=int, default=150,
                help='150 x ~136 train instances ~= 20k patches (same budget as before)')
ap.add_argument('--ps', type=int, default=128)
ap.add_argument('--seed', type=int, default=2026)
args = ap.parse_args()
rng = np.random.RandomState(args.seed)

# ---------------------------------------------------------------- instances
inst = []
for d in sorted(os.listdir(args.src)):
    p = os.path.join(args.src, d)
    if not os.path.isdir(p):
        continue
    f = d.split('_')
    files = sorted(os.listdir(p))
    noisy = [x for x in files if 'NOISY' in x.upper() and x.upper().endswith('.PNG')]
    gt = [x for x in files if 'GT' in x.upper() and x.upper().endswith('.PNG')]
    pairs = [(os.path.join(p, n), os.path.join(p, n.replace('NOISY', 'GT'))) for n in noisy
             if n.replace('NOISY', 'GT') in gt]
    if not pairs:
        print('skip (no pair):', d)
        continue
    inst.append(dict(instance=d, scene=f[1], phone=f[2], iso=f[3], light=f[-1], pairs=pairs))
print(f'{len(inst)} scene instances found')

# ---------------------------------------------------------------- split by identifier
test = [i for i in inst if i['scene'] in set(args.test_scenes)]
rest = [i for i in inst if i['scene'] not in set(args.test_scenes)]
# stratify validation by phone so every camera appears in train and val
by_phone = defaultdict(list)
for i in rest:
    by_phone[i['phone']].append(i)
val = []
for ph, lst in sorted(by_phone.items()):
    idx = rng.permutation(len(lst))
    k = max(1, int(round(args.val_frac * len(lst))))
    val += [lst[j] for j in idx[:k]]
val_ids = {i['instance'] for i in val}
train = [i for i in rest if i['instance'] not in val_ids]
for i in train:
    i['split'] = 'train'
for i in val:
    i['split'] = 'val'
for i in test:
    i['split'] = 'test_scene_disjoint'

assert not ({i['instance'] for i in train} & val_ids)
assert not ({i['scene'] for i in train + val} & {i['scene'] for i in test})

os.makedirs(args.out, exist_ok=True)
with open(os.path.join(args.out, 'manifest_instances.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['instance', 'scene', 'phone', 'iso', 'light', 'split', 'noisy_files', 'gt_files'])
    for i in sorted(train + val + test, key=lambda r: r['instance']):
        w.writerow([i['instance'], i['scene'], i['phone'], i['iso'], i['light'], i['split'],
                    ';'.join(p[0] for p in i['pairs']), ';'.join(p[1] for p in i['pairs'])])

# ---------------------------------------------------------------- patches (train / val only)
PS = args.ps
rows = []
for part, lst in (('train', train), ('val', val)):
    di = os.path.join(args.out, part, 'input')
    dg = os.path.join(args.out, part, 'groundtruth')
    os.makedirs(di, exist_ok=True)
    os.makedirs(dg, exist_ok=True)
    for i in lst:
        per_pair = int(np.ceil(args.patches_per_image / len(i['pairs'])))
        k = 0
        for nf, gf in i['pairs']:
            n, g = cv2.imread(nf), cv2.imread(gf)      # stays BGR on disk (normal PNG)
            assert n is not None and g is not None and n.shape == g.shape, nf
            H, W = n.shape[:2]
            for _ in range(per_pair):
                y, x = rng.randint(0, H - PS + 1), rng.randint(0, W - PS + 1)
                name = f"{i['instance']}__{k:04d}.png"
                cv2.imwrite(os.path.join(di, name), n[y:y + PS, x:x + PS])
                cv2.imwrite(os.path.join(dg, name), g[y:y + PS, x:x + PS])
                rows.append([name, part, i['instance'], i['scene'], i['phone'], y, x])
                k += 1
        print(f"{part:5s} {i['instance']}: {k} patches")

with open(os.path.join(args.out, 'manifest_patches.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['patch', 'split', 'instance', 'scene', 'phone', 'y', 'x'])
    w.writerows(rows)

c = Counter(r[1] for r in rows)
summary = [
    f'instances: train {len(train)}, val {len(val)}, scene-disjoint test {len(test)}',
    f'scenes:    train {sorted({i["scene"] for i in train})}, val {sorted({i["scene"] for i in val})}, '
    f'test {sorted({i["scene"] for i in test})}',
    f'patches ({PS}x{PS}, native resolution, no resizing): train {c["train"]}, val {c["val"]}',
    'no instance appears in two partitions; test scenes never appear in train/val',
]
print('\n'.join(summary))
open(os.path.join(args.out, 'split_summary.txt'), 'w').write('\n'.join(summary) + '\n')
