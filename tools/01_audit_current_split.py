"""
01_audit_current_split.py  --  Reviewer point 1 (verify the test split)

Reproduces EXACTLY the split used to train/test ConeNet_v8.keras
(New_ConeNet_v7.ipynb, CELL 4) and Test_HSENet_v6 copy.ipynb:

    files = sorted(glob(complete_merged_dataset/train/input/*.*))[:20000]
    X_train_full, X_test = train_test_split(..., test_size=0.2, random_state=42)
    X_train, X_val       = train_test_split(X_train_full, test_size=0.1, random_state=42)
    Table 1 used X_test[:400]

Each file in complete_merged_dataset is a byte-identical copy of a file in
SIDD_patches/train/input named "<image_index>_<patch_index>.png" (made by
dataset/Patches.py from SIDD_Small_sRGB_Only/Data, natsorted folder order).
So we can recover the SIDD scene instance and scene number of every patch.

Run (on your Mac, any Python env with numpy):
    python 01_audit_current_split.py --root .
Outputs (in this folder):
    audit_split_report.txt      summary to quote in the response letter
    audit_patch_provenance.csv  one row per patch: split, source image, scene
"""
import argparse, glob, hashlib, math, os, csv
from collections import defaultdict
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='.')
ap.add_argument('--out', default=os.path.dirname(os.path.abspath(__file__)))
args = ap.parse_args()

R = args.root
merged_dir = os.path.join(R, 'DSENet/dataset/complete_merged_dataset/train/input')
siddp_dir = os.path.join(R, 'DSENet/SIDD_patches/train/input')
small_dir = os.path.join(R, 'DSENet/dataset/SIDD_Small_sRGB_Only/Data')


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def sk_split(n, test_size, seed):
    """Same indices as sklearn.model_selection.train_test_split(shuffle=True)."""
    try:
        from sklearn.model_selection import train_test_split
        idx = np.arange(n)
        tr, te = train_test_split(idx, test_size=test_size, random_state=seed)
        return np.asarray(tr), np.asarray(te)
    except ImportError:  # identical logic to sklearn's ShuffleSplit
        n_test = math.ceil(test_size * n)
        perm = np.random.RandomState(seed).permutation(n)
        return perm[n_test:], perm[:n_test]


# 1) file order exactly as in the notebooks
merged = sorted(glob.glob(os.path.join(merged_dir, '*.*')))[:20000]
print('patches in complete_merged_dataset:', len(merged))

# 2) map each merged patch -> SIDD_patches name via MD5
print('hashing SIDD_patches (48k files, ~1-2 min)...')
lookup = {}
for p in glob.glob(os.path.join(siddp_dir, '*.png')):
    lookup.setdefault(md5(p), os.path.basename(p))
src = []
for p in merged:
    src.append(lookup.get(md5(p)))
n_found = sum(s is not None for s in src)
print('mapped to a source patch:', n_found, '/', len(merged))

# 3) image index -> SIDD instance folder (natsorted == sorted, zero padded)
folders = sorted(d for d in os.listdir(small_dir) if os.path.isdir(os.path.join(small_dir, d)))
def meta(srcname):
    if srcname is None:
        return None, None, None
    img = int(srcname.split('_')[0])            # 1-based, Patches.py uses i+1
    inst = folders[img - 1]
    return img, inst, inst.split('_')[1]          # scene number = 2nd field

# 4) the exact split
train_full, test = sk_split(len(merged), 0.2, 42)
tr_pos, va_pos = sk_split(len(train_full), 0.1, 42)
train, val = train_full[tr_pos], train_full[va_pos]
split = np.empty(len(merged), dtype=object)
split[train], split[val], split[test] = 'train', 'val', 'test'
table1 = set(test[:400].tolist())

rows, by = [], defaultdict(lambda: defaultdict(set))
for i, p in enumerate(merged):
    img, inst, scene = meta(src[i])
    rows.append([os.path.basename(p), split[i], int(i in table1), src[i], img, inst, scene])
    if img is not None:
        by[split[i]]['img'].add(img); by[split[i]]['scene'].add(scene)
        if i in table1:
            by['table1']['img'].add(img); by['table1']['scene'].add(scene)

with open(os.path.join(args.out, 'audit_patch_provenance.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['merged_file', 'split', 'in_table1_subset', 'sidd_patch', 'image_index', 'scene_instance', 'scene_number'])
    w.writerows(rows)

def frac_shared(a, b):
    """fraction of patches in split a whose source image also appears in split b"""
    imgs_b = by[b]['img']
    pa = [r for r in rows if r[1] == a and r[4] is not None]
    return sum(r[4] in imgs_b for r in pa), len(pa)

L = []
L.append('AUDIT OF THE SPLIT BEHIND ConeNet_v8 / Table 1')
L.append(f'patches: {len(merged)} (train {len(train)}, val {len(val)}, test {len(test)}; Table 1 used first 400 test patches)')
L.append(f'patches traced to a SIDD source image: {n_found}')
for s in ['train', 'val', 'test', 'table1']:
    L.append(f'{s:7s}: {len(by[s]["img"]):3d} source images, scenes {sorted(by[s]["scene"])}')
k, n = frac_shared('test', 'train')
L.append(f'test patches whose source IMAGE also has patches in train: {k}/{n} ({100*k/max(n,1):.1f}%)')
k, n = frac_shared('val', 'train')
L.append(f'val  patches whose source IMAGE also has patches in train: {k}/{n} ({100*k/max(n,1):.1f}%)')
t1 = [r for r in rows if r[2] == 1 and r[4] is not None]
L.append(f'Table-1 patches whose source IMAGE is in train: {sum(r[4] in by["train"]["img"] for r in t1)}/{len(t1)}')
L.append(f'test scenes also present in train: {sorted(by["test"]["scene"] & by["train"]["scene"])}')
L.append('Conclusion: the split is at PATCH level, so the test set is not independent of training.' if
         by['test']['img'] & by['train']['img'] else 'No source-image overlap found.')
rep = '\n'.join(L)
print('\n' + rep)
open(os.path.join(args.out, 'audit_split_report.txt'), 'w').write(rep + '\n')
