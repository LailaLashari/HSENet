"""
common_eval.py  --  shared, framework-free evaluation code (numpy / OpenCV / scikit-image)

Used by the HSENet evaluator (TensorFlow) AND the baseline evaluator (PyTorch / BM3D)
so that every method is scored by the SAME code on the SAME images:

  * images are read at their native resolution -- nothing is resized
  * all metrics are computed on uint8 RGB images in [0, 255]
  * PSNR / SSIM from scikit-image, FOM = Pratt's figure of merit (higher = better)
  * models with a fixed 128x128 input run on overlapping 128x128 tiles that are
    stitched back to the full image before scoring (fixes reviewer point 2)
"""
import csv
import glob
import os
import time

import cv2
import numpy as np
from scipy import ndimage
from skimage import feature
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

IMG_EXT = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')


# --------------------------------------------------------------------------- I/O
def read_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f'cannot read {path}')
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def write_rgb(path, img_rgb_u8):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, cv2.cvtColor(img_rgb_u8, cv2.COLOR_RGB2BGR))


def to_u8(x01):
    """float image in [0,1] -> uint8 with rounding (what a saved PNG would contain)."""
    return np.clip(np.round(np.asarray(x01, np.float64) * 255.0), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- datasets
def load_sidd_validation(noisy_mat, gt_mat):
    """Official SIDD validation set: 40 images x 32 blocks of 256x256, RGB uint8 (1280 pairs)."""
    import scipy.io as sio
    n = sio.loadmat(noisy_mat)['ValidationNoisyBlocksSrgb']
    g = sio.loadmat(gt_mat)['ValidationGtBlocksSrgb']
    assert n.shape == g.shape == (40, 32, 256, 256, 3), n.shape
    for i in range(40):
        for k in range(32):
            yield f'sidd_val_{i:02d}_{k:02d}', n[i, k], g[i, k]


def _stem_key(name, strip):
    s = os.path.splitext(os.path.basename(name))[0]
    for t in strip:
        s = s.replace(t, '')
    return s


def load_paired_folder(noisy_dir, gt_dir, strip_tokens=('Nsy_', 'Noisy', 'Reference', 'NOISY', 'GT')):
    """Full-resolution noisy/clean pairs matched by file name (after removing tokens such as
    'Noisy'/'Reference' used by RENOIR). Raises if a pair cannot be matched."""
    nfiles = sorted(f for f in glob.glob(os.path.join(noisy_dir, '*')) if f.lower().endswith(IMG_EXT))
    gfiles = sorted(f for f in glob.glob(os.path.join(gt_dir, '*')) if f.lower().endswith(IMG_EXT))
    gmap = {_stem_key(f, strip_tokens): f for f in gfiles}
    if len(gmap) != len(gfiles):
        raise ValueError('ground-truth names collide after token stripping')
    pairs = []
    for f in nfiles:
        k = _stem_key(f, strip_tokens)
        if k not in gmap:
            # RENOIR: noisy and reference were shot seconds apart -> timestamps differ.
            # Fall back to sorted order only if both folders have the same length.
            pairs = None
            break
        pairs.append((f, gmap[k]))
    if pairs is None:
        if len(nfiles) != len(gfiles):
            raise ValueError('cannot match noisy/clean files by name or by order')
        print('[load_paired_folder] names differ -> pairing by sorted order; CHECK the printed pairs')
        pairs = list(zip(nfiles, gfiles))
    for nf, gf in pairs:
        n, g = read_rgb(nf), read_rgb(gf)
        if n.shape != g.shape:
            raise ValueError(f'shape mismatch {nf} {n.shape} vs {gf} {g.shape}')
        yield f'{os.path.basename(nf)}|{os.path.basename(gf)}', n, g


def load_synthetic_gaussian(clean_dir, sigma, seed=0):
    """Clean images + AWGN of std `sigma` (0-255 scale), fixed seed, clipped & quantised to uint8
    (the usual CBSD68 protocol). Same noisy images for every method."""
    rng = np.random.RandomState(seed)
    files = sorted(f for f in glob.glob(os.path.join(clean_dir, '*')) if f.lower().endswith(IMG_EXT))
    for f in files:
        g = read_rgb(f)
        n = g.astype(np.float64) + rng.normal(0.0, sigma, g.shape)
        yield os.path.basename(f), np.clip(np.round(n), 0, 255).astype(np.uint8), g


def load_synthetic_mixed(clean_dir, seed=0, sigma=15.0, speckle_std=0.1, sp_frac=0.02):
    """Mixed noise on clean images (fixed seed, same images for every method):
    speckle (multiplicative, x*(1+n), n~N(0, speckle_std^2)) + AWGN (std `sigma` on the 0-255 scale)
    + salt-and-pepper on `sp_frac` of the pixels (half 0, half 255, all channels)."""
    rng = np.random.RandomState(seed)
    files = sorted(f for f in glob.glob(os.path.join(clean_dir, '*')) if f.lower().endswith(IMG_EXT))
    for f in files:
        g = read_rgb(f)
        x = g.astype(np.float64)
        n = x * (1.0 + rng.normal(0.0, speckle_std, x.shape)) + rng.normal(0.0, sigma, x.shape)
        n = np.clip(np.round(n), 0, 255)
        m = rng.rand(*x.shape[:2])
        n[m < sp_frac / 2] = 0
        n[(m >= sp_frac / 2) & (m < sp_frac)] = 255
        yield os.path.basename(f), n.astype(np.uint8), g


# --------------------------------------------------------------------------- tiling
def tile_starts(length, tile, stride):
    if length <= tile:
        return [0]
    s = list(range(0, length - tile, stride))
    s.append(length - tile)
    return sorted(set(s))


def run_tiled(predict_batch, img01, tile=128, overlap=32, batch=16):
    """Run a fixed-size model on overlapping tiles of `img01` (H,W,3 float in [0,1]) and
    average the overlaps. Images smaller than `tile` are reflect-padded.
    `predict_batch(np.ndarray[N,tile,tile,3]) -> np.ndarray[N,tile,tile,3]`."""
    H0, W0 = img01.shape[:2]
    ph, pw = max(0, tile - H0), max(0, tile - W0)
    img = np.pad(img01, ((0, ph), (0, pw), (0, 0)), mode='reflect') if (ph or pw) else img01
    H, W = img.shape[:2]
    stride = tile - overlap
    coords = [(y, x) for y in tile_starts(H, tile, stride) for x in tile_starts(W, tile, stride)]
    acc = np.zeros((H, W, 3), np.float64)
    cnt = np.zeros((H, W, 1), np.float64)
    for i in range(0, len(coords), batch):
        cc = coords[i:i + batch]
        tiles = np.stack([img[y:y + tile, x:x + tile] for y, x in cc]).astype(np.float32)
        out = np.asarray(predict_batch(tiles), np.float64)
        for (y, x), o in zip(cc, out):
            acc[y:y + tile, x:x + tile] += o
            cnt[y:y + tile, x:x + tile] += 1.0
    return (acc / cnt)[:H0, :W0]


# --------------------------------------------------------------------------- metrics
def psnr(gt_u8, out_u8):
    return float(peak_signal_noise_ratio(gt_u8, out_u8, data_range=255))


def ssim(gt_u8, out_u8):
    return float(structural_similarity(gt_u8, out_u8, channel_axis=-1, data_range=255))


def pratt_fom(gt_u8, out_u8, alpha=1.0 / 9.0, canny_sigma=1.0):
    """Pratt's figure of merit (Pratt 1978 / Abdou & Pratt 1979).
    Ideal edges = Canny(clean), detected edges = Canny(denoised), same parameters.
    FOM = 1/max(N_I, N_D) * sum_{detected} 1 / (1 + alpha * d^2), d = distance to nearest ideal edge.
    Range (0, 1]; HIGHER is better (1 = perfect edge agreement)."""
    g = cv2.cvtColor(gt_u8, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.0
    o = cv2.cvtColor(out_u8, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.0
    ideal = feature.canny(g, sigma=canny_sigma)
    det = feature.canny(o, sigma=canny_sigma)
    n_i, n_d = int(ideal.sum()), int(det.sum())
    if n_i == 0 and n_d == 0:
        return 1.0
    if n_i == 0 or n_d == 0:
        return 0.0
    dist = ndimage.distance_transform_edt(~ideal)      # distance of every pixel to nearest ideal edge
    d = dist[det]
    return float(np.sum(1.0 / (1.0 + alpha * d ** 2)) / max(n_i, n_d))


def score(gt_u8, out_u8, with_fom=True):
    r = {'psnr': psnr(gt_u8, out_u8), 'ssim': ssim(gt_u8, out_u8)}
    if with_fom:
        r['fom'] = pratt_fom(gt_u8, out_u8)
    return r


# --------------------------------------------------------------------------- reporting
class Recorder:
    """Collects per-image rows, writes <out>/<tag>_per_image.csv and returns a summary dict."""

    def __init__(self, out_dir, tag):
        self.out_dir, self.tag, self.rows = out_dir, tag, []
        os.makedirs(out_dir, exist_ok=True)

    def add(self, name, metrics, seconds=None):
        row = {'image': name, **metrics}
        if seconds is not None:
            row['seconds'] = seconds
        self.rows.append(row)

    def summary(self):
        keys = [k for k in self.rows[0] if k != 'image']
        s = {'n_images': len(self.rows)}
        for k in keys:
            v = np.array([r[k] for r in self.rows], np.float64)
            s[f'{k}_mean'] = float(v.mean())
            s[f'{k}_std'] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        return s

    def save(self, extra=None):
        p = os.path.join(self.out_dir, f'{self.tag}_per_image.csv')
        with open(p, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(self.rows[0].keys()))
            w.writeheader()
            w.writerows(self.rows)
        s = self.summary()
        if extra:
            s.update(extra)
        sp = os.path.join(self.out_dir, 'summary.csv')
        new = not os.path.exists(sp)
        with open(sp, 'a', newline='') as f:
            w = csv.writer(f)
            if new:
                w.writerow(['tag', 'key', 'value'])
            for k, v in s.items():
                w.writerow([self.tag, k, v])
        print(f'[{self.tag}] ' + ', '.join(f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}'
                                           for k, v in s.items()))
        return s


def timer():
    return time.perf_counter()
