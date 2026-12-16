"""Central 1024x1024 crop of every noisy/reference pair (native resolution, no resizing).
usage: make_crops.py <noisy_dir> <gt_dir> <out_dir> [size]"""
import sys, os, glob, cv2
nd, gd, out = sys.argv[1:4]; S = int(sys.argv[4]) if len(sys.argv) > 4 else 1024
ext = ('.png', '.bmp', '.jpg', '.tif')
N = sorted(f for f in glob.glob(os.path.join(nd, '*')) if f.lower().endswith(ext))
G = sorted(f for f in glob.glob(os.path.join(gd, '*')) if f.lower().endswith(ext))
assert len(N) == len(G), (len(N), len(G))
os.makedirs(f'{out}/input', exist_ok=True); os.makedirs(f'{out}/groundtruth', exist_ok=True)
for i, (n, g) in enumerate(zip(N, G)):
    a, b = cv2.imread(n, cv2.IMREAD_COLOR), cv2.imread(g, cv2.IMREAD_COLOR)
    assert a.shape == b.shape, (n, a.shape, b.shape)
    H, W = a.shape[:2]; s = min(S, H, W); y, x = (H - s) // 2, (W - s) // 2
    name = f'{i+1:02d}.png'
    cv2.imwrite(f'{out}/input/{name}', a[y:y+s, x:x+s]); cv2.imwrite(f'{out}/groundtruth/{name}', b[y:y+s, x:x+s])
    print(name, os.path.basename(n), os.path.basename(g), a.shape)
