"""
10_eval_downscaled.py  --  SIDD Validation under the downscaled protocol (Section IV-F, Table VI)

Every 256x256 SIDD Validation block, noisy and clean, is resized to 128x128 with bilinear interpolation, the
model denoises the 128x128 noisy block in one pass, and PSNR / SSIM / FOM are computed against the resized clean
block. This was the protocol of the first submission; here it is applied to the official validation blocks, which no
model saw during training, and it is always reported separately from the native-resolution results.

usage
  python 10_eval_downscaled.py --model weights/HSENet.h5 --tag HSENet
  python 10_eval_downscaled.py --model none --tag noisy
  python 10_eval_downscaled.py --method restormer --restormer_arch <restormer_arch.py> --restormer_weights <.pth> --tag Restormer
  python 10_eval_downscaled.py --method nafnet --nafnet_repo third_party/NAFNet --nafnet_weights <.pth> --tag NAFNet
  python 10_eval_downscaled.py --method uformer --uformer_repo third_party/Uformer --uformer_weights <.pth> --tag Uformer
Writes <out>/<tag>__sidd_val_downscaled_per_image.csv and prints the means.
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np

import common_eval as C

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='none', help='Keras model (.h5 / .keras) or "none" for the noisy input')
ap.add_argument('--method', choices=['keras', 'restormer', 'uformer', 'nafnet'], default='keras')
ap.add_argument('--restormer_arch'); ap.add_argument('--restormer_weights')
ap.add_argument('--uformer_repo'); ap.add_argument('--uformer_weights')
ap.add_argument('--nafnet_repo', default='third_party/NAFNet'); ap.add_argument('--nafnet_weights', default='weights/baselines/NAFNet-SIDD-width64.pth')
ap.add_argument('--sidd_dir', default='data/SIDD_Validation')
ap.add_argument('--out', default='results/downscaled')
ap.add_argument('--tag', required=True)
args = ap.parse_args()

if args.method == 'keras' and args.model != 'none':
    import tensorflow as tf
    import hsenet_tf as H
    net = H.load_any(args.model)

    def run(x):
        return net(tf.convert_to_tensor(np.ascontiguousarray(x[None]), tf.float32), training=False).numpy()[0]
elif args.method in ('restormer', 'uformer', 'nafnet'):
    import torch
    if args.method == 'restormer':
        from runpy import run_path
        R = run_path(args.restormer_arch)['Restormer']
        net = R(inp_channels=3, out_channels=3, dim=48, num_blocks=[4, 6, 6, 8], num_refinement_blocks=4,
                heads=[1, 2, 4, 8], ffn_expansion_factor=2.66, bias=False, LayerNorm_type='BiasFree', dual_pixel_task=False)
        ck = torch.load(args.restormer_weights, map_location='cpu')
        net.load_state_dict(ck.get('params', ck))
    elif args.method == 'nafnet':
        sys.path.insert(0, args.nafnet_repo)
        from basicsr.models.archs.NAFNet_arch import NAFNet
        net = NAFNet(img_channel=3, width=64, middle_blk_num=12, enc_blk_nums=[2, 2, 4, 8], dec_blk_nums=[2, 2, 2, 2])
        ck = torch.load(args.nafnet_weights, map_location='cpu')
        net.load_state_dict(ck.get('params', ck))
    else:
        sys.path.insert(0, args.uformer_repo)
        from utils import get_arch

        class O:
            arch, train_ps, dd_in = 'Uformer_B', 128, 3
        net = get_arch(O())
        ck = torch.load(args.uformer_weights, map_location='cpu')
        net.load_state_dict({k.replace('module.', ''): v for k, v in ck.get('state_dict', ck).items()})
    net.eval()

    @torch.no_grad()
    def run(x):                      # RGB in [0, 1], 128x128
        t = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None]
        return net(t).clamp(0, 1)[0].permute(1, 2, 0).numpy()
else:
    run = None

rows = []
blocks = C.load_sidd_validation(os.path.join(args.sidd_dir, 'ValidationNoisyBlocksSrgb.mat'),
                                os.path.join(args.sidd_dir, 'ValidationGtBlocksSrgb.mat'))
for k, (name, n, g) in enumerate(blocks):
    n128 = cv2.resize(n, (128, 128), interpolation=cv2.INTER_LINEAR)
    g128 = cv2.resize(g, (128, 128), interpolation=cv2.INTER_LINEAR)
    out = n128 if run is None else C.to_u8(run(n128.astype(np.float32) / 255))
    rows.append(dict(image=name, **C.score(g128, out, with_fom=True)))
    if k % 200 == 0:
        print(args.tag, k, round(rows[-1]['psnr'], 2), flush=True)

os.makedirs(args.out, exist_ok=True)
path = os.path.join(args.out, f'{args.tag}__sidd_val_downscaled_per_image.csv')
with open(path, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
print(args.tag, {k: round(float(np.mean([r[k] for r in rows])), 4) for k in ('psnr', 'ssim', 'fom')}, '->', path)
