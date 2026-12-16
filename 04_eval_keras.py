"""
04_eval_keras.py  --  evaluate HSENet / ablation variants / Keras DnCNN under ONE protocol
                      (reviewer points 1, 2, 3, 5, 6)

Replaces the evaluation cells of Test_HSENet_v6 copy.ipynb (which resized every image to 128x128,
used X_test[:400] of a leaky split, timed a batched model.predict and mixed 4 different "FOM"s).

Protocol
  * images at native resolution; a 128x128-input model runs on overlapping 128x128 tiles
    (overlap 32, averaged) and the full image is reassembled BEFORE scoring
  * metrics on uint8 RGB: PSNR, SSIM (skimage), Pratt FOM (higher = better)   [common_eval.py]
  * --dataset sidd_val    official SIDD validation, 1280 blocks of 256x256 (main SIDD result)
              scene_test  full images of the held-out scenes from 02_build_sidd_split.py
              paired      any folder of full-resolution noisy/clean pairs (RENOIR, NIND, PolyU ...)
              cbsd68      clean images + seeded AWGN (sigma via --sigma)
  * --model none  scores the noisy input itself ("before denoising" row)
  * timing: separate inference-only benchmark with warm-up, batch 1, forced synchronisation
    (output copied to host), plus parameter count and FLOPs at 128x128 and per 256x256 image

Examples
  python 04_eval_keras.py --model runs/HSENet_full/HSENet_full.keras --dataset sidd_val
  python 04_eval_keras.py --model ../DSENet/DN_model/ConeNet_v8.keras --channel_order bgr --dataset sidd_val --tag ConeNet_v8_old
  python 04_eval_keras.py --model runs/HSENet_full/HSENet_full.keras --dataset paired \
        --noisy_dir "../DSENet/dataset/RENOIR/RENOIR Dataset full/input" \
        --gt_dir "../DSENet/dataset/RENOIR/RENOIR Dataset full/groundtruth" --tag RENOIR_Mi3
"""
import argparse
import csv
import json
import os

import numpy as np

import common_eval as C

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True, help='.keras/.h5 path, or "none" for the noisy input')
ap.add_argument('--tag', default=None)
ap.add_argument('--channel_order', choices=['rgb', 'bgr'], default=None,
                help='bgr for the OLD ConeNet_v8.keras / old DnCNN (trained on cv2 arrays); '
                     'default: read run_config.json, else rgb')
ap.add_argument('--dataset', choices=['sidd_val', 'scene_test', 'paired', 'cbsd68', 'mixed'], required=True)
ap.add_argument('--sidd_dir', default='data/SIDD_Validation')
ap.add_argument('--split_dir', default='data/SIDD_scene_split')
ap.add_argument('--noisy_dir')
ap.add_argument('--gt_dir')
ap.add_argument('--clean_dir', default='data/CBSD68/original_png')
ap.add_argument('--sigma', type=float, default=25)
ap.add_argument('--tile', type=int, default=128)
ap.add_argument('--overlap', type=int, default=32)
ap.add_argument('--max_images', type=int, default=0)
ap.add_argument('--save_images', default='', help='folder to save denoised PNGs (for figures)')
ap.add_argument('--no_fom', action='store_true')
ap.add_argument('--out', default='results')
args = ap.parse_args()

# ------------------------------------------------------------------ model
is_none = args.model.lower() == 'none'
order = args.channel_order
if not is_none:
    import tensorflow as tf
    import hsenet_tf as H
    cfgp = os.path.join(os.path.dirname(args.model), 'run_config.json')
    if order is None:
        order = json.load(open(cfgp)).get('channel_order', 'rgb') if os.path.exists(cfgp) else 'rgb'
    model = H.load_any(args.model)
    in_shape = model.input_shape[1:3]
    fixed = in_shape[0] is not None
    tile = in_shape[0] if fixed else args.tile
    print(f'model {args.model}: {model.count_params():,} params, input {model.input_shape}, channel order {order}')

    @tf.function(reduce_retracing=True)
    def _fwd(x):
        return model(x, training=False)

    def predict(batch_rgb01):
        x = batch_rgb01[..., ::-1] if order == 'bgr' else batch_rgb01
        y = _fwd(tf.convert_to_tensor(np.ascontiguousarray(x), tf.float32)).numpy()   # .numpy() = sync
        return y[..., ::-1] if order == 'bgr' else y

    def denoise(noisy_u8):
        x = noisy_u8.astype(np.float32) / 255.0
        return C.to_u8(C.run_tiled(predict, x, tile=tile, overlap=args.overlap))
else:
    def denoise(noisy_u8):
        return noisy_u8

tag = args.tag or ('noisy_input' if is_none else os.path.splitext(os.path.basename(args.model))[0])
tag = f'{tag}__{args.dataset}' + (f'_s{int(args.sigma)}' if args.dataset == 'cbsd68' else '')

# ------------------------------------------------------------------ data
if args.dataset == 'sidd_val':
    data = C.load_sidd_validation(os.path.join(args.sidd_dir, 'ValidationNoisyBlocksSrgb.mat'),
                                  os.path.join(args.sidd_dir, 'ValidationGtBlocksSrgb.mat'))
elif args.dataset == 'scene_test':
    rows = list(csv.DictReader(open(os.path.join(args.split_dir, 'manifest_instances.csv'))))
    rows = [r for r in rows if r['split'] == 'test_scene_disjoint']

    def _gen():
        for r in rows:
            for nf, gf in zip(r['noisy_files'].split(';'), r['gt_files'].split(';')):
                yield f"{r['instance']}/{os.path.basename(nf)}", C.read_rgb(nf), C.read_rgb(gf)
    data = _gen()
elif args.dataset == 'paired':
    data = C.load_paired_folder(args.noisy_dir, args.gt_dir)
elif args.dataset == 'mixed':
    data = C.load_synthetic_mixed(args.clean_dir, seed=0)
else:
    data = C.load_synthetic_gaussian(args.clean_dir, args.sigma, seed=0)

# ------------------------------------------------------------------ run
rec = C.Recorder(args.out, tag)
for k, (name, noisy, gt) in enumerate(data):
    if args.max_images and k >= args.max_images:
        break
    t0 = C.timer()
    out = denoise(noisy)
    dt = C.timer() - t0
    rec.add(name, C.score(gt, out, with_fom=not args.no_fom), seconds=dt)
    if args.save_images:
        safe = name.replace('/', '_').replace('|', '__')
        C.write_rgb(os.path.join(args.save_images, tag, os.path.splitext(safe)[0] + '.png'), out)
    if k % 50 == 0:
        print(k, name, {kk: round(v, 4) for kk, v in rec.rows[-1].items() if kk != 'image'})

extra = {}
if not is_none:
    # inference-only benchmark, independent of disk I/O and metrics
    def bench(shape, runs=50, warm=10):
        x = np.random.rand(*shape).astype(np.float32)
        for _ in range(warm):
            predict(x)
        ts = []
        for _ in range(runs):
            t0 = C.timer()
            predict(x)
            ts.append(C.timer() - t0)
        return float(np.mean(ts)), float(np.std(ts))
    m, s = bench((1, tile, tile, 3))
    extra.update(params=int(model.count_params()), latency_tile_ms=m * 1e3, latency_tile_ms_std=s * 1e3,
                 tile=tile, devices=';'.join(d.name for d in tf.config.list_physical_devices()))
    # 256x256 image = 9 overlapping tiles at overlap 32 (what sidd_val actually runs)
    t0 = C.timer()
    for _ in range(10):
        C.run_tiled(predict, np.random.rand(256, 256, 3).astype(np.float32), tile=tile, overlap=args.overlap)
    extra['latency_256_image_ms'] = (C.timer() - t0) / 10 * 1e3
    fl = H.count_flops(model, (1, tile, tile, 3))
    if fl:
        extra['gflops_per_tile'] = fl / 1e9
rec.save(extra)
