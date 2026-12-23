"""
05_eval_baselines.py  --  Restormer, Uformer and BM3D on EXACTLY the same images and metrics
                          as 04_eval_keras.py (reviewer points 2 and 3)

What was wrong before (Test_HSENet_v6 copy.ipynb):
  * Restormer ran on the CPU (device = 'cuda' if available else 'cpu' -> CPU on a Mac), one
    image at a time, timing included file writing: 400 images took 65,138 s (~163 s/image),
    while HSENet was timed as one batched model.predict on the Apple GPU.
  * Restormer/Uformer received OpenCV BGR arrays although they were trained on RGB.
  * every image was down-scaled to 128x128 before denoising.
  * BM3D used a fixed sigma of 25/255 and only the hard-thresholding stage, channel by channel.
Here
  * same datasets/loaders/metrics as 04 (common_eval.py), native resolution, RGB
  * device = mps (Apple GPU) > cuda > cpu, with torch.mps/cuda.synchronize() around timing,
    warm-up runs, and a separate inference-only latency benchmark
  * Restormer (official real_denoising.pth, SIDD-trained) and Uformer-B (official SIDD weights)
    run on 256x256 overlapping tiles (overlap 32) -- the size of a SIDD block
  * BM3D = colour BM3D (bm3d.bm3d_rgb, both stages); sigma estimated from the noisy image
    (skimage.restoration.estimate_sigma) -- no ground-truth information is used

Examples
  python 05_eval_baselines.py --method restormer --dataset sidd_val
  python 05_eval_baselines.py --method uformer   --dataset sidd_val
  python 05_eval_baselines.py --method bm3d      --dataset sidd_val
"""
import argparse
import csv
import os
import sys

import numpy as np

import common_eval as C

ap = argparse.ArgumentParser()
ap.add_argument('--method', choices=['restormer', 'uformer', 'nafnet', 'bm3d'], required=True)
ap.add_argument('--dataset', choices=['sidd_val', 'scene_test', 'paired', 'cbsd68', 'mixed'], required=True)
ap.add_argument('--restormer_arch', default='third_party/Restormer/basicsr/models/archs/restormer_arch.py')
ap.add_argument('--restormer_weights', default='weights/baselines/restormer_real_denoising.pth')
ap.add_argument('--restormer_gaussian_weights', default='',
                help='for --dataset cbsd68 use the official gaussian_color_denoising_blind.pth (Restormer repo)')
ap.add_argument('--uformer_repo', default='third_party/Uformer')
ap.add_argument('--uformer_weights', default='weights/baselines/Uformer_B.pth')
ap.add_argument('--nafnet_repo', default='third_party/NAFNet')
ap.add_argument('--nafnet_weights', default='weights/baselines/NAFNet-SIDD-width64.pth')
ap.add_argument('--sidd_dir', default='data/SIDD_Validation')
ap.add_argument('--split_dir', default='data/SIDD_scene_split')
ap.add_argument('--noisy_dir')
ap.add_argument('--gt_dir')
ap.add_argument('--clean_dir', default='data/CBSD68/original_png')
ap.add_argument('--sigma', type=float, default=25)
ap.add_argument('--tile', type=int, default=256)
ap.add_argument('--overlap', type=int, default=32)
ap.add_argument('--device', default='auto')
ap.add_argument('--bm3d_known_sigma', action='store_true', help='cbsd68: give BM3D the true sigma')
ap.add_argument('--max_images', type=int, default=0)
ap.add_argument('--save_images', default='')
ap.add_argument('--tag', default=None)
ap.add_argument('--out', default='results')
args = ap.parse_args()

extra = {}
# ------------------------------------------------------------------ methods
if args.method in ('restormer', 'uformer', 'nafnet'):
    import torch
    if args.device == 'auto':
        dev = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        dev = args.device
    sync = (torch.mps.synchronize if dev == 'mps' else torch.cuda.synchronize if dev == 'cuda' else (lambda: None))

    if args.method == 'restormer':
        from runpy import run_path
        Restormer = run_path(args.restormer_arch)['Restormer']
        gauss = args.dataset == 'cbsd68' and args.restormer_gaussian_weights
        net = Restormer(inp_channels=3, out_channels=3, dim=48, num_blocks=[4, 6, 6, 8], num_refinement_blocks=4,
                        heads=[1, 2, 4, 8], ffn_expansion_factor=2.66, bias=False,
                        LayerNorm_type='WithBias' if gauss else 'BiasFree', dual_pixel_task=False)
        ck = torch.load(args.restormer_gaussian_weights if gauss else args.restormer_weights, map_location='cpu')
        net.load_state_dict(ck.get('params', ck))
        extra['weights'] = os.path.basename(args.restormer_gaussian_weights if gauss else args.restormer_weights)
        mult = 8
    elif args.method == 'nafnet':
        sys.path.insert(0, args.nafnet_repo)
        from basicsr.models.archs.NAFNet_arch import NAFNet
        net = NAFNet(img_channel=3, width=64, middle_blk_num=12, enc_blk_nums=[2, 2, 4, 8], dec_blk_nums=[2, 2, 2, 2])
        wpath = args.nafnet_weights
        ck = torch.load(wpath, map_location='cpu')
        net.load_state_dict(ck.get('params', ck), strict=True)
        extra['weights'] = os.path.basename(wpath)
        mult = 16
    else:
        sys.path.append(args.uformer_repo)
        from utils import get_arch

        class Opt:
            arch, train_ps, dd_in = 'Uformer_B', 128, 3
        net = get_arch(Opt())
        ck = torch.load(args.uformer_weights, map_location='cpu')
        sd = ck.get('state_dict', ck)
        net.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()})
        extra['weights'] = os.path.basename(args.uformer_weights)
        mult = 128
    net.to(dev).eval()
    extra['params'] = int(sum(p.numel() for p in net.parameters()))
    extra['device'] = dev

    @torch.no_grad()
    def predict(batch_rgb01):                      # (N,h,w,3) float RGB [0,1]
        x = torch.from_numpy(np.ascontiguousarray(batch_rgb01)).permute(0, 3, 1, 2).to(dev)
        h, w = x.shape[2:]
        H, W = -(-h // mult) * mult, -(-w // mult) * mult
        if args.method == 'uformer':                 # Uformer's code assumes square inputs
            H = W = max(H, W)
        if (H, W) != (h, w):
            x = torch.nn.functional.pad(x, (0, W - w, 0, H - h), mode='reflect')
        y = net(x)[:, :, :h, :w].clamp(0, 1)
        out = y.permute(0, 2, 3, 1).cpu().numpy()  # .cpu() forces synchronisation
        return out

    def denoise(noisy_u8):
        x = noisy_u8.astype(np.float32) / 255.0
        if args.dataset in ('cbsd68', 'mixed'):          # small images (481x321): one full-image pass
            return C.to_u8(predict(x[None])[0])
        return C.to_u8(C.run_tiled(predict, x, tile=args.tile, overlap=args.overlap, batch=4))

    def bench(runs=30, warm=5):
        x = np.random.rand(1, args.tile, args.tile, 3).astype(np.float32)
        for _ in range(warm):
            predict(x)
        sync()
        ts = []
        for _ in range(runs):
            sync(); t0 = C.timer(); predict(x); sync()
            ts.append(C.timer() - t0)
        return float(np.mean(ts)), float(np.std(ts))

    try:  # FLOPs on a CPU *copy*, so the evaluated model never leaves the GPU
        import copy
        from thop import profile
        net_cpu = copy.deepcopy(net).cpu().float()
        macs, _ = profile(net_cpu, inputs=(torch.rand(1, 3, args.tile, args.tile),), verbose=False)
        extra[f'gflops_at_{args.tile}'] = 2 * macs / 1e9
        del net_cpu
    except Exception as e:  # thop missing or unsupported op
        print('FLOPs not computed:', e)
    net.to(dev)
else:
    import bm3d
    from skimage.restoration import estimate_sigma
    extra['device'] = 'cpu'

    def denoise(noisy_u8):
        z = noisy_u8.astype(np.float64) / 255.0
        s = (args.sigma / 255.0) if (args.bm3d_known_sigma and args.dataset == 'cbsd68') else \
            float(estimate_sigma(z, channel_axis=-1, average_sigmas=True))
        return C.to_u8(bm3d.bm3d_rgb(z, sigma_psd=max(s, 1e-3)))

    bench = None

# ------------------------------------------------------------------ data
if args.dataset == 'sidd_val':
    data = C.load_sidd_validation(os.path.join(args.sidd_dir, 'ValidationNoisyBlocksSrgb.mat'),
                                  os.path.join(args.sidd_dir, 'ValidationGtBlocksSrgb.mat'))
elif args.dataset == 'scene_test':
    rows = [r for r in csv.DictReader(open(os.path.join(args.split_dir, 'manifest_instances.csv')))
            if r['split'] == 'test_scene_disjoint']
    data = ((f"{r['instance']}/{os.path.basename(n)}", C.read_rgb(n), C.read_rgb(g))
            for r in rows for n, g in zip(r['noisy_files'].split(';'), r['gt_files'].split(';')))
elif args.dataset == 'paired':
    data = C.load_paired_folder(args.noisy_dir, args.gt_dir)
elif args.dataset == 'mixed':
    data = C.load_synthetic_mixed(args.clean_dir, seed=0)
else:
    data = C.load_synthetic_gaussian(args.clean_dir, args.sigma, seed=0)

tag = (args.tag or args.method) + f'__{args.dataset}' + (f'_s{int(args.sigma)}' if args.dataset == 'cbsd68' else '')
rec = C.Recorder(args.out, tag)
for k, (name, noisy, gt) in enumerate(data):
    if args.max_images and k >= args.max_images:
        break
    t0 = C.timer()
    out = denoise(noisy)
    dt = C.timer() - t0
    rec.add(name, C.score(gt, out), seconds=dt)
    if args.save_images:
        safe = name.replace('/', '_').replace('|', '__')
        C.write_rgb(os.path.join(args.save_images, tag, os.path.splitext(safe)[0] + '.png'), out)
    if k % 50 == 0:
        print(k, name, {kk: round(v, 4) for kk, v in rec.rows[-1].items() if kk != 'image'})

if bench:
    m, s = bench()
    extra.update({f'latency_{args.tile}_ms': m * 1e3, f'latency_{args.tile}_ms_std': s * 1e3})
rec.save(extra)
