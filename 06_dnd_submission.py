"""
06_dnd_submission.py  --  official DND evaluation for a Keras model (reviewer point 5)

DND has NO public clean images, so PSNR/SSIM can only come from the benchmark server
(https://noise.visinf.tu-darmstadt.de/). The earlier DND "patches" (dataset/DND_patches.py)
resized each image to 1024x1024 and saved the NOISY patch as its own "groundtruth", so no DND
number or "clean reference" image from that pipeline can be used.

This script follows the official dnd_denoise.py / bundle_submissions.py (sRGB track):
  for each of the 50 images x 20 bounding boxes (512x512) it denoises the crop at native
  resolution (128x128 overlapping tiles for HSENet), saves %04d_%02d.mat with 'Idenoised_crop',
  then bundles 50 files %04d.mat with {'Idenoised', 'israw': False, 'eval_version': '1.0'}.
Zip the 'bundled' folder and upload it; the server e-mails PSNR/SSIM. Put that report in the
paper/supplement. If you do not submit, present DND as a visual demonstration only and do not
show any "clean" panel for DND.

  pip install h5py
  python 06_dnd_submission.py --model runs/HSENet_full/HSENet_full.keras
"""
import argparse
import os

import h5py
import numpy as np
import scipy.io as sio

import common_eval as C

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--channel_order', choices=['rgb', 'bgr'], default='rgb')
ap.add_argument('--dnd_dir', default='data/dnd_2017')
ap.add_argument('--out', default='dnd_submission')
ap.add_argument('--overlap', type=int, default=32)
args = ap.parse_args()

import tensorflow as tf  # noqa: E402
import hsenet_tf as H    # noqa: E402

model = H.load_any(args.model)
tile = model.input_shape[1] or 128


def predict(b):
    x = b[..., ::-1] if args.channel_order == 'bgr' else b
    y = model(tf.convert_to_tensor(np.ascontiguousarray(x), tf.float32), training=False).numpy()
    return y[..., ::-1] if args.channel_order == 'bgr' else y


os.makedirs(args.out, exist_ok=True)
info = h5py.File(os.path.join(args.dnd_dir, 'info.mat'), 'r')['info']
bb = info['boundingboxes']
for i in range(50):
    with h5py.File(os.path.join(args.dnd_dir, 'images_srgb', '%04d.mat' % (i + 1)), 'r') as f:
        noisy = np.float32(np.array(f['InoisySRGB']).T)          # H x W x 3, RGB, [0,1]
    boxes = np.array(info[bb[0][i]]).T
    for k in range(20):
        y0, y1, x0, x1 = int(boxes[k, 0] - 1), int(boxes[k, 2]), int(boxes[k, 1] - 1), int(boxes[k, 3])
        crop = noisy[y0:y1, x0:x1, :].copy()
        den = np.float32(np.clip(C.run_tiled(predict, crop, tile=tile, overlap=args.overlap), 0, 1))
        sio.savemat(os.path.join(args.out, '%04d_%02d.mat' % (i + 1, k + 1)), {'Idenoised_crop': den})
    print(f'image {i + 1}/50 done')

bund = os.path.join(args.out, 'bundled')
os.makedirs(bund, exist_ok=True)
for i in range(50):
    arr = np.zeros((20,), dtype=object)
    for k in range(20):
        arr[k] = sio.loadmat(os.path.join(args.out, '%04d_%02d.mat' % (i + 1, k + 1)))['Idenoised_crop']
    sio.savemat(os.path.join(bund, '%04d.mat' % (i + 1)), {'Idenoised': arr, 'israw': False, 'eval_version': '1.0'})
print('Done. Zip', bund, 'and upload it at https://noise.visinf.tu-darmstadt.de/ (sRGB track).')
