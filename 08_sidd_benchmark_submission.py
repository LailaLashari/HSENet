"""
08_sidd_benchmark_submission.py  --  official SIDD Benchmark (sRGB) result for a Keras model

The SIDD Benchmark blocks (BenchmarkNoisyBlocksSrgb.mat, 40 images x 32 blocks of 256x256) have
NO public ground truth. PSNR/SSIM come only from the SIDD website
(https://abdokamel.github.io/sidd/ -> Benchmark -> sRGB submission).
This is the number that is directly comparable with Restormer's 40.02 dB / Uformer's 39.89 dB.

Each block is denoised at native resolution (overlapping 128x128 tiles), then saved in the
submission format: SubmitSrgb.mat with
    DenoisedBlocksSrgb : 40 x 32 cell array of 256x256x3 uint8
    TimeMPSrgb         : seconds per megapixel (measured here, batch 1, after warm-up)
    OptionalData       : struct with method name / notes
Zip SubmitSrgb.mat and upload it.

  python 08_sidd_benchmark_submission.py --model ../DSENet/DN_model/ConeNet_v8.keras --channel_order bgr
  python 08_sidd_benchmark_submission.py --model runs/HSENet_full/HSENet_full.keras
"""
import argparse
import os

import numpy as np
import scipy.io as sio

import common_eval as C

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--channel_order', choices=['rgb', 'bgr'], default='rgb',
                help='bgr for the old ConeNet_v8.keras (trained on OpenCV BGR arrays)')
ap.add_argument('--bench_mat',
                default='data/SIDD_Benchmark/BenchmarkNoisyBlocksSrgb.mat')
ap.add_argument('--out', default='sidd_benchmark_submission')
ap.add_argument('--overlap', type=int, default=32)
ap.add_argument('--name', default='HSENet')
args = ap.parse_args()

import tensorflow as tf  # noqa: E402
import hsenet_tf as H    # noqa: E402

model = H.load_any(args.model)
tile = model.input_shape[1] or 128


@tf.function(reduce_retracing=True)
def _fwd(x):
    return model(x, training=False)


def predict(b):
    x = b[..., ::-1] if args.channel_order == 'bgr' else b
    y = _fwd(tf.convert_to_tensor(np.ascontiguousarray(x), tf.float32)).numpy()
    return y[..., ::-1] if args.channel_order == 'bgr' else y


noisy = sio.loadmat(args.bench_mat)['BenchmarkNoisyBlocksSrgb']        # (40, 32, 256, 256, 3) uint8 RGB
assert noisy.shape == (40, 32, 256, 256, 3), noisy.shape

for _ in range(5):                                                      # warm-up
    C.run_tiled(predict, noisy[0, 0].astype(np.float32) / 255.0, tile=tile, overlap=args.overlap)

den = np.empty((40, 32), dtype=object)
t_total = 0.0
for i in range(40):
    for k in range(32):
        t0 = C.timer()
        out = C.run_tiled(predict, noisy[i, k].astype(np.float32) / 255.0, tile=tile, overlap=args.overlap)
        t_total += C.timer() - t0
        den[i, k] = C.to_u8(out)
    print(f'image {i + 1}/40')

mp = 40 * 32 * 256 * 256 / 1e6
time_mp = t_total / mp
os.makedirs(args.out, exist_ok=True)
sio.savemat(os.path.join(args.out, 'SubmitSrgb.mat'),
            {'DenoisedBlocksSrgb': den, 'TimeMPSrgb': time_mp,
             'OptionalData': {'MethodName': args.name,
                              'Other': f'tiles {tile}x{tile}, overlap {args.overlap}; '
                                       f'devices: {[d.name for d in tf.config.list_physical_devices()]}'}})
print(f'Saved {os.path.join(args.out, "SubmitSrgb.mat")}  (time {time_mp:.3f} s/MP). Zip and upload it.')
