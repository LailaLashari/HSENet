"""
03_train.py  --  retrain HSENet (and the ablation variants / DnCNN baseline) on the leakage-free split

Replaces the training cell of New_ConeNet_v7.ipynb (CELL 4). Kept the same:
  loss (Charbonnier + edge + SSIM), Adam 1e-4, batch 16, input 128x128.
Changed:
  * architecture = HSENet as in the paper, now with WORKING Swin blocks in every encoder and
    decoder stage (hsenet_tf.SwinBlock); --no_swin gives the old ConeNet_v8
  * early stopping / lr (default --schedule plateau), all on validation PSNR of held-out captures:
      ReduceLROnPlateau  factor 0.5, patience 3, min_delta 0.02 dB, cooldown 1, min_lr 1e-6
      EarlyStopping      patience 10, min_delta 0.02 dB, start_from_epoch 10, restore_best_weights
      max_epochs 100.  Patience 10 > 3 x plateau patience, so the lr is halved at least twice
      before training stops; min_delta ignores sub-0.02 dB noise; no stop during the first 10 epochs.
    --schedule exp reproduces the old schedule (constant to epoch 10, then x exp(-0.1)/epoch)
  * data = 02_build_sidd_split.py output (split by capture/scene, native-resolution 128x128 crops)
  * images are fed as RGB (old pipeline fed OpenCV BGR)            -> recorded in run_config.json
  * fixed seed, uint8 storage + tf.data (the old float64 arrays used ~16 GB RAM)
  * --max_epochs is the SAME for every ablation run ("fixed training budget")
  * history.csv + run_config.json are written next to the model for traceability
  * resumable (Kaggle/Colab sessions end after 12-24 h): BackupAndRestore keeps the last epoch's model +
    optimizer in <run>/backup; re-running the SAME command continues from there. --max_hours stops cleanly
    after the epoch that crosses the limit so the session can end safely; the best checkpoint is never
    overwritten by a worse epoch (ModelCheckpoint starts from the best val PSNR already in history.csv).
    Note: after a resume the early-stopping / plateau counters restart (documented in run_config.json).

Examples
  python 03_train.py --data data/SIDD_scene_split_mixed --tag HSENet --no_swin   # final HSENet (mixed-scale patches)
  python 03_train.py --tag HSENet_native --no_swin                               # native-resolution patches only
  python 03_train.py --tag HSENetS                                               # HSENet-S, with Swin blocks
  python 03_train.py --tag abl_noSE          --no_se
  python 03_train.py --tag abl_noAttGate     --no_att_gate
  python 03_train.py --tag abl_noBottleneckSA --no_bottleneck_sa
  python 03_train.py --tag abl_singleScale   --single_scale
  python 03_train.py --tag DnCNN_retrained   --arch dncnn --loss mse
"""
import argparse
import glob
import json
import os
import time

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import (CSVLogger, EarlyStopping, LearningRateScheduler, ModelCheckpoint,
                                        ReduceLROnPlateau)
from tensorflow.keras.optimizers import Adam   # same optimizer for every run (HSENet variants and DnCNN)

import importlib
import hsenet_tf as H
H = importlib.reload(H)   # pick up edits when run repeatedly in a Jupyter / VS Code interactive kernel

ap = argparse.ArgumentParser()
ap.add_argument('--data', default='data/SIDD_scene_split')
ap.add_argument('--out', default='runs')
ap.add_argument('--tag', required=True)
ap.add_argument('--arch', choices=['hsenet', 'dncnn'], default='hsenet')
ap.add_argument('--no_swin', action='store_true')
ap.add_argument('--swin_window', type=int, default=8)
ap.add_argument('--swin_heads', type=int, default=8)
ap.add_argument('--no_se', action='store_true')
ap.add_argument('--no_att_gate', action='store_true')
ap.add_argument('--no_bottleneck_sa', action='store_true')
ap.add_argument('--single_scale', action='store_true')
ap.add_argument('--loss', choices=['combined', 'mse'], default='combined')
ap.add_argument('--batch', type=int, default=16)
ap.add_argument('--max_epochs', type=int, default=100)
ap.add_argument('--schedule', choices=['plateau', 'exp'], default='plateau')
ap.add_argument('--patience', type=int, default=10)
ap.add_argument('--min_delta', type=float, default=0.02, help='dB')
ap.add_argument('--start_from_epoch', type=int, default=10)
ap.add_argument('--plateau_patience', type=int, default=3)
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--seed', type=int, default=2026)
ap.add_argument('--verbose', type=int, default=2, help='1 = progress bar per step, 2 = one line per epoch')
ap.add_argument('--max_hours', type=float, default=0, help='stop cleanly after the epoch that passes this many hours (0 = off)')
ap.add_argument('--max_train', type=int, default=0, help='debug: limit #train patches')
args = ap.parse_args()

tf.keras.utils.set_random_seed(args.seed)
run_dir = os.path.join(args.out, args.tag)
os.makedirs(run_dir, exist_ok=True)


def load_split(part, limit=0):
    nf = sorted(glob.glob(os.path.join(args.data, part, 'input', '*.png')))
    if limit:
        nf = nf[:limit]
    X = np.empty((len(nf), 128, 128, 3), np.uint8)
    Y = np.empty_like(X)
    for k, f in enumerate(nf):
        g = f.replace(os.sep + 'input' + os.sep, os.sep + 'groundtruth' + os.sep)
        n, c = cv2.imread(f), cv2.imread(g)
        assert n is not None and c is not None and n.shape == (128, 128, 3), f  # no resizing allowed
        X[k] = cv2.cvtColor(n, cv2.COLOR_BGR2RGB)
        Y[k] = cv2.cvtColor(c, cv2.COLOR_BGR2RGB)
    print(f'{part}: {len(nf)} patches from {len({os.path.basename(f).split("__")[0] for f in nf})} captures')
    return X, Y


def ds(X, Y, shuffle):
    d = tf.data.Dataset.from_tensor_slices((X, Y))
    if shuffle:
        d = d.shuffle(len(X), seed=args.seed, reshuffle_each_iteration=True)
    d = d.map(lambda a, b: (tf.cast(a, tf.float32) / 255.0, tf.cast(b, tf.float32) / 255.0),
              num_parallel_calls=tf.data.AUTOTUNE)
    return d.batch(args.batch).prefetch(tf.data.AUTOTUNE)


Xtr, Ytr = load_split('train', args.max_train)
Xva, Yva = load_split('val')

if args.arch == 'dncnn':
    model = H.build_dncnn()
else:
    model = H.build_hsenet((128, 128, 3), use_se=not args.no_se, use_att_gate=not args.no_att_gate,
                           use_bottleneck_sa=not args.no_bottleneck_sa, multiscale=not args.single_scale,
                           use_swin=not args.no_swin, swin_heads=args.swin_heads, swin_window=args.swin_window,
                           name=args.tag)
loss = H.combined_loss if args.loss == 'combined' else 'mse'
model.compile(optimizer=Adam(args.lr), loss=loss, metrics=[H.psnr_metric, H.ssim_metric])
n_params = int(model.count_params())
print(f'{args.tag}: {n_params:,} parameters')

ckpt = os.path.join(run_dir, f'{args.tag}.keras')
hist_csv = os.path.join(run_dir, 'history.csv')
done_flag = os.path.join(run_dir, 'DONE')
state_json = os.path.join(run_dir, 'train_state.json')
if os.path.exists(done_flag):
    raise SystemExit(f'{args.tag} already finished (delete {done_flag} to train again)')
resuming = os.path.exists(os.path.join(run_dir, 'backup'))
prev_best, prev_seconds, n_resumes = -np.inf, 0.0, 0
if os.path.exists(hist_csv) and resuming:
    import csv as _csv
    rows = list(_csv.DictReader(open(hist_csv)))
    if rows:
        prev_best = max(float(r['val_psnr_metric']) for r in rows)
if os.path.exists(state_json):
    st = json.load(open(state_json))
    prev_seconds, n_resumes = st.get('train_seconds', 0.0), st.get('n_resumes', 0) + (1 if resuming else 0)
print(('RESUMING from backup; best val PSNR so far %.4f' % prev_best) if resuming else 'starting a new run')
es_kw = dict(monitor='val_psnr_metric', mode='max', patience=args.patience, min_delta=args.min_delta,
             restore_best_weights=True, verbose=1)
try:
    early = EarlyStopping(start_from_epoch=args.start_from_epoch, **es_kw)     # TF >= 2.11
except TypeError:
    print('this TF has no start_from_epoch -> EarlyStopping counts from epoch 1')
    early = EarlyStopping(**es_kw)
if args.schedule == 'plateau':
    lr_cb = ReduceLROnPlateau(monitor='val_psnr_metric', mode='max', factor=0.5, patience=args.plateau_patience,
                              min_delta=args.min_delta, cooldown=1, min_lr=1e-6, verbose=1)
else:
    lr_cb = LearningRateScheduler(H.lr_schedule)
cbs = [
    lr_cb,
    early,
    ModelCheckpoint(ckpt, monitor='val_psnr_metric', mode='max', save_best_only=True, verbose=1,
                    initial_value_threshold=None if prev_best == -np.inf else prev_best),
    CSVLogger(hist_csv, append=resuming),
    tf.keras.callbacks.BackupAndRestore(os.path.join(run_dir, 'backup'), delete_checkpoint=False),
]


class StopAfterHours(tf.keras.callbacks.Callback):
    def __init__(self, hours):
        super().__init__()
        self.hours, self.t0, self.hit = hours, time.time(), False

    def on_epoch_end(self, epoch, logs=None):
        if self.hours and (time.time() - self.t0) / 3600 > self.hours:
            self.hit = True
            self.model.stop_training = True
            print(f'\n--max_hours {self.hours} reached: stopping cleanly; re-run the same command to resume')


timer_cb = StopAfterHours(args.max_hours)
cbs.append(timer_cb)
t0 = time.time()
model.fit(ds(Xtr, Ytr, True), validation_data=ds(Xva, Yva, False),
          epochs=args.max_epochs, callbacks=cbs, verbose=args.verbose)
train_seconds = prev_seconds + (time.time() - t0)
json.dump({'train_seconds': train_seconds, 'n_resumes': n_resumes}, open(state_json, 'w'))
# NOTE: no final model.save(): ModelCheckpoint already holds the best epoch's weights

import csv as _csv
rows = list(_csv.DictReader(open(hist_csv)))
vals = [float(r['val_psnr_metric']) for r in rows]
best = int(np.argmax(vals))
finished = not timer_cb.hit
cfg = dict(vars(args), n_params=n_params, channel_order='rgb', input_size=128,
           n_train=len(Xtr), n_val=len(Xva), epochs_run=len(rows), best_epoch=best + 1,
           best_val_psnr=vals[best], train_seconds=train_seconds, n_resumes=n_resumes, finished=finished,
           devices=[d.name for d in tf.config.list_physical_devices()], tf_version=tf.__version__)
json.dump(cfg, open(os.path.join(run_dir, 'run_config.json'), 'w'), indent=2)
print(json.dumps(cfg, indent=2))
if finished:
    open(done_flag, 'w').write('finished\n')
    print('TRAINING FINISHED')
else:
    print('NOT FINISHED (time limit) -> run the same command again to resume')
