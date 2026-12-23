# HSENet: an efficient real-image denoiser

Code, data splits, trained weights and per-image results for

> L. Baloch, M. S. Ali, R. Ali, S. U. Bazai, and N. Mokhtar, “Deep Denoiser: A Hybrid Deep Learning Approach for
> Image Noise Reduction,” *IEEE Transactions on Consumer Electronics* (under review, manuscript TCE-2026-10-4168).

HSENet is a U-shaped encoder–decoder for denoising sRGB camera images. Each encoder stage has a multi-scale
(3×3 and 5×5) residual convolution block followed by squeeze-and-excitation (SE). The decoder gates its skip connections
with Attention-SE blocks, and the 8×8 bottleneck uses full self-attention with SE. The network has 11.57 M parameters and
works on 128×128 tiles; larger images are denoised with overlapping tiles.

HSENet is trained on **mixed-scale patches**: from every SIDD capture, half of the 128×128 training patches are cropped at
native resolution and half are 256×256 crops downscaled by two. One set of weights therefore works on full-resolution
and on downscaled images. **HSENet-S** is a heavier variant with eight Swin Transformer blocks (14.55 M parameters).

![architecture](figures/architecture.png)

The Swin blocks drawn in the figure are used only by HSENet-S.

## Main results

Every method is scored by the same code (`common_eval.py`) on the same images. Latency: Apple M2 Pro GPU, batch size 1,
after warm-up, with device synchronization, per 256×256 image.

**SIDD Validation** (official, 1,280 blocks of 256×256, native resolution) and **scene-disjoint test**
(scenes 009 and 010, 9 full images):

| Method | Params (M) | GFLOPs / 256² | Latency (ms) | SIDD Val PSNR / SSIM | Scene-disjoint PSNR / SSIM |
|---|---|---|---|---|---|
| DnCNN (retrained on the same split) | 0.56 | 72.9 | 22 | 36.67 / 0.872 | 39.78 / 0.949 |
| **HSENet** | 11.57 | 112.6 | 47 | 38.69 / 0.906 | 41.20 / 0.964 |
| HSENet-S (with Swin, native patches only) | 14.55 | 154.3 | 136 | 38.93 / 0.907 | 41.23 / 0.964 |
| Uformer-B (official weights) | 50.88 | 171.6 | 161 | 39.81 / 0.914 | 42.67 / 0.970 |
| Restormer (official weights) | 26.11 | 282.0 | 327 | 39.93 / 0.915 | 42.69 / 0.970 |
| NAFNet-width64 (official weights) | 115.98 | 126.6 | not timed on the M2 Pro | **40.21 / 0.918** | **43.76 / 0.975** |

HSENet and `HSENet_native` share one architecture, so the latency of HSENet was measured on the
`HSENet_native` model (same layers, different weights).

**Training scale and ablation** (Table VI of the paper). *Downscaled*: SIDD Validation blocks resized to 128×128
(bilinear) and scored against equally resized references ([`10_eval_downscaled.py`](10_eval_downscaled.py)).

| Model | Training patches | Native PSNR | Downscaled PSNR | Scene PSNR |
|---|---|---|---|---|
| **HSENet** | native + downscaled | 38.69 | **39.83** | 41.20 |
| HSENet_down | downscaled only | 33.19 | 39.73 | 37.31 |
| HSENet_native | native only | 38.75 | 37.81 | 41.08 |
| HSENetS | native only | **38.93** | 38.36 | 41.23 |
| HSENetS_noAtt (no attention gates, no bottleneck self-attention) | native only | 38.92 | — | **41.30** |
| DnCNN (retrained) | native only | 36.67 | 35.71 | 39.78 |
| Uformer-B (official) | SIDD-Medium | 39.81 | 36.97 | 42.67 |
| Restormer (official) | SIDD-Medium | 39.93 | 37.62 | 42.69 |
| NAFNet (official) | SIDD-Medium | 40.21 | 37.52 | 43.76 |

**RENOIR and NIND** (central 1024×1024 region of every image, native resolution, no fine-tuning):

| Method | RENOIR PSNR / SSIM / FOM | NIND PSNR / SSIM / FOM |
|---|---|---|
| Noisy input | 22.85 / 0.427 / 0.430 | 29.06 / 0.689 / 0.916 |
| BM3D | 23.16 / 0.457 / 0.438 | 30.00 / 0.744 / 0.925 |
| DnCNN (retrained) | 29.85 / 0.779 / 0.673 | 30.75 / 0.829 / 0.629 |
| **HSENet** | 30.31 / 0.820 / 0.775 | 32.94 / 0.903 / 0.801 |
| Uformer-B | 30.65 / 0.826 / 0.711 | 32.96 / 0.902 / 0.775 |
| Restormer | 30.78 / 0.836 / 0.746 | 33.22 / 0.904 / 0.766 |
| NAFNet | 25.24 / 0.737 / 0.597 | 27.52 / 0.796 / 0.694 |

**CBSD68, synthetic noise** (PSNR / SSIM; learned models trained on SIDD real noise only; BM3D receives the true σ for
Gaussian noise):

| Method | σ = 15 | σ = 25 | σ = 50 | Mixed (speckle + Gaussian + 2% salt-and-pepper) |
|---|---|---|---|---|
| Noisy input | 24.84 / 0.592 | 20.54 / 0.417 | 15.00 / 0.219 | 19.36 / 0.416 |
| BM3D | 33.31 / 0.924 | 30.30 / 0.865 | 26.03 / 0.737 | 22.50 / 0.653 |
| DnCNN (retrained) | 25.71 / 0.686 | 23.86 / 0.585 | 19.61 / 0.384 | 23.29 / 0.558 |
| **HSENet** | 27.90 / 0.850 | 24.85 / 0.774 | 19.60 / 0.629 | 23.52 / 0.670 |
| Uformer-B | 27.76 / 0.820 | 25.16 / 0.751 | 21.19 / 0.621 | 25.08 / 0.717 |
| Restormer | 28.35 / 0.836 | 25.64 / 0.759 | 19.50 / 0.554 | 25.98 / 0.731 |
| NAFNet | 25.59 / 0.776 | 14.13 / 0.306 | 4.96 / 0.003 | 22.98 / 0.660 |

NAFNet fails on three RENOIR and two NIND images (PSNR of roughly 10–12 dB on those images, see the per-image CSVs) and
on Gaussian noise with σ ≥ 25.

**DND**: no public ground truth; scores come from the benchmark server (see below). Visual examples:
`figures/fig7_dnd.png`.

Every number above can be traced to a per-image CSV in [`results/`](results/).

## Model names

| Name in this repository | Name in the paper | Notes |
|---|---|---|
| `HSENet` | HSENet | final model; mixed-scale patches; trained on Kaggle (TF 2.21) |
| `HSENet_down` | HSENet, downscaled only | Table VI; trained on Kaggle |
| `HSENet_native` | HSENet, native only | Table VI; trained on an M2 Pro (TF 2.15) |
| `HSENetS` | HSENet-S | eight Swin blocks; native patches; Tables II and VI |
| `HSENetS_noAtt` | HSENet-S w/o AG, SA | Table VI |
| `HSENet_submitted_v6` | network of the first submission | downscaled protocol only, for reference |

## Repository layout

```
hsenet_tf.py                  HSENet / HSENet-S (Keras), Swin block, losses, DnCNN, model loader
common_eval.py                PSNR / SSIM / Pratt FOM, tiled inference, dataset loaders (one implementation for all)
02_build_sidd_split.py        split SIDD-Small by capture and scene; native, downscaled or mixed 128x128 patches
03_train.py                   training (Adam 1e-4, batch 16, plateau schedule, early stopping on validation PSNR)
train/HSENet_kaggle_training.ipynb   notebook that trained the final HSENet on Kaggle
04_eval_keras.py              evaluate HSENet / DnCNN (or the noisy input) on any test set
05_eval_baselines.py          evaluate Restormer, Uformer, NAFNet and BM3D with the same protocol
06_dnd_submission.py          build the official DND sRGB submission
07_make_tables.py             tables from results/*.csv
08_sidd_benchmark_submission.py   SIDD Benchmark submission file
09_make_center_crops.py       central 1024x1024 crops for RENOIR and NIND
10_eval_downscaled.py         SIDD Validation under the downscaled protocol (Table VI)
scripts/reproduce_all.sh      every command behind the tables of the paper
configs/                      run_config.json of every trained model (hyper-parameters, seed, epochs, hardware)
logs/                         training histories (loss, PSNR, SSIM per epoch)
splits/manifest_instances.csv capture -> scene, phone, ISO, split (train / val / test_scene_disjoint)
results/                      per-image CSVs and summaries (sidd/, generalization/, downscaled/)
weights/                      HSENet.h5, checksums and download instructions for the other models
tools/                        split audit of the first submission, figure script, weight conversion
```

## Installation

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # HSENet (TensorFlow 2.15)
pip install -r requirements-baselines.txt  # only for Restormer / Uformer / BM3D
```

On Apple silicon, install `tensorflow-macos==2.15.0 tensorflow-metal` instead of `tensorflow`. HSENet-S runs its Swin
blocks on the CPU by default (`HSENET_SWIN_DEVICE=cpu`), because tensorflow-metal returned wrong gradients for the
window-attention operations; set `HSENET_SWIN_DEVICE=gpu` on other GPUs. HSENet itself has no Swin blocks and runs
entirely on the GPU.

## Data

Put the public datasets under `data/`:

```
data/SIDD_Small_sRGB_Only/Data/<capture>/{NOISY,GT}_SRGB_010.PNG    SIDD-Small (sRGB)        https://abdokamel.github.io/sidd/
data/SIDD_Validation/{ValidationNoisyBlocksSrgb,ValidationGtBlocksSrgb}.mat
data/RENOIR/RENOIR Dataset full/{input,groundtruth}/               RENOIR (Mi3 aligned)     https://ani.stat.fsu.edu/~abarbu/Renoir.html
data/NIND/{input,groundtruth}/                                      NIND (9 pairs)           https://commons.wikimedia.org/wiki/Natural_Image_Noise_Dataset
data/CBSD68/original_png/                                           CBSD68                   https://github.com/clausmichele/CBSD68-dataset
data/dnd_2017/{info.mat,images_srgb/}                               DND                      https://noise.visinf.tu-darmstadt.de/
```

Build the split and the training patches (scenes 009 and 010 are held out completely):

```bash
python 02_build_sidd_split.py                                                   # native patches
python 02_build_sidd_split.py --scale_mode mixed --out data/SIDD_scene_split_mixed   # HSENet training data
```

`splits/manifest_instances.csv` lists the partition of every capture, so the split can be checked without running
the script.

## Training

The final HSENet was trained with [`train/HSENet_kaggle_training.ipynb`](train/HSENet_kaggle_training.ipynb) on Kaggle
(NVIDIA T4, TensorFlow 2.21 with `tf_keras`): 47 epochs, best validation epoch 46, 6.5 h. Convert its output to a file
that loads in TensorFlow 2.15 with

```bash
python tools/weights_to_h5.py HSENet.weights.h5 weights/HSENet.h5
```

The equivalent local commands are

```bash
python 03_train.py --data data/SIDD_scene_split_mixed --tag HSENet --no_swin
python 03_train.py --tag HSENet_native --no_swin
python 03_train.py --tag HSENetS
python 03_train.py --tag HSENetS_noAtt --no_att_gate --no_bottleneck_sa
python 03_train.py --tag DnCNN_retrained --arch dncnn --loss mse
```

All runs use seed 2026, Adam (1e-4), batch size 16 and at most 100 epochs. The learning rate is halved after three epochs
without a 0.02 dB gain in validation PSNR, training stops after ten such epochs (not before epoch 10), and the weights of
the best epoch are kept.

## Evaluation

```bash
# official SIDD Validation set, native resolution
python 04_eval_keras.py --model weights/HSENet.h5 --dataset sidd_val --sidd_dir data/SIDD_Validation --out results/mine
# scene-disjoint test
python 04_eval_keras.py --model weights/HSENet.h5 --dataset scene_test --split_dir data/SIDD_scene_split --out results/mine
# any paired folder (e.g. the RENOIR / NIND crops)
python 04_eval_keras.py --model weights/HSENet.h5 --dataset paired --noisy_dir <noisy> --gt_dir <clean> --out results/mine
# synthetic noise
python 04_eval_keras.py --model weights/HSENet.h5 --dataset cbsd68 --sigma 25 --clean_dir data/CBSD68/original_png
python 04_eval_keras.py --model weights/HSENet.h5 --dataset mixed --clean_dir data/CBSD68/original_png
# downscaled protocol (Table VI)
python 10_eval_downscaled.py --model weights/HSENet.h5 --tag HSENet
```

`scripts/reproduce_all.sh` runs every evaluation of the paper, including the baselines.

### Metrics

* PSNR and SSIM (scikit-image, 7×7 window, `data_range=255`) on uint8 RGB images.
* MSE on images scaled to [0, 1].
* Pratt's figure of merit (FOM): Canny edges (σ = 1) on the luminance of the clean and the denoised image,
  α = 1/9, range (0, 1], higher is better.
* Mixed noise (`--dataset mixed`): speckle x·(1+n), n ~ N(0, 0.1²), plus Gaussian noise (σ = 15) and 2%
  salt-and-pepper, seed 0.

### DND

DND has no public ground truth. Build the submission and upload it to the benchmark website:

```bash
python 06_dnd_submission.py --model weights/HSENet.h5 --dnd_dir data/dnd_2017 --out dnd_submission
cd dnd_submission && zip -r ../hsenet_dnd_srgb.zip bundled
```

## Changes since the first submission

The first submitted version of the paper had four problems, all corrected here:

1. The SIDD split was made per patch, so every test patch came from an image that also supplied training patches.
   `tools/01_audit_current_split.py` and `tools/audit_split_report.txt` document this.
2. All test images were downscaled from 256×256 to 128×128, and the transformer baselines received BGR input.
3. The Swin layers of the submitted network held no weights and acted as identity layers, so that network was in effect
   the HSENet architecture without Swin blocks.
4. Baselines were timed on different devices.

This repository uses a split by capture and scene, scores every method at native resolution with one protocol, trains
HSENet on mixed-scale patches, and evaluates working Swin blocks separately as HSENet-S.

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

MIT (see [`LICENSE`](LICENSE)). The datasets and the baseline models keep their own licences.
