# HSENet: Hybrid Squeeze-and-Excitation / Swin Denoiser

Code, data splits, trained weights and per-image results for the paper

> L. Baloch, M. S. Ali, R. Ali, S. U. Bazai, and N. Mokhtar, “Deep Denoiser: A Hybrid Deep Learning Approach for
> Image Noise Reduction,” *IEEE Transactions on Consumer Electronics* (under review, manuscript TCE-2026-10-4168).

HSENet is a U-shaped encoder–decoder for real-camera (sRGB) image denoising. Every stage combines a multi-scale
(3×3 / 5×5) residual convolution block with squeeze-and-excitation (SE) channel recalibration and a Swin Transformer
block (8×8 windows, alternating regular / shifted windows, relative position bias). Decoder skip connections are gated
by Attention-SE blocks and the 8×8 bottleneck uses full self-attention with SE. The model has 14.55 M parameters and
processes 128×128 tiles; larger images are denoised with overlapping tiles.

![architecture](figures/architecture.png)

## Main results

All methods are scored by the same code (`common_eval.py`) on the same images at native resolution.
Latency: Apple M2 Pro GPU, batch 1, after warm-up, synchronised, per 256×256 image.

**SIDD Validation** (official, 1,280 blocks of 256×256) and **scene-disjoint SIDD test** (scenes 009 and 010, 9 full images):

| Method | Params (M) | GFLOPs / 256² | Latency (ms) | SIDD Val PSNR / SSIM | Scene-disjoint PSNR / SSIM |
|---|---|---|---|---|---|
| DnCNN (retrained on the same split) | 0.56 | 72.9 | 22 | 36.67 / 0.872 | 39.78 / 0.949 |
| HSENet w/o Swin | 11.57 | 112.6 | 47 | 38.75 / 0.906 | 41.08 / 0.964 |
| **HSENet** | 14.55 | 154.3 | 136 | **38.93 / 0.907** | **41.23 / 0.964** |
| Uformer-B (official weights) | 50.88 | 171.6 | 161 | 39.81 / 0.914 | 42.67 / 0.970 |
| Restormer (official weights) | 26.11 | 282.0 | 327 | 39.93 / 0.915 | 42.69 / 0.970 |

**RENOIR and NIND** (central 1024×1024 region of every image, native resolution, no fine-tuning):

| Method | RENOIR PSNR / SSIM / FOM | NIND PSNR / SSIM / FOM |
|---|---|---|
| Noisy input | 22.85 / 0.427 / 0.430 | 29.06 / 0.689 / 0.916 |
| BM3D | 23.16 / 0.457 / 0.438 | 30.00 / 0.744 / 0.925 |
| DnCNN (retrained) | 29.85 / 0.779 / 0.673 | 30.75 / 0.829 / 0.629 |
| HSENet w/o Swin | 30.21 / 0.820 / 0.731 | 30.95 / 0.852 / 0.648 |
| **HSENet** | 30.41 / 0.824 / 0.680 | 31.26 / 0.853 / 0.647 |
| Uformer-B | 30.65 / 0.826 / 0.711 | 32.96 / 0.902 / 0.775 |
| Restormer | 30.78 / 0.836 / 0.746 | 33.22 / 0.904 / 0.766 |

**CBSD68, synthetic noise** (PSNR / SSIM; learned models trained on SIDD real noise only; BM3D gets the true σ for Gaussian noise):

| Method | σ = 15 | σ = 25 | σ = 50 | Mixed (speckle + Gaussian + 2% salt-and-pepper) |
|---|---|---|---|---|
| Noisy input | 24.84 / 0.592 | 20.54 / 0.417 | 15.00 / 0.219 | 19.36 / 0.416 |
| BM3D | 33.31 / 0.924 | 30.30 / 0.865 | 26.03 / 0.737 | 22.50 / 0.653 |
| DnCNN (retrained) | 25.71 / 0.686 | 23.86 / 0.585 | 19.61 / 0.384 | 23.29 / 0.558 |
| **HSENet** | 26.83 / 0.803 | 25.03 / 0.740 | 20.93 / 0.615 | 23.94 / 0.662 |
| Uformer-B | 27.76 / 0.820 | 25.16 / 0.751 | 21.19 / 0.621 | 25.08 / 0.717 |
| Restormer | 28.35 / 0.836 | 25.64 / 0.759 | 19.50 / 0.554 | 25.98 / 0.731 |

**DND**: no public ground truth; use `06_dnd_submission.py` and the benchmark server. Visual examples: `figures/fig7_dnd.png`.

Per-image results for every number are in [`results/`](results/).

## Repository layout

```
hsenet_tf.py                  HSENet model (Keras), Swin block, losses, DnCNN, loader
common_eval.py                one implementation of PSNR / SSIM / Pratt FOM, tiled inference, dataset loaders
02_build_sidd_split.py        split SIDD-Small by capture and scene; 128x128 crops at native resolution
03_train.py                   training (Adam 1e-4, batch 16, plateau LR schedule, early stopping on val PSNR)
04_eval_keras.py              evaluate HSENet / DnCNN (or the noisy input) on any test set
05_eval_baselines.py          evaluate Restormer, Uformer and BM3D with the same protocol
06_dnd_submission.py          create the official DND sRGB submission (no public ground truth)
07_make_tables.py             build tables from results/*.csv
08_sidd_benchmark_submission.py   SIDD Benchmark submission file
09_make_center_crops.py       central 1024x1024 crops used for RENOIR and NIND
scripts/reproduce_all.sh      every command behind the paper's tables
configs/                      run_config.json of every trained model (all hyper-parameters, seed, epochs)
logs/                         training histories (loss, PSNR, SSIM per epoch)
splits/manifest_instances.csv capture -> scene, phone, ISO, split (train / val / test_scene_disjoint)
results/                      per-image CSVs and summaries for every method and dataset
weights/                      checksums and download instructions for the trained models
tools/                        audit of the split used in the first submission (see "Version history")
```

## Installation

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # HSENet (TensorFlow 2.15)
pip install -r requirements-baselines.txt  # only for Restormer / Uformer / BM3D
```

On Apple silicon install `tensorflow-macos==2.15.0 tensorflow-metal` instead of `tensorflow`.
The Swin blocks run on the CPU by default (`HSENET_SWIN_DEVICE=cpu`) because tensorflow-metal computed wrong gradients for
the window-attention operations; the rest of the network runs on the GPU. This setting was used for training and for all
reported latencies. Set `HSENET_SWIN_DEVICE=gpu` on other GPUs.

## Data

Place the public datasets under `data/`:

```
data/SIDD_Small_sRGB_Only/Data/<capture>/{NOISY,GT}_SRGB_010.PNG    SIDD-Small (sRGB)        https://abdokamel.github.io/sidd/
data/SIDD_Validation/{ValidationNoisyBlocksSrgb,ValidationGtBlocksSrgb}.mat
data/RENOIR/RENOIR Dataset full/{input,groundtruth}/               RENOIR (Mi3 aligned)     https://ani.stat.fsu.edu/~abarbu/Renoir.html
data/NIND/{input,groundtruth}/                                      NIND (9 pairs)           https://commons.wikimedia.org/wiki/Natural_Image_Noise_Dataset
data/CBSD68/original_png/                                           CBSD68                   https://github.com/clausmichele/CBSD68-dataset
data/dnd_2017/{info.mat,images_srgb/}                               DND                      https://noise.visinf.tu-darmstadt.de/
```

Create the split (by capture and by scene; scenes 009 and 010 are held out completely):

```bash
python 02_build_sidd_split.py      # writes data/SIDD_scene_split/ (train 135 captures, val 16, test 9)
```

`splits/manifest_instances.csv` lists the partition of every capture, so the split can be checked without running the script.

## Training

```bash
python 03_train.py --tag HSENet_full                       # ~76 h on an M2 Pro
python 03_train.py --tag abl_noSwin --no_swin              # ablation: no Swin blocks
python 03_train.py --tag abl_noAttention --no_att_gate --no_bottleneck_sa
python 03_train.py --tag DnCNN_retrained --arch dncnn --loss mse
```

All runs use seed 2026, Adam (1e-4), batch 16, up to 100 epochs, learning rate halved after 3 epochs without a
0.02 dB gain in validation PSNR, early stopping after 10 such epochs (not before epoch 10), best-epoch weights.

## Evaluation

```bash
# HSENet on the official SIDD Validation set
python 04_eval_keras.py --model weights/HSENet_full.keras --dataset sidd_val --sidd_dir data/SIDD_Validation --out results/mine
# scene-disjoint test
python 04_eval_keras.py --model weights/HSENet_full.keras --dataset scene_test --split_dir data/SIDD_scene_split --out results/mine
# any paired folder (e.g. RENOIR / NIND crops)
python 04_eval_keras.py --model weights/HSENet_full.keras --dataset paired --noisy_dir <noisy> --gt_dir <clean> --out results/mine
# synthetic noise
python 04_eval_keras.py --model weights/HSENet_full.keras --dataset cbsd68 --sigma 25 --clean_dir data/CBSD68/original_png
python 04_eval_keras.py --model weights/HSENet_full.keras --dataset mixed --clean_dir data/CBSD68/original_png
```

`scripts/reproduce_all.sh` runs every evaluation in the paper, including the baselines.

### Metrics

* PSNR and SSIM (scikit-image, 7×7 window, `data_range=255`) on uint8 RGB images at native resolution.
* MSE on images scaled to [0, 1].
* Pratt's figure of merit (FOM): Canny edges (σ = 1) of the luminance of the clean and the denoised image,
  α = 1/9, range (0, 1], higher is better.
* Mixed noise (`--dataset mixed`): speckle x·(1+n), n ~ N(0, 0.1²) + Gaussian (σ = 15) + 2% salt-and-pepper, seed 0.

### DND

DND has no public ground truth. Create the submission and upload it to the benchmark website:

```bash
python 06_dnd_submission.py --model weights/HSENet_full.keras --dnd_dir data/dnd_2017 --out dnd_submission
cd dnd_submission && zip -r ../hsenet_dnd_srgb.zip bundled
```

## Version history

The first submitted version of the paper used a patch-level random split of SIDD (test patches shared source images
with training patches), down-scaled all images from 256×256 to 128×128, and contained Swin layers without a forward
computation (identity layers). `tools/01_audit_current_split.py` and `tools/audit_split_report.txt` document the split
problem. This repository is the corrected version: split by capture and scene, native resolution, working Swin blocks,
and one evaluation protocol for all methods.

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

MIT (see [`LICENSE`](LICENSE)). The datasets and the baseline models keep their own licences.
