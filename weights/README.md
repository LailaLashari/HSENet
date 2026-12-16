# Trained weights

The weight files are larger than GitHub's 100 MB file limit, so they are attached to the
GitHub **Release** of this repository (or use Git LFS) instead of being committed.

| File | Model | Parameters | Size | Used for |
|---|---|---|---|---|
| `HSENet_full.keras` | HSENet (with Swin blocks) | 14,548,375 | 175 MB | all main results |
| `abl_noSwin.keras` | HSENet without Swin blocks | 11,568,215 | 139 MB | ablation, fast variant |
| `DnCNN_retrained.keras` | DnCNN retrained on the same split | 560,323 | 7 MB | baseline |

Download them into this folder and check them with

```bash
cd weights && sha256sum -c SHA256SUMS
```

Baseline weights are the authors' official SIDD models and must be downloaded from their
repositories into `weights/baselines/`:

* Restormer: `real_denoising.pth` from https://github.com/swz30/Restormer (save as `restormer_real_denoising.pth`)
* Uformer: `Uformer_B.pth` (SIDD) from https://github.com/ZhendongWang6/Uformer
