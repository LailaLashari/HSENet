# Trained weights

`HSENet.h5` (46.6 MB), the model reported in the paper, is included in this folder. It is a Keras-2 HDF5 file that
loads with `hsenet_tf.load_any` under TensorFlow 2.15 (it was converted from the Kaggle output with
`tools/weights_to_h5.py`; the outputs of the two files are identical).

The models of the ablation study are attached to the GitHub **Release** of this repository, because some of them
exceed GitHub's 100 MB file limit.

| File | Model | Training patches | Parameters | Size | Used for |
|---|---|---|---|---|---|
| `HSENet.h5` | HSENet | native + downscaled | 11,568,215 | 47 MB | all main results |
| `HSENet_down.h5` | HSENet | downscaled only | 11,568,215 | 47 MB | Table VI |
| `HSENet_native.keras` | HSENet | native only | 11,568,215 | 139 MB | Table VI |
| `HSENetS.keras` | HSENet-S (with Swin blocks) | native only | 14,548,375 | 175 MB | Tables II and VI |
| `HSENetS_noAtt.keras` | HSENet-S without attention gates and bottleneck self-attention | native only | 14,275,651 | 172 MB | Table VI |
| `DnCNN_retrained.keras` | DnCNN retrained on the same split | native only | 560,323 | 7 MB | baseline |

Check the files with

```bash
cd weights && sha256sum -c SHA256SUMS --ignore-missing
```

Baseline weights are the authors' official SIDD models; download them into `weights/baselines/`:

* Restormer: `real_denoising.pth` from https://github.com/swz30/Restormer (save as `restormer_real_denoising.pth`)
* Uformer: `Uformer_B.pth` (SIDD) from https://github.com/ZhendongWang6/Uformer
* NAFNet: `NAFNet-SIDD-width64.pth` from https://github.com/megvii-research/NAFNet
