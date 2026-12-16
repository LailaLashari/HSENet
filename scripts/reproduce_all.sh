#!/usr/bin/env bash
# Reproduce every table in the paper. Run from the repository root after preparing data/ and weights/
# (see README). Each step writes per-image CSVs and appends a summary to results/summary.csv.
set -euo pipefail
OUT=${OUT:-results/reproduced}
W=weights
RA=third_party/Restormer/basicsr/models/archs/restormer_arch.py
RW=weights/baselines/restormer_real_denoising.pth
UR=third_party/Uformer
UW=weights/baselines/Uformer_B.pth
CL=data/CBSD68/original_png
mkdir -p "$OUT"

# ---- 1. data split (by capture and scene, native-resolution 128x128 crops) ----------------------
[ -d data/SIDD_scene_split/train ] || python 02_build_sidd_split.py

# ---- 2. training (optional: released weights reproduce the paper) ------------------------------
if [ "${TRAIN:-0}" = "1" ]; then
  python 03_train.py --tag HSENet_full
  python 03_train.py --tag abl_noSwin --no_swin
  python 03_train.py --tag abl_noAttention --no_att_gate --no_bottleneck_sa
  python 03_train.py --tag DnCNN_retrained --arch dncnn --loss mse
  W=runs
fi
hs()  { echo "$W/HSENet_full.keras"; }
[ "$W" = runs ] && hs() { echo runs/HSENet_full/HSENet_full.keras; }

keras_models=("HSENet:$(hs)" "HSENetNoSwin:$W/abl_noSwin.keras" "DnCNN:$W/DnCNN_retrained.keras")
[ "$W" = runs ] && keras_models=("HSENet:runs/HSENet_full/HSENet_full.keras" "HSENetNoSwin:runs/abl_noSwin/abl_noSwin.keras" "DnCNN:runs/DnCNN_retrained/DnCNN_retrained.keras")

run_all () {   # $1 = tag suffix, rest = dataset arguments
  local suf=$1; shift
  python 04_eval_keras.py --model none "$@" --out "$OUT" --tag "noisy$suf"
  for km in "${keras_models[@]}"; do
    python 04_eval_keras.py --model "${km#*:}" --channel_order rgb "$@" --out "$OUT" --tag "${km%%:*}$suf"
  done
  python 05_eval_baselines.py --method bm3d "$@" --out "$OUT" --tag "BM3D$suf"
  python 05_eval_baselines.py --method restormer --restormer_arch $RA --restormer_weights $RW "$@" --out "$OUT" --tag "Restormer$suf"
  python 05_eval_baselines.py --method uformer --uformer_repo $UR --uformer_weights $UW "$@" --out "$OUT" --tag "Uformer$suf"
}

# ---- 3. SIDD Validation (Table I/II) and scene-disjoint test ------------------------------------
run_all "" --dataset sidd_val --sidd_dir data/SIDD_Validation
run_all "" --dataset scene_test --split_dir data/SIDD_scene_split

# ---- 4. other real-noise datasets: central 1024x1024 crop of every image -----------------------
python 09_make_center_crops.py "data/RENOIR/RENOIR Dataset full/input" "data/RENOIR/RENOIR Dataset full/groundtruth" data/crops/renoir
python 09_make_center_crops.py data/NIND/input data/NIND/groundtruth data/crops/nind
for d in renoir nind; do
  run_all "_$d" --dataset paired --noisy_dir data/crops/$d/input --gt_dir data/crops/$d/groundtruth
done

# ---- 5. synthetic noise: CBSD68 (sigma 15/25/50) and mixed noise --------------------------------
for s in 15 25 50; do run_all "" --dataset cbsd68 --sigma $s --clean_dir $CL; done
run_all "" --dataset mixed --clean_dir $CL
# BM3D with the true sigma for Gaussian noise (as in the paper):
for s in 15 25 50; do
  python 05_eval_baselines.py --method bm3d --bm3d_known_sigma --dataset cbsd68 --sigma $s --clean_dir $CL --out "$OUT" --tag BM3D
done

# ---- 6. DND (official server; no public ground truth) -------------------------------------------
python 06_dnd_submission.py --model "$(hs)" --dnd_dir data/dnd_2017 --out dnd_submission
echo "Zip dnd_submission/bundled and upload it at https://noise.visinf.tu-darmstadt.de/"

python 07_make_tables.py "$OUT"
