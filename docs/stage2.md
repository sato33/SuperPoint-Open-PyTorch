# Stage 2 · Train MagicPoint on COCO

[English](stage2.md) | [日本語](stage2_ja.md)


Run from the repository root in the same environment as [Stage 1](stage1.md). The detector trained on synthetic shapes detects points in transformed images; the detections are mapped back and aggregated (Homographic Adaptation). `--cohort formal` selects the bundled fixed COCO split and final Stage 1 state. Checkpoint-comparison data is not needed for standard training.

## Download and verify COCO train2014

Review the [COCO terms of use](https://cocodataset.org/dataset/termsofuse.htm), then agree at the interactive prompt to download, or place previously downloaded images in `data/coco/train2014/`. Use `--accept-terms` in a non-interactive environment only after accepting the terms. Select a source configuration with `--sources PATH`.

```bash
python scripts/download_data.py coco --data-root data
python scripts/setup_data.py --verify-coco data/coco/train2014
```

The downloader extracts training images and annotations; teacher generation uses images only. Verification checks filenames and fixed-split consistency for all 82,783 COCO train2014 images and checks image hashes for the 78,592 images in the fixed metadata. The default `--decode sample` decodes one sample; `--decode all` decodes all 78,592. Fixed image IDs, hashes, split, and transform information are loaded from `superpoint_open/recipes/cohorts/` in the package.

## Calibrate teacher points and generate the full set

Calibration chooses a score threshold so that the detections aggregated from 100 HA observations reach the existing target count. The fixed COCO recipe targets an average of 203.67578125 points per view on its default 256-image calibration set. The selected threshold is then used to generate teachers for all 75,824 images with the same preprocessing and inference conditions. With custom data, calibrate for a suitable target count and check the mean generated teacher count. Do not change the formal recipe's target or calculation method.

To resume teacher generation, use the same source-code version as at the start. With a different version, generate teachers into a new output directory. This restriction applies to resuming teacher generation, not to resuming a training checkpoint.

Because all points at or above the threshold are included, including tied scores, the resulting count may differ from the target. Calibration and generation require the `.pth` and `.pt` from the same 50,000-update run.

```bash
python scripts/generate_pseudo_labels.py --mode calibrate --cohort formal \
  --image-root data/coco/train2014 --weights runs/stage1/magicpoint.pth \
  --parent-checkpoint runs/stage1/update-00050000.pt \
  --output runs/stage2-calibration.json --device cuda

python scripts/generate_pseudo_labels.py --mode generate --cohort formal \
  --image-root data/coco/train2014 --weights runs/stage1/magicpoint.pth \
  --parent-checkpoint runs/stage1/update-00050000.pt \
  --calibration runs/stage2-calibration.json --output data/stage2-teachers --device cuda
```

## Standard training · use the fixed COCO teachers

```bash
python scripts/train_magicpoint.py --stage 2 --cohort formal \
  --config configs/magicpoint_coco_border8.yaml --data-root data/coco/train2014 \
  --teachers data/stage2-teachers --initialize runs/stage1/magicpoint.pth \
  --output runs/stage2 --device cuda
```

The [training configuration](../configs/magicpoint_coco_border8.yaml) uses 100 observations for teacher generation, CUDA FP32, TF32 disabled, channels-last, and inference batches of 16 observations.

Stage 1 model weights are carried forward and Adam is initialized anew. Training runs 15,000 updates with learning rate 0.001, batch size 32, seed 0, FP32, and 8 DataLoader workers. Input size is 240 × 320. Teacher points within 8 pixels of the image border are removed, and cross-entropy is applied to every cell, including empty cells. No validation is run during training.

`formal_recipe: true` in `run.json` means the fixed COCO split, teacher lineage, and training settings meet the Stage 2 formal recipe conditions. Training on custom data sets it to `false`. CUDA runs can produce numerical differences even under the same conditions; this flag does not guarantee bitwise-identical model or optimizer states.

The published model uses the 15,000-update weights. For standard training, **pass `runs/stage2/magicpoint.pth` directly to [Stage 3](stage3.md) for teacher generation and initialization**. Use [checkpoint selection](#strict-reproduction-and-checkpoint-selection) only for strict-reproduction mode, and retain the entire run directory.

## Strict reproduction and checkpoint selection

Use the final 15,000-update weights for ordinary Stage 3 training. Run the following only to compare checkpoints and preserve selection lineage for strict-reproduction mode. Selection requires a completed formal Stage 2 run. To create metrics, provide the [fixed evaluation inventory](stage2-inventory.md). If you already have the corresponding `runs/stage2/candidate_metrics.json` for that run, start with the second command.

```bash
python scripts/select_magicpoint.py --mode evaluate --run runs/stage2 \
  --image-root data/coco/train2014 --scannet-root data/scannet \
  --megadepth-root data/megadepth --inventory-root data/selection/inventory --device cuda
python scripts/select_magicpoint.py --run runs/stage2
```

Selection compares checkpoints at updates 1,000, 3,000, 5,000, 7,000, 10,000, and 15,000. It calibrates a threshold to bring the mean detections after 100 observations closest to 200, then measures 3 px repeatability on an independent comparison set. Candidates within 0.5 percentage points of the best score are retained and ordered by border detection rate, detections in artificial borders, conditional 1 px correspondence rate, correspondence RMSE, and update count. Results are saved in `runs/stage2/selected/`. Strict Stage 3 requires the selected weights, the original complete `runs/stage2` directory, and evaluation inputs.

## Custom data (alternative workflow)

Place images in `data/my-images/`. JPEG, PNG, BMP, and TIFF are supported, including subdirectories. If these images will also be used for Stage 3, place them directly in `data/my-images/` and follow the [image size and filename requirements](stage3.md#custom-images-alternative-workflow).

The example below uses the output from [Stage 1](stage1.md). If you have a sufficiently trained MagicPoint, replace `--weights` and `--initialize` with its `.pth` or the [synthetic-shapes pretrained weights](../models/README.md).

### Generate pseudo-labels and train

```bash
IMAGES=data/my-images
INITIAL=runs/stage1/magicpoint.pth

python scripts/generate_pseudo_labels.py --mode calibrate \
  --image-root "$IMAGES" --weights "$INITIAL" \
  --output runs/my-calibration.json --target-points-per-view 100 --device cuda

python scripts/generate_pseudo_labels.py --mode generate \
  --image-root "$IMAGES" --weights "$INITIAL" \
  --calibration runs/my-calibration.json --output runs/my-teachers --device cuda

python scripts/train_magicpoint.py --stage 2 --data-root "$IMAGES" \
  --teachers runs/my-teachers --initialize "$INITIAL" \
  --output runs/my-stage2 --learning-rate 0.001 --batch-size 32 \
  --seed 0 --updates 15000 --device cuda
```

Calibration is saved to `runs/my-calibration.json`; teachers and their index are saved under `runs/my-teachers/`. The product of the target point count and image count must be an integer. Increase `--target-points-per-view` to retain more points or decrease it to retain fewer, then calibrate again. Lowering a directly specified score threshold retains more points; raising it retains fewer.

To specify a score threshold directly instead of a calibration result, replace `--calibration runs/my-calibration.json` in the generation command with `--threshold 0.01`. `0.01` is only an example, not a recommended formal-recipe value. Standard training with the fixed COCO split should use the calibration command above.

Use the same weights, device type, and environment for calibration and generation. If generation is interrupted, add `--resume` with the same arguments. Completed output is retained; use a new output directory if images or settings change.

Set DataLoader workers with `--workers`. The default is 8. Tune for CPU and storage capacity, starting with 0 (the main process) or a small number and increasing only while it reduces GPU input stalls. If there are fewer than 32 images, lower the batch size to no more than the image count. Adjust learning rate, batch size, seed, and total updates using the options above. For additional training with a fresh Adam state, pass a trained MagicPoint model to `--initialize`.

## Resume an interrupted run

```bash
python scripts/train_magicpoint.py --resume runs/stage2/update-00010000.pt \
  --output runs/stage2-resumed --device cuda
```

`--resume` restores Adam and the data-loader position as well. Add `--stop-after 10000` to the initial command to stop at this point. After resuming, use `runs/stage2-resumed/magicpoint.pth` in Stage 3. The worker count can be changed on resume, for example with `--workers 8`; if omitted, the saved value is used.

## Additional training

To extend from the final `update-00015000.pt` while preserving Adam, use `--resume` and a new total such as `--updates 20000`. To initialize Adam anew, use the custom-data example with a new output directory and `--initialize runs/stage2/magicpoint.pth`.

## Smoke test (optional, small scale)

Use the trained Stage 1 weights and a bundled photo. This example calibrates, generates, and trains on one image to check the inputs and outputs.

```bash
mkdir -p data/check-images
cp examples/images/osaka_castle_02.jpg data/check-images/
python scripts/generate_pseudo_labels.py --mode calibrate \
  --image-root data/check-images --weights runs/stage1/magicpoint.pth \
  --target-points-per-view 100 --output runs/check-stage2-calibration.json --device cuda
python scripts/generate_pseudo_labels.py --mode generate \
  --image-root data/check-images --weights runs/stage1/magicpoint.pth \
  --calibration runs/check-stage2-calibration.json --output data/check-stage2-teachers --device cuda
python scripts/train_magicpoint.py --stage 2 --data-root data/check-images \
  --teachers data/check-stage2-teachers --initialize runs/stage1/magicpoint.pth \
  --output runs/check-stage2 --batch-size 1 --updates 2 --workers 0 --device cuda
```

## Optional quality checks: real images and border diagnostics

Use COCO train2014 to measure repeatability under transformations and responses near image borders. MagicPoint and SuperPoint are supported. For custom image diagnostics, put JPEG or PNG files in a flat directory.

```bash
WEIGHTS=runs/stage2/magicpoint.pth
python scripts/eval_detector.py --dataset coco --checkpoint "$WEIGHTS" \
  --dataset-root data/coco/train2014 --output runs/evaluation \
  --run-id coco_all --mode custom --device cuda
python scripts/eval_detector.py --dataset edge --checkpoint "$WEIGHTS" \
  --dataset-root data/coco/train2014 --output runs/evaluation \
  --run-id edge_all --mode custom --device cuda
python scripts/eval_detector.py --dataset boundary --condition both \
  --checkpoint "$WEIGHTS" --output runs/evaluation \
  --run-id boundary_all --mode custom --device cuda
```

Custom `coco` evaluation does not need COCO annotations. `boundary` generates artificial images to measure responses to boundaries within the images. On CUDA, choose `--condition Native`, `HA100`, or `both`. Diagnostics on training images do not measure generalization to unseen images.

For fixed COCO evaluation of the SuperPoint detector, see the [optional supplementary evaluation](evaluation.md#optional-fixed-coco-superpoint-detector-evaluation).
