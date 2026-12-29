# Stage 3 · Jointly train the SuperPoint detector and descriptor

[English](stage3.md) | [日本語](stage3_ja.md)


Use the **15,000-update `runs/stage2/magicpoint.pth`** from [Stage 2](stage2.md) for teacher generation and initialization. Run from the repository root in a [Linux and CUDA environment](environments.md). Standard training needs COCO train2014 and this weight file.

## Standard training

### 1. Prepare the fixed COCO image cohort

Bundled Stage 3 metadata selects 82,118 eligible images for teacher generation, 81,927 for training, and 191 for monitoring. No manual copying or image-list construction is needed. Use the same `data/coco/train2014/` for calibration, generation, and training. Stage 2 verification should already be complete.

```bash
python scripts/setup_data.py --verify-coco data/coco/train2014 --decode sample
```

### 2. Generate teacher points over the full images

Calibrate in two stages using the final Stage 2 weights. Generation Calibration selects the score threshold for teacher points saved for all images, targeting about 775 points per image to keep teacher density consistent. Retain Calibration selects the threshold for positive cells retained in training crops, targeting about 106 cells per view to keep the density of training labels consistent. Generation Calibration uses 128 fixed calibration images and is checked on an independent set of 384 images. Retain thresholds use 126 crop-eligible calibration images (252 views) and 382 comparison images (764 views). Thresholds are determined using only the calibration sets. Calibration stops with an error if the comparison results fall outside the allowed range. Teacher generation uses 240 × 320 tiles with 176 px vertical and 256 px horizontal strides, aggregating 100 observations per tile. Inference uses FP16 autocast and aggregation uses FP32; NMS size 4 is applied within tiles and after merging.

```bash
python scripts/generate_pseudo_labels.py --stage 3 --mode calibrate \
  --fixed-coco-cohorts --image-root data/coco/train2014 \
  --weights runs/stage2/magicpoint.pth \
  --output runs/stage3-calibration --device cuda

python scripts/generate_pseudo_labels.py --stage 3 --mode generate \
  --fixed-coco-cohorts --image-root data/coco/train2014 \
  --weights runs/stage2/magicpoint.pth --calibration runs/stage3-calibration \
  --output data/stage3-teachers --device cuda
```

Calibration results are saved to `runs/stage3-calibration/generation.json` and `runs/stage3-calibration/retain.json`. If generation is interrupted, add `--resume` with the same arguments. On completion, `data/stage3-teachers/manifest.json` and per-image NPZ files are present.

### 3. Train SuperPoint for 100,000 updates

```bash
python scripts/train_superpoint.py --config configs/superpoint_coco_stage3.yaml \
  --fixed-coco-cohort --data-root data/coco/train2014 \
  --teachers data/stage3-teachers --initialize runs/stage2/magicpoint.pth \
  --output runs/stage3 --device cuda
```

The [published-model training configuration](../configs/superpoint_coco_stage3.yaml) carries forward the shared and detector weights, and initializes the descriptor head and Adam. It uses seed 0, FP32, 8 workers, and 32 image pairs per update. The learning rate is 0.0004 through update 70,000, then follows cosine decay to 0.00004. Independently transformed views exclude teacher points within 8 px of the border; the descriptor loss coefficient is 20,000. See [image generation and loss details](improvements.md).

The default DataLoader worker count is 8. Adjust with `--workers` for available CPU and storage capacity; avoid setting it higher than those resources can support. Training does not run validation. When `runs/stage3/run.json` reports `COMPLETED`, use `runs/stage3/superpoint.pth` for [evaluation](evaluation.md) or matching.

```bash
python examples/match_images.py --weights runs/stage3/superpoint.pth \
  --image-a examples/images/osaka_castle_01.jpg --image-b examples/images/osaka_castle_02.jpg \
  --output matches.jpg --device cuda
```

Pass the same Stage 2 weights used for calibration to `--initialize`. Stage 3 checks the parent-weight hash before training.

## Strict reproduction (when fixed lineage is required)

Use this section instead of the calibration, generation, and training commands in the standard workflow. Standard training calibrates generation and retain thresholds on 128 fixed COCO calibration images from the newly trained final Stage 2 model, then checks them on an independent set of 384 images. It does not require MegaDepth or ScanNet evaluation images, the Stage 2 selection inventory, or a formal selection record. Strict-reproduction mode first performs [Stage 2 checkpoint selection](stage2.md#strict-reproduction-and-checkpoint-selection), then calibrates thresholds from the selected model. It runs 13 quality checks, including teacher-point counts, retained cells, repeatability, localization error, and tile boundaries. Full-image pseudo-label generation proceeds only if all 13 checks pass. Selection and evaluation records can differ across training runs. If fixed inputs are unavailable and there is no corresponding selection result, use standard training. A standalone `.pth` or teachers produced by standard training cannot be used in strict-reproduction mode.

Use COCO train2014 and the Stage 2 run directory. First calibrate the threshold for points saved across all images and the threshold for points retained after projection into training views. The pilot uses 512 images. After it passes, generate teachers for 82,118 eligible images, of which 81,927 are used for training.

```bash
python scripts/generate_pseudo_labels.py --stage 3 --mode calibrate \
  --cohort formal --image-root data/coco/train2014 \
  --stage2-run runs/stage2 --output runs/stage3-evidence/calibration --device cuda

python scripts/generate_pseudo_labels.py --stage 3 --mode pilot \
  --cohort formal --image-root data/coco/train2014 \
  --stage2-run runs/stage2 --calibration runs/stage3-evidence/calibration \
  --output runs/stage3-evidence/pilot --device cuda

python scripts/generate_pseudo_labels.py --stage 3 --mode generate \
  --cohort formal --image-root data/coco/train2014 \
  --stage2-run runs/stage2 --calibration runs/stage3-evidence/calibration \
  --pilot runs/stage3-evidence/pilot --output data/stage3-formal-teachers --device cuda

python scripts/train_superpoint.py --formal \
  --config configs/superpoint_coco_stage3.yaml \
  --data-root data/coco/train2014 --teachers data/stage3-formal-teachers \
  --stage2-run runs/stage2 --evidence runs/stage3-evidence \
  --output runs/stage3-formal --device cuda
```

Calibration uses 128 images and a comparison set of 384. Final weights are written to `runs/stage3-formal/superpoint.pth`.

`formal_recipe: true` in `run.json` means `--formal` used the fixed training settings and passed Stage 2 selection-record and teacher-lineage validation. Standard training with `--fixed-coco-cohort` sets it to `false`. CUDA runs can produce numerical differences under the same conditions; this flag does not guarantee bitwise-identical model or optimizer states.

## Custom images (alternative workflow)

Place images directly in `data/my-images/`. JPEG, PNG, BMP, and TIFF are supported. All images must be at least 240 px high and 320 px wide. Basenames (without extensions) must be unique and 1–128 characters from letters, digits, `_`, and `-`. Symbolic links are not supported. Use the same MagicPoint (for example, `models/magicpoint_coco_v1.pth`) for `--weights` and `--initialize` below.

Use at least two custom images to calibrate both thresholds. The first approximately 80% in filename order is used for calibration and the remainder for comparison; each split needs crop-eligible images. `--target-points` is the target number of saved points per image, and `--target-cells` is the target number of retained cells per view. Set comparison targets with `--comparison-points` and `--comparison-cells`. Calibration fails if targets cannot be met.

```bash
python scripts/generate_pseudo_labels.py --stage 3 --mode calibrate \
  --image-root data/my-images --weights runs/my-stage2/magicpoint.pth \
  --output runs/my-stage3-calibration --device cuda \
  --target-points 775 --target-cells 106

python scripts/generate_pseudo_labels.py --stage 3 --mode generate \
  --image-root data/my-images --weights runs/my-stage2/magicpoint.pth \
  --calibration runs/my-stage3-calibration --output data/my-stage3-teachers --device cuda
```

```bash
python scripts/train_superpoint.py --data-root data/my-images \
  --teachers data/my-stage3-teachers --initialize runs/my-stage2/magicpoint.pth \
  --output runs/my-stage3 --learning-rate 0.0004 --batch-size 32 \
  --seed 0 --updates 100000 --workers 8 --device cuda
```

Use the same image set and weights for calibration and generation. Reduce batch size to fit the image count. Use the bundled YAML with `--config` and adjust settings with the options above. If the update count changes, decay begins at about 70% of the total updates.

To specify thresholds directly, pass both `--threshold` and `--retain-threshold` during teacher generation instead of `--calibration`.

## Resume an interrupted run

Use a new output directory when resuming training. The resumed run's `resume_link.json` records the loaded checkpoint SHA-256, source fingerprint, update number, and relative path. If the source run has a parent link, its relative path and SHA-256 are recorded too. If a referenced location is moved or deleted, the record remains but cannot be checked at that path.

The source fingerprint identifies the specified source files. It does not guarantee that the runtime environment or every dependency is identical.

Resuming a training checkpoint as described here is separate from resuming teacher generation. To resume teacher generation, use the same source-code version as when generation began. With a different version, write teachers to a new output directory.

Resume from a checkpoint saved every 1,000 updates. Add `--stop-after 50000` to the initial run to stop at 50,000. On resume, keep the total update count and training settings; Adam, learning rate, data-loader position, and fixed COCO cohort usage are restored from the checkpoint.

```bash
python scripts/train_superpoint.py --resume runs/stage3/update-00050000.pt \
  --output runs/stage3-resumed --device cuda
```

## Additional training

After completion, additional training starts from an existing SuperPoint model with a new Adam state. This example adds 10,000 updates using the same fixed COCO training split and teachers. Teacher lineage remains tied to the generating MagicPoint; the trained SuperPoint is used as the new initialization.

```bash
python scripts/train_superpoint.py --fixed-coco-cohort --data-root data/coco/train2014 \
  --teachers data/stage3-teachers --initialize runs/stage3/superpoint.pth \
  --output runs/stage3-finetuned --updates 10000 --device cuda
```

## Smoke test (optional, small scale)

Use Stage 2 weights and a bundled photo to run two updates. For CPU, change both `--device cuda` options to `--device cpu`. On CPU, teacher inference and aggregation both use FP32.

```bash
mkdir -p data/check-images
cp examples/images/osaka_castle_02.jpg data/check-images/
python scripts/generate_pseudo_labels.py --stage 3 --mode generate \
  --image-root data/check-images --weights runs/stage2/magicpoint.pth \
  --threshold 0.023713722976582315 --retain-threshold 0.11133705079555511 \
  --output data/check-stage3-teachers --device cuda
python scripts/train_superpoint.py --data-root data/check-images \
  --teachers data/check-stage3-teachers --initialize runs/stage2/magicpoint.pth \
  --output runs/check-stage3 --batch-size 1 --updates 2 --workers 0 --device cuda
```
