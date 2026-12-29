# Stage 1 · Train MagicPoint on Synthetic Shapes

[English](stage1.md) | [日本語](stage1_ja.md)


[Prepare the environment](environments.md), then run the commands from the repository root. For the published model, the detector was trained from scratch on 9 types of synthetic shapes. Use a new output directory for each run.

## Standard training: generate the full dataset and run 50,000 updates

`.pth` contains model weights for inference or initialization of the next stage. `.pt` contains the model plus Adam state, update number, RNG state, and data-loader position, and is used to resume training. Stage 2's formal input requires both the final `.pth` and `.pt` produced by the same run.

Generate 66,000 training, 1,320 validation, and 3,300 test images:

```bash
python scripts/setup_data.py --generate-shapes --output data/shapes
python scripts/setup_data.py --verify-shapes data/shapes
```

Shapes generation can be parallelized across CPU processes. On the host with 12 logical CPUs used for the benchmark, the default is 8 workers. To choose a worker count, replace the generation command above with one of the alternatives below. After generation, verify the output with `--verify-shapes data/shapes` as above.

```bash
# Generate with 4 workers
python scripts/setup_data.py --generate-shapes --output data/shapes --workers 4

# Generate serially
python scripts/setup_data.py --generate-shapes --output data/shapes --workers 1
```

Automatic selection leaves one available logical CPU idle and uses at most 8 workers. Progress is written to stderr. Set `SUPERPOINT_PROGRESS=0` to disable it for timing. See the [Shapes generation benchmark](benchmarks/shapes_generation.md) for measurement conditions and results.

The output contains PNG images, NPZ files with XY coordinates, and a split manifest named `manifest.json`. Coordinates are [half-pixel corrected](improvements.md#2-keypoint-detection) when images are resized.

```bash
python scripts/train_magicpoint.py \
  --config configs/magicpoint_shapes_half_pixel.yaml \
  --data-root data/shapes --output runs/stage1 --device cuda
```

The [training configuration](../configs/magicpoint_shapes_half_pixel.yaml) uses Xavier uniform initialization, seed 0, FP32, batch size 64, and Adam at learning rate 0.001 for 50,000 updates. The DataLoader uses 10 workers by default, prefetches two batches, and keeps workers alive. Adjust `--workers` for CPU and storage capacity. 0 loads data in the main process; increasing the count can reduce input stalls but uses more memory. After photometric augmentation, a projective transform is applied. Each cell is trained as one of 65 classes: a point at one of 64 pixels, or no point. Validation uses the first 64 samples in fixed order with batch size 50. The trainer runs validation and saves checkpoints at startup, at updates 100, 300, and 1,000, then every 5,000 updates, and at completion.

Pass both `runs/stage1/magicpoint.pth` and the final checkpoint `runs/stage1/update-00050000.pt` to [Stage 2](stage2.md).

On completion, `status` in `runs/stage1/run.json` is `COMPLETED`. Check losses in `training.jsonl` and resolved run settings in `resolved_config.json`.

## Change standard training or continue from initial weights

To start from a compatible MagicPoint model, add `--initialize models/magicpoint_synth_v1.pth` and use a different output directory. Adam is initialized anew. Settings can be changed with `--learning-rate`, `--batch-size`, `--workers`, `--updates`, and `--seed`. For custom real images, follow [Stage 2 with custom data](stage2.md#custom-data-alternative-workflow); use that workflow as well if you change the initialization or training conditions.

## Resume an interrupted run

For example, to continue from an interruption at update 25,000, resume from the saved state. To stop at that point intentionally, add `--stop-after 25000` on the initial run.

```bash
python scripts/train_magicpoint.py --resume runs/stage1/update-00025000.pt \
  --output runs/stage1-resumed --device cuda
```

The `.pt` restores the model, Adam, and data-loader state. If the adjacent `resolved_config.json` is missing, specify `--data-root data/shapes`. After resuming, point both Stage 2 inputs to the resumed run. To add updates, set a new total update count such as `--updates 60000` when resuming from the final `.pt`.

## Smoke test (optional, small scale)

Generate one image of each of the nine classes for training, validation, and testing (27 total), then run three CUDA updates:

```bash
python scripts/setup_data.py --shapes-fixture --output data/shapes-fixture
python scripts/setup_data.py --verify-shapes data/shapes-fixture
python scripts/train_magicpoint.py \
  --data-root data/shapes-fixture --output runs/check-stage1 \
  --updates 3 --batch-size 2 --workers 0 --device cuda
```

## Optional quality check: Synthetic Shapes

Measure detector accuracy on the generated 3,300-image test split. For the 1,320-image validation split, use `--split validation` and a different run ID.

```bash
python scripts/eval_detector.py --dataset shapes --split test \
  --checkpoint runs/stage1/magicpoint.pth --dataset-root data/shapes \
  --output runs/evaluation --run-id shapes_test --mode formal --device cuda
```
