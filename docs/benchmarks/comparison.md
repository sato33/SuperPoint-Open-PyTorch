# Benchmarks and evaluation conditions

[English](comparison.md) | [日本語](comparison_ja.md)


[README](../../README.md) · [How to run evaluations](../evaluation.md) · [Aggregate CSV](metrics.csv)

These results evaluate `superpoint-open_v1.pth` and `superpoint_v6_from_tf.pth`, converted from the TensorFlow implementation by Rémi Pautrat and colleagues, in PyTorch on fixed image sets. They are not direct TensorFlow evaluations and do not use the original paper's reported conditions.

## HPatches matching

We use 580 pairs from 116 sequences (285 illumination-change and 295 viewpoint-change pairs). Images are resized and center-cropped to 480 × 640 using the TensorFlow approach. Extraction uses score threshold 0.001, NMS size 8, and up to 1,000 points, followed by L2 mutual-nearest-neighbor matching. Homography estimation uses OpenCV RANSAC, 3 px error threshold, up to 2,000 iterations, and confidence 0.995.

- **Matching precision** is the fraction of all matches judged correct. **Matching score** is the number of correct matches divided by the number of selected points on the side with fewer points. Values are averaged across pairs.
- **Homography estimation accuracy** is the fraction of pairs whose estimated homography has mean corner reprojection error within the threshold. Failed estimates remain in the denominator.

| Model and descriptor coordinates | Matching precision @ 1 / 3 / 5 px (%) | Matching score @ 1 / 3 / 5 px (%) | Homography accuracy @ 1 / 3 / 5 px (%) |
| --- | ---: | ---: | ---: |
| This model · historical descriptor coordinates | 41.91 / 70.53 / 78.96 | 28.46 / 46.64 / 51.94 | 47.41 / 82.76 / 90.52 |
| This model · cell-center-aligned coordinates | 42.08 / 71.06 / 79.50 | 28.61 / 47.01 / 52.32 | 46.72 / 84.31 / 91.55 |
| TensorFlow-derived converted weights | 40.24 / 64.63 / 72.53 | 24.31 / 37.62 / 41.85 | 48.79 / 83.10 / 89.31 |

The two rows for this model use the same points and scores and differ only in descriptor sampling coordinates. Historical coordinates match the comparison model's saved procedure. Cell-center sampling uses an 8-pixel grid starting at 3.5 px. Detector-only comparison uses different visible regions and point-selection procedures from the comparison model. The saved detector-only result for this model at 240 × 320 and NMS size 4 was 68.60% repeatability and 1.22 px localization error.

## Relative camera pose

The long image edge is resized to 640. We use score threshold 0.001, NMS size 8, up to 1,000 points, cell-center descriptor coordinates, and L2 mutual-nearest-neighbor matching. We estimate an essential matrix with RANSAC and recover pose. Pair error is the larger of rotation and translation-direction angular errors. Failed estimates are assigned infinite error and are included in the aggregate across all pairs. AUC integrates the cumulative error distribution up to each threshold.

Each dataset has 1,500 pairs. MegaDepth uses two reconstructions and COLMAP pixel-corner coordinates. ScanNet covers 100 scenes and rescales intrinsics with half-pixel coordinates for integer pixel centers.

| Model | MegaDepth AUC @ 5 / 10 / 20° (%) | ScanNet AUC @ 5 / 10 / 20° (%) | Mean matches per pair (MegaDepth / ScanNet) |
| --- | ---: | ---: | ---: |
| This model | 22.10 / 38.58 / 54.85 | 10.24 / 22.68 / 37.22 | 392.3 / 232.2 |
| TensorFlow-derived converted weights | 17.40 / 30.93 / 46.65 | 6.52 / 16.05 / 28.04 | 304.3 / 233.8 |

A separate fixed-point-count protocol treats all positive scores as NMS candidates and repeats matching and geometry with the top K points, for K = 100, 300, 500, 1,000, and 2,000. At K = 1,000, AUC at 10° was 38.23% vs. 30.82% on MegaDepth and 19.89% vs. 15.63% on ScanNet for this model and converted weights, respectively. Point selection differs from the table above, which uses threshold 0.001.

## Detector diagnostics

We measured the share of selected points within 8 px of an image edge over 191 COCO, 32 MegaDepth, and 37 ScanNet images.

| Model | Border-point fraction (%) | Border points / selected points |
| --- | ---: | ---: |
| This model | 0.849 | 2,207 / 260,000 |
| TensorFlow-derived converted weights | 10.865 | 28,248 / 260,000 |

On a fixed 256-image COCO set, repeatability at 3 px was 76.84% for a single view and 85.72% with 100-observation Homographic Adaptation (NMS size 4, K = 300). On 34 images with artificial black regions at threshold 0.001, this model detected 2 of 34 points inside the regions, compared with 10,586 of 12,098 for converted weights. These counts are from single-view Native evaluation with the black-region diagnostic.

## Inference time

Saved measurements on an RTX 4090 at 240 × 320, batch size 1, 8 warmups, and 30 timed runs. Single-image inference uses NMS size 4; image pairs use NMS size 8 for both images and include CPU matching. Timing begins after the input tensor is on the device.

| Setting | Single-image median | Image-pair median | Peak allocated GPU memory for pair |
| --- | ---: | ---: | ---: |
| FP32 · eager | 7.314 ms | 35.134 ms | 67.3 MiB |
| FP16 · compiled | 7.221 ms | 35.005 ms | 24.4 MiB |

The first single-image call with compilation took 4,580.8 ms.

## Teacher-generation time

Full-image teacher generation on 24 fixed COCO images (166 tiles) on an RTX 4090 took 14.473 s before optimization and 8.127 s after. Timing includes the first worker wait and excludes compilation and post-generation checks. Teacher-point output matched for all 24 images. In a separate per-stage measurement, NMS inside tiles decreased from 3.092 s to 0.962 s. In another measurement on the same subset, median elapsed times excluding loading and warmup were 7.517 s for the reference implementation and 7.531 s for the current implementation. The time for full generation over 82,118 images is an extrapolation from measurements on a subset.

## Scope and CSV

The [README comparison table](../../README.md#benchmarks) also includes results for the Magic Leap official model. Saved values come from one training seed and fixed image sets that include data used during development. Generalization to other data and statistical superiority have not been established. CPU/CUDA, numerical precision, and OpenCV version can change selected points or measurements.

Values in the [aggregate CSV](metrics.csv) use their saved units; for example, rates and AUC are 0–1 and localization error is in pixels. `public_historical` is this model with historical descriptor coordinates, `public_exact3p5` uses cell-center coordinates, `public` is this model's relative-pose evaluation, and `tf_converted` is the TensorFlow-derived converted model. In the `source` column, `new` identifies measurements of this model and `historical` identifies saved measurements of the TensorFlow-derived comparison model.
