# Evaluate keypoints, matching, and relative pose

[English](evaluation.md) | [日本語](evaluation_ja.md)


[README](../README.md) · [Saved results](benchmarks/comparison.md)

After [installation](../README.md#installation), run commands from the repository root. Use FP32 `.pth` weights for localization, matching, and pose evaluation. The training outputs below can be replaced with [pretrained models](../models/README.md). Matching and pose evaluation require SuperPoint, which produces descriptors. Although the argument is named `--checkpoint`, it expects `.pth` weights, not a `.pt` training-resume checkpoint.

## Choose a primary evaluation

Each evaluation runs independently; prepare only the needed data. The commands below process the full target set on CUDA. `--mode formal` uses fixed evaluation conditions; `--mode custom` uses the specified inputs. The primary evaluations are HPatches matching and relative pose on MegaDepth and ScanNet. Shapes detection, COCO repeatability, border and artificial-boundary diagnostics, performance measurements, and model comparisons are supplementary or optional. Unless limited, each evaluates the full dataset.

| Dataset | Main purpose | Fixed evaluation size |
| --- | --- | ---: |
| HPatches | Image matching and homography estimation under illumination and viewpoint changes | 116 sequences, 580 pairs |
| MegaDepth-1500 | Outdoor relative camera pose estimation | 1,500 pairs |
| ScanNet-1500 | Indoor relative camera pose estimation and depth diagnostics | 100 scenes, 1,500 pairs |
| Synthetic Shapes | Detection accuracy against known keypoints | 3,300 test images |
| COCO train2014 | Repeatability and localization error under projective transforms | 256 pairs |
| Real-image borders and artificial boundaries | Responses to image edges and transform-generated borders | 260 real images, 38 artificial-boundary conditions |

## Download or generate data

HPatches and MegaDepth can be downloaded and extracted automatically. ScanNet requires manual acquisition after applying for access.

```bash
python scripts/download_data.py hpatches --data-root data
python scripts/setup_data.py --verify-evaluation hpatches --data-root data
python scripts/download_data.py megadepth --data-root data
python scripts/setup_data.py --verify-evaluation megadepth --data-root data
```

For supplementary COCO and Shapes evaluation, reuse [COCO downloaded for Stage 2](stage2.md#download-and-verify-coco-train2014) and [Shapes generated for Stage 1](stage1.md#standard-training-generate-the-full-dataset-and-run-50000-updates). If preparing data for the first time, run only the commands for the datasets you need.

```bash
python scripts/download_data.py coco --data-root data
python scripts/setup_data.py --generate-shapes --output data/shapes
```

### Prepare ScanNet-1500

Accept the ScanNet terms of use and apply with an institutional email address; access must be approved. Use is limited to non-commercial research and education. See [ScanNet application instructions](https://github.com/ScanNet/ScanNet#scannet-data) · [terms of use](https://kaldir.vc.cit.tum.de/scannet/ScanNet_TOS.pdf).

For fixed evaluation, you can use ETH CVG's [`scannet1500.zip`](https://cvg-data.inf.ethz.ch/scannet/), referenced by the [Glue Factory evaluation implementation](https://github.com/cvg/glue-factory/blob/2d17e3b3bd7d30f0c828d4c4d3eac4ecefbf283d/gluefactory/eval/scannet1500.py#L56-L64). We found no statement on the distribution page or in the evaluation implementation granting this ZIP separate use or redistribution permission, or exempting users from ScanNet's application process. If you are unsure whether the archive is covered by your approval, ask ScanNet or ETH CVG before obtaining it.

Manually obtain the ZIP under the applicable terms and place the extracted `scannet1500/` directory at `data/scannet/`. That directory should directly contain `pairs_calibrated.txt` and the `scene…/` directories. The inspected distribution contains color images for 100 scenes referenced by 1,500 pairs, raw 640 × 480 uint16 depth PNGs, per-frame poses, and color/depth intrinsics and extrinsics. Use the distributed images as is. Extracting `.sens` files is unnecessary.

```bash
sha256sum data/scannet/pairs_calibrated.txt
python scripts/setup_data.py --verify-evaluation scannet --data-root data
```

Compare the pair list with the [fixed SHA-256](#run-the-fixed-protocol). Once verification returns `VERIFIED_FIXED`, run the fixed evaluation command below. Relative-pose AUC uses color images and intrinsics/relative transforms from the pair list. The current evaluator also checks pose and camera consistency and runs depth diagnostics, so place depth images, per-frame poses, and scene intrinsics/extrinsics as well. Stage 2 selection and fixed COCO border diagnostics separately require the [selection inventory](stage2-inventory.md).

#### Evaluate custom pairs from raw ScanNet data

Keep the fixed-evaluation extraction at `data/scannet/`. Export custom pairs from raw ScanNet to a separate root, `data/custom/scannet/`. Use the official process to obtain `.sens` files, then extract each selected scene with SensReader. Set up a separate Python 2.7 environment for the official SensReader, with Python 2.7-compatible NumPy, OpenCV (`cv2`), imageio, and PyPNG (`png`). Run this project's conversion command in its Python 3 environment and pass the Python 2.7 executable using `--python2`. Omit `--scene` to convert all scenes; repeat the option with scene IDs to convert selected scenes.

```bash
python scripts/prepare_scannet.py --sens-root /path/to/ScanNet/raw/scans \
  --reader-dir /path/to/ScanNet/SensReader/python \
  --output-root data/custom/scannet --python2 /path/to/sensreader-env/bin/python2.7
python scripts/setup_data.py --verify-evaluation scannet --data-root data/custom
```

If verification reports `EXPORTED_NO_PAIR_LIST`, place a custom list at `data/custom/scannet/pairs_calibrated.txt` and evaluate with `--mode custom`. Each line has 36 fields. List two image paths in `<scene>/color/<frame>.jpg` form within one scene, followed by the two 3×3 intrinsic matrices and the 4×4 relative transform, with each matrix written in row-major order. SensReader exports color, depth, poses, intrinsics, and extrinsics. Frames with failed tracking are counted as invalid by verification and must be excluded from evaluation pairs.

For custom pairs, use color intrinsics. Given camera-to-world frame poses `P0` and `P1`, the relative transform is `inv(P1) @ P0`. The evaluator expects matching color and depth extrinsics. No image pre-resizing is needed.

## Evaluate matching on HPatches

Obtain images and homographies as described under [data acquisition](#download-or-generate-data). Use [Stage 3 output](stage3.md) or a [pretrained SuperPoint model](../models/README.md).

```bash
python scripts/eval_hpatches.py \
  --checkpoint runs/stage3/superpoint.pth --dataset-root data/hpatches \
  --output runs/evaluation --run-id hp_trained --mode formal --device cuda \
  --profile both
```

## Evaluate relative pose on MegaDepth and ScanNet

For fixed ScanNet evaluation, use data verified as described in [Prepare ScanNet-1500](#prepare-scannet-1500). For a custom pair list, set `--mode custom`.

Prepare dataset images and camera information using the [directory layout below](#directory-layout-and-file-formats-reference). Replace `WEIGHTS` with a compatible FP32 SuperPoint checkpoint.

```bash
WEIGHTS=runs/stage3/superpoint.pth
python scripts/eval_megadepth.py --checkpoint "$WEIGHTS" --dataset-root data/megadepth \
  --output runs/evaluation --run-id mega_all --mode formal --device cuda
python scripts/eval_scannet.py --checkpoint "$WEIGHTS" --dataset-root data/scannet \
  --output runs/evaluation --run-id scan_all --mode formal --device cuda
```

For custom MegaDepth pairs, also set `--mode custom`. Both commands process every pair in the list.

## CPU or small-scale smoke check

For a smoke check, use a command such as `--mode custom --limit 1 --device cpu`. `--limit` is not supported in formal mode. This example processes the first MegaDepth pair. The same `--mode custom --limit N` options work for HPatches and ScanNet. If the fixed ScanNet ZIP is under `data/scannet/`, the first N pairs from its `pairs_calibrated.txt` are used. For custom data, set `--dataset-root data/custom/scannet`. Limited results are not comparable to full fixed-evaluation results.

```bash
python scripts/eval_megadepth.py --checkpoint runs/stage3/superpoint.pth \
  --dataset-root data/megadepth --output runs/evaluation \
  --run-id mega_cpu_smoke --mode custom --limit 1 --device cpu
```

Optional MagicPoint diagnostics (Shapes, COCO, borders, and artificial boundaries) are in the quality-check sections of the [Stage 1 guide](stage1.md#optional-quality-check-synthetic-shapes) and [Stage 2 guide](stage2.md#optional-quality-checks-real-images-and-border-diagnostics).

## Optional fixed COCO SuperPoint detector evaluation

To measure on the same fixed cohort as saved comparisons, first obtain the [image inventory and additional required images](stage2-inventory.md). The fixed evaluation requires the selection inventory plus MegaDepth and ScanNet images for border diagnostics, in addition to COCO. It measures repeatability across 256 pairs of original and transformed images and runs both the image border and artificial boundary diagnostics.

```bash
python scripts/eval_detector.py --dataset coco --checkpoint runs/stage3/superpoint.pth \
  --dataset-root data/coco/train2014 --inventory data/selection/inventory \
  --output runs/evaluation --run-id coco_fixed --mode formal --device cuda
```

## Read the outputs

Results are saved under `--output/<evaluation type>/<run-id>/`. Use a new run ID when rerunning. By default, stdout shows completion status, primary metrics, counts, elapsed time, and output path. When HPatches and pose evaluation report multiple point caps, stdout shows K=1,000; files retain metrics for every K.

Use `--json` to print the saved `summary.json` for machine processing, or `--print-manifest` to print the complete completion manifest, including validation results. Choose one of these options. Progress messages are written to stderr.

| File | Contents |
| --- | --- |
| `summary.json` | Aggregate metrics. For HPatches `--profile both`, historical descriptor-coordinate results are under `per_k` and cell-center results under `exact_3_5_per_k`. |
| `per_image_or_pair.jsonl` | Per-image or per-pair results |
| `run_manifest.json` | Run conditions and input-data information |
| `completion.json` | Record of successful completion |
| `failure.json` | Record written if execution fails |

`--workspace` sets the base directory for relative checkpoint paths and performance-test images.

For HPatches, pose, and Shapes in `--mode custom`, you can change `--threshold`, `--nms-size`, and `--top-k`. `--multi-topk` for HPatches and pose reruns matching and geometry for fixed K values (100, 300, 500, 1,000, 2,000). When evaluation is limited, the CLI does not compute confidence intervals for Multi Top-K. COCO, border, and artificial-boundary diagnostics have their own point-selection conditions.

First check completion records and sample counts. For example, `per_k` in `runs/evaluation/hpatches/hp_trained/summary.json` gives scores by point cap. Multiply rates and AUC by 100 to express them as percentages.

| Evaluation | How to read the metrics |
| --- | --- |
| HPatches | Correct correspondences within 1, 3, or 5 px divided by match count gives matching precision; divided by the detected point count on the side with fewer points gives matching score. Homography accuracy is the fraction of pairs whose mean corner error is within the threshold. Higher is better. |
| MegaDepth / ScanNet | Check `executed_pair_count` and `per_k`. Pose error is the larger of rotation and translation-direction angular errors; AUC is the normalized area under the cumulative distribution up to 5°, 10°, and 20°. Higher is better. |
| Synthetic Shapes | `precision` is the fraction of detections that are correct; `recall` is the fraction of ground-truth points detected. `macro_` values average per image. |
| COCO | `native_repeatability_by_k` and `ha100_repeatability_by_k` use the top K scores from each view. `native_repeatability_by_cm` and `ha100_repeatability_by_cm` calibrate thresholds on the validation set to approach mean counts of 100, 200, or 500 points. Check condition-specific thresholds and achieved counts under `threshold_calibration` in `summary.json`. Higher repeatability and lower correspondence localization error are better. |
| Borders / artificial boundaries | Lower border-point fraction and fewer detections in artificial regions indicate less response to boundaries. Also check total detections and repeatability. |

## Evaluation methods

| Evaluation | Main procedure |
| --- | --- |
| HPatches | TensorFlow-style resize and center crop to 480 × 640, threshold 0.001, NMS size 8, and up to 1,000 points. Historical descriptor coordinates use `--profile historical`; cell centers on an 8-pixel grid use `--profile exact`. The latter uses bilinear interpolation, zero padding, and L2 normalization before and after interpolation. `both` shares detections and scores, then performs matching and homography estimation separately for each descriptor mode. Detector-only repeatability uses 240 × 320 and NMS size 4. |
| MegaDepth / ScanNet | Resize the long edge to 640; use cell-center descriptors, NMS size 8, and up to 1,000 points to estimate an essential matrix. MegaDepth follows COLMAP pixel-corner coordinates; ScanNet uses integer pixel centers and half-pixel resizing. ScanNet depth diagnostics use raw millimeter depth and do not filter matches before pose estimation. |
| Shapes | Use half-pixel-corrected XY coordinates and find one-to-one correspondences within 3 px, prioritizing correspondence count. |
| COCO / borders / artificial boundaries | COCO compares a single view (`Native`) with 100-observation Homographic Adaptation. It calibrates thresholds to align detection counts and reports directional statistics with points visible in both views as the denominator. Border diagnostics measure points within 8 px of image edges; artificial-boundary diagnostics count detections inside specified regions after inference. |

Matching uses OpenCV brute-force L2 and bidirectional matching. Fixed HPatches homography estimation uses RANSAC at 3 px, 2,000 iterations, and confidence 0.995. Failed homography or pose estimates remain in aggregate results. See [benchmark details](benchmarks/comparison.md) for metric denominators and pose-AUC calculations.

## Compare results from different SuperPoint models (optional)

Compare `hp_trained` above with another SuperPoint evaluated under the same conditions as `hp_baseline`. Replace the `.pth` below with your baseline model. Use distinct run IDs and keep code, image order, extraction conditions, and descriptor coordinates aligned across runs.

```bash
python scripts/eval_hpatches.py --checkpoint models/superpoint-open_v1.pth \
  --dataset-root data/hpatches --output runs/evaluation --run-id hp_baseline \
  --mode formal --device cuda --profile both
python scripts/compare_evaluation_runs.py --domain hpatches \
  --runs-root runs/evaluation --baseline-run hp_baseline \
  --candidate-run hp_trained --output runs/hpatches-comparison.json
```

For three or more models, keep the baseline fixed and repeat with different candidate IDs and JSON output paths. For pose evaluation, use `--domain megadepth1500` or `--domain scannet1500` and provide the corresponding two run IDs. Compare detector evaluations from their `summary.json` files under identical conditions.

Differences are candidate minus baseline. Paired bootstrap uses seed 0 and 2,000 resamples, grouping by sequence for HPatches, pair for MegaDepth, and scene for ScanNet; it requires at least two groups.

## Run the fixed protocol

`--mode formal` fixes input order and hashes, score threshold, and other conditions, and rejects `--limit` or changed extraction settings. It records installed-package identity, so it can run without Git when the required package files are available. Compare fixed pairs, camera information, and image lists with these SHA-256 values before use. The ScanNet fixed pair list is in the [ScanNet-1500 evaluation ZIP](#prepare-scannet-1500). If fixed files are unavailable, evaluate using the formats above with `--mode custom`.

| File | SHA-256 |
| --- | --- |
| MegaDepth `pairs.txt` | `fa1491be3c6c7819db3bc1aef18283e552c98bba4ff4953919cc233a1cc1ac71` |
| MegaDepth `views.txt` | `1a8ebb4c378238ca5affbee7de6dd0f56c8b7135e3c93459a90703e34340a564` |
| ScanNet `pairs_calibrated.txt` | `90c3b1e7f9ea3d6cb21796237039d2e7da62da55198b8359a560c1b99d61da83` |

Fixed COCO evaluation requires `--device cuda`. Set `--cohorts` to the fixed metadata location and `--inventory` to the selection inventory. Put MegaDepth and ScanNet border-diagnostic images under `data/megadepth` and `data/scannet` in the workspace, or specify roots with Python's `EvaluationPaths`. `--mode custom --fixed-cohort-subset --limit N` uses the first N items from each fixed cohort. Fixed metadata and target images must be available.

[Data-source configuration](../configs/data_sources.yaml) · [Terms](../THIRD_PARTY.md)

## Performance measurement (optional)

Measure inference on one image and matching on an image pair using bundled photos:

```bash
python scripts/eval_performance.py \
  --checkpoint models/superpoint-open_v1.pth \
  --image examples/images/osaka_castle_01.jpg \
  --match-image examples/images/osaka_castle_02.jpg \
  --output runs/performance.json --device cuda --dtype float32 \
  --size 240 320 --warmup 8 --repeats 30
```

For this optional measurement, `--nms-size` defaults to 8 for single-image inference, and matching also defaults to 8. To match the saved fixed measurement conditions (single-image NMS 4 and pair NMS 8), add `--nms-size 4 --matching-nms-size 8`. `--dtype float16` is available only on CUDA. Add `--compile` in a CUDA environment to measure compiled performance.

By default, the performance CLI prints a concise set of primary timings and GPU memory and saves a completion record. Use `--json` to print the saved measurement JSON, or `--print-manifest` to print the manifest, measurement JSON, and validation results together. Without `--compile`, execution is eager. With `--compile`, the first-call time records the first forward including compilation; eager runs do not record it. In FP32/FP16 eager/compiled comparisons, the first compiled execution is recorded separately. Single-image and pair paths are warmed up separately, and peak allocated and reserved GPU memory are measured. Images are converted from BGR to grayscale, then resized to the requested dimensions using linear interpolation.

Fixed measurements use an RTX 4090, 8 warmup runs, 30 repeats, one PyTorch intra-op and inter-op thread and one OpenCV thread, NMS size 4 for a single image, and NMS size 8 for a pair. `--formal` also checks hashes for externally obtained weights and image pairs. Those inputs must be obtained separately; the bundled-photo command above is for optional custom measurements. Sizes are 240 × 320, 480 × 640, and 720 × 1280. Each condition is measured in a separate process. For custom inputs, set `--nms-size` and `--matching-nms-size` independently.

| External input for fixed measurement | SHA-256 |
| --- | --- |
| SuperPoint weights | `fe26343cc0084cfb5ed678178bbee7a46cd26d24b0bd5880e6a047cd430f2a72` |
| First image | `0c94142a89a41170c070c8ab611b4a96349edd93e65af10c5ad52d372d72319d` |
| Second image | `14203da9b499a9918d6d8e903d75f0ce41b3e887d29e54f9e929a4ad6fbe5c64` |

Timing starts once decoded tensors are on the device. Reports include inference, NMS, sparse descriptor extraction, CPU matching, first compilation, and GPU memory. Driver/GPU details and post-run power data are included when available. See [saved timing results](benchmarks/comparison.md#inference-time).

## Supplement · Try CPU or a small input set

Set `--limit` with `--mode custom`. For example, check a detector on the first bundled photo:

```bash
python scripts/eval_detector.py --dataset coco --checkpoint runs/stage3/superpoint.pth \
  --dataset-root examples/images --mode custom --device cpu --limit 1 \
  --output runs/evaluation --run-id coco_check
```

For HPatches, `--limit 2` means two pairs from one sequence. At least two sequences are needed for between-sequence comparisons. For CPU performance measurements, use `--device cpu --dtype float32`.

## Directory layout and file formats (reference)

| Data | Layout and acquisition |
| --- | --- |
| HPatches | Use full image sequences, not the patch-image distribution. Automatic acquisition extracts `hpatches-sequences-release.zip` with 116 sequences and places `1.ppm`–`6.ppm` and `H_1_2`–`H_1_6` under each sequence. [Official source](https://github.com/hpatches/hpatches-dataset) |
| MegaDepth | Requires `images/<filename>`, `views.txt` with rotation, translation, and camera information, and ordered image pairs in `pairs.txt`. Pose evaluation does not use depth maps. Automatic acquisition extracts [ETH CVG's `megadepth1500.zip`](https://cvg-data.inf.ethz.ch/megadepth/megadepth1500.zip). Original photos have individual terms. [Cornell source and terms](https://research.cs.cornell.edu/megadepth/) |
| ScanNet | The ScanNet-1500 evaluation ZIP referenced by Glue Factory includes fixed pair lists and processed data. See [Prepare ScanNet-1500](#prepare-scannet-1500) for access requests, placement, and verification. |
| COCO | Specify `train2014/` or its parent. You can reuse the image directory used for Stage 2. Custom evaluation can use any image directory. Fixed real-image evaluation additionally needs the [selection inventory](stage2-inventory.md) and MegaDepth/ScanNet images for border diagnostics. [COCO download](https://cocodataset.org/#download) · [terms](https://cocodataset.org/dataset/termsofuse.htm) |
| Shapes | Provide a synthetic-shapes `manifest.json`, PNGs, and NPZ files with XY coordinates. The independent 512-image 120 × 160 px split (`--split native120`) additionally requires its own `data/independent_eval/manifest.json` and referenced images and labels; it is not bundled. The Stage 1 `test` split can be reused. For standard evaluation, use the `test` split generated by the Shapes guide. |

Example layout (each `--dataset-root` points to the dataset directory):

```text
data/
  shapes/manifest.json
  coco/train2014/COCO_train2014_*.jpg
  selection/inventory/
    monitor_cohort.json
    monitor_image_sha256.csv
  hpatches/
    i_steps/
      1.ppm ... 6.ppm
      H_1_2 ... H_1_6
  megadepth/
    images/
    pairs.txt
    views.txt
  scannet/
    pairs_calibrated.txt
    <scene>/
      color/<frame>.jpg
      depth/<frame>.png
      pose/<frame>.txt
      intrinsic/intrinsic_color.txt
      intrinsic/intrinsic_depth.txt
      intrinsic/extrinsic_color.txt
      intrinsic/extrinsic_depth.txt
```

Extract HPatches **full image sequences** from the source and point to the directory where `i_*` and `v_*` are direct children. For custom MegaDepth inputs, each `pairs.txt` line contains two image names. Each `views.txt` line contains an image name, 9 rotation values, 3 translation values, COLMAP camera model, width, height, and model-specific parameters, separated by spaces.

HPatches and MegaDepth can be downloaded and extracted with the commands above. After fixed-data verification succeeds, place data in the expected location; reruns protect already acquired data. The sources do not publish archive SHA-256 values, so hashes in completion records are local hashes calculated from downloaded contents, not official checksums. Fixed-data verification checks the 116 HPatches sequences, 580 pairs, images and homographies, and MegaDepth's 1,500 pairs, camera information, and fixed-file hashes.

The HPatches source does not present a license guaranteeing rights to all images as a group. Review source and image-specific attribution and terms. The MegaDepth archive also includes third-party photos. Code licenses and data terms are handled separately in the [third-party license list](../THIRD_PARTY.md).
