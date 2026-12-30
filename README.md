[English](README.md) | [日本語](README_ja.md)

# SuperPoint-Open-PyTorch

[Installation](#installation) · [Quick start](#quick-start) · [Benchmarks](#benchmarks) · [Training](#training) · [Evaluation](docs/evaluation.md)

This project ports the TensorFlow implementation of SuperPoint by [Rémi Pautrat and Paul-Edouard Sarlin](https://github.com/rpautrat/SuperPoint) to PyTorch and improves its training approach for image matching. The full pipeline runs in PyTorch, from learning a detector on synthetic shapes to jointly training keypoints and descriptors on real images.

We revised training-pair generation, keypoint ground truth, and the balance between detector and descriptor losses. Under the evaluation conditions reported here, our trained model outperformed both the TensorFlow-derived model and the Magic Leap official model on HPatches matching precision and matching score, and on relative-pose AUC for MegaDepth and ScanNet.

## Real-image demo

The four included photos of Osaka Castle show the 500 highest-scoring keypoints in each image, detected with `superpoint-open_v1.pth`.

### Keypoint detection (500 per image)

<table><tbody>
<tr><td><img src="docs/images/demo/keypoints_01.jpg" alt="Keypoints under viewpoint change, photo 1" width="480"><br>Viewpoint change · photo 1</td><td><img src="docs/images/demo/keypoints_02.jpg" alt="Keypoints under viewpoint change, photo 2" width="480"><br>Viewpoint change · photo 2</td></tr>
<tr><td><img src="docs/images/demo/keypoints_03.jpg" alt="Keypoints under illumination change, photo 1" width="480"><br>Illumination change · photo 1</td><td><img src="docs/images/demo/keypoints_04.jpg" alt="Keypoints under illumination change, photo 2" width="480"><br>Illumination change · photo 2</td></tr>
</tbody></table>

### Matching under viewpoint change

![Feature matches between Osaka Castle photos with different viewpoints](docs/images/demo/matching_viewpoint.jpg)

### Matching under illumination change

![Feature matches between Osaka Castle photos with different illumination](docs/images/demo/matching_illumination.jpg)

Colored lines show up to 60 correspondences retained by fundamental-matrix RANSAC from descriptor L2 mutual-nearest-neighbor (MNN) matches. The photos were taken under different conditions. [How to reproduce the demo](examples/README.md) · [Photo and demo-image licenses](examples/images/LICENSE.md)

## Main improvements

These values come from comparison experiments used to study each change. See the benchmark below for final-model performance.

- **Independently transform both training images.** The TensorFlow implementation pairs an image with its projective transform. This implementation adopts the approach of [Glue Factory](https://github.com/cvg/glue-factory), making a pair from the same crop using two different projective transforms. With the same initialization and 50,000 updates for each comparison, HPatches viewpoint-pair matching precision at 3 px increased from 56.14% to 62.17%.
- **Correct the offset between synthetic corners and their target coordinates.** Scaling coordinates alone when reducing image size misaligns shape corners and target points. Transforming coordinates using the same pixel-center convention as the image increased MagicPoint detection AP at 1 px on 512 synthetic shapes from 78.84% to 92.48%.
- **Give descriptor learning more weight.** The descriptor-loss weight relative to detector loss changed from 10,000 to 20,000. A development comparison increased ScanNet relative-pose AUC at 20° from 36.27% to 38.39%.
- **Address borders caused by image edges and transforms.** Before transforming two images, the same translation is applied to both. This preserves cross-view correspondences while creating examples with outside-image regions. Real-image training also excludes teacher points less than 8 pixels from the image edge and trains the outer border as background. Inference does not indiscriminately remove border keypoints.

Image-size-aware cropping, antialiasing during resizing, teacher generation over full images, and descriptor-coordinate correction are described in [Improvements and comparisons](docs/improvements.md).

## Benchmarks

Up to 1,000 points are extracted per image and matched with L2 mutual nearest neighbors. Comparison models are `superpoint_v6_from_tf.pth`, converted from TensorFlow to PyTorch, and Magic Leap's `superpoint_v1.pth`. HPatches uses the historical descriptor sampling coordinates to match the comparison setup.

The tables show saved measurements in percent; bold indicates the best value at each threshold. See [evaluation conditions and details](docs/benchmarks/comparison.md).

### Image matching on HPatches

We evaluate 580 pairs with illumination or viewpoint changes. Matching precision is the fraction of matches that are correct; matching score is the fraction of detected points on the side with fewer points that have a correct match.

| Metric | This model | TensorFlow-derived | Magic Leap official |
|---|---:|---:|---:|
| Matching precision @ 1 / 3 / 5 px | **41.91 / 70.53 / 78.96** | 40.24 / 64.63 / 72.53 | 37.75 / 67.71 / 75.59 |
| Matching score @ 1 / 3 / 5 px | **28.46 / 46.64 / 51.94** | 24.31 / 37.62 / 41.85 | 25.11 / 43.68 / 48.41 |
| Homography estimation accuracy @ 1 / 3 / 5 px | 47.41 / 82.76 / **90.52** | **48.79 / 83.10** / 89.31 | 42.76 / 81.72 / **90.52** |

### Relative camera pose estimation

We use point correspondences between two photos to estimate the relative rotation and direction of translation between the cameras. We evaluate 1,500 pairs each for outdoor and indoor scenes.

| Dataset | This model | TensorFlow-derived | Magic Leap official |
|---|---:|---:|---:|
| MegaDepth (outdoor) AUC @ 5 / 10 / 20° | **22.10 / 38.58 / 54.85** | 17.40 / 30.93 / 46.65 | 19.58 / 34.94 / 50.53 |
| ScanNet (indoor) AUC @ 5 / 10 / 20° | **10.24 / 22.68 / 37.22** | 6.52 / 16.05 / 28.04 | 9.35 / 21.15 / 36.10 |

## Installation

Use Python 3.10 or later. From the repository root, install with one of the following Linux examples:

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install . --torch-backend=auto
python -c "import torch; print(torch.version.cuda, torch.cuda.is_available())"
```

For an NVIDIA GPU, confirm that the final command prints a CUDA version and `True`. To select a build explicitly, choose one installation command:

| Environment | Install command |
| --- | --- |
| Automatic selection | `uv pip install . --torch-backend=auto` |
| CUDA 12.6 | `uv pip install . --torch-backend=cu126` |
| CUDA 12.8 | `uv pip install . --torch-backend=cu128` |
| CUDA 13.0 | `uv pip install . --torch-backend=cu130` |
| CPU only | `uv pip install . --torch-backend=cpu` |

[Installation with pip, requirements, and training environment](docs/environments.md)

## Pretrained models

The weights trained by this project are available under the MIT license from [GitHub Releases (v0.1.0)](https://github.com/sato33/SuperPoint-Open-PyTorch/releases/tag/v0.1.0). Verify the files and save the weights in `models/` without renaming them. See the [model guide for verification and file formats](models/README.md).

| Filename | Purpose | Size (bytes) |
| --- | --- | ---: |
| [`magicpoint_synth_v1.pth`](https://github.com/sato33/SuperPoint-Open-PyTorch/releases/download/v0.1.0/magicpoint_synth_v1.pth) | Synthetic-shape detector; Stage 2 teacher generation and initialization | 3,799,569 |
| [`magicpoint_coco_v1.pth`](https://github.com/sato33/SuperPoint-Open-PyTorch/releases/download/v0.1.0/magicpoint_coco_v1.pth) | Real-image detector; Stage 3 teacher generation and initialization | 3,799,569 |
| [`superpoint-open_v1.pth`](https://github.com/sato33/SuperPoint-Open-PyTorch/releases/download/v0.1.0/superpoint-open_v1.pth) | Keypoint and descriptor extraction; image matching | 5,256,039 |

## Quick start

Use the bundled photos and `models/superpoint-open_v1.pth`. If you trained your own model, add `--weights runs/stage3/superpoint.pth` to both commands.

```bash
python examples/extract_keypoints.py \
    --image examples/images/osaka_castle_01.jpg \
    --max-keypoints 500 \
    --output keypoints.jpg \
    --device cuda
```

```bash
python examples/match_images.py \
    --image-a examples/images/osaka_castle_01.jpg \
    --image-b examples/images/osaka_castle_02.jpg \
    --matches 60 \
    --output matches.jpg \
    --device cuda
```

For CPU, replace `--device cuda` with `--device cpu`. See the [examples guide](examples/README.md) for custom images and weights or reproducing the demo, and the [Python API guide](docs/inference.md) for integration.

## Training

Train in sequence on Synthetic Shapes and COCO train2014 using Linux and CUDA.

| Stage | Updates | Output used by next stage |
| --- | ---: | --- |
| [Stage 1 · Train MagicPoint on Synthetic Shapes](docs/stage1.md) | 50,000 | `runs/stage1/magicpoint.pth` and `runs/stage1/update-00050000.pt` |
| [Stage 2 · COCO download, teacher generation, and MagicPoint training](docs/stage2.md) | 15,000 | `runs/stage2/magicpoint.pth` |
| [Stage 3 · Generate teachers for all images and train SuperPoint](docs/stage3.md) | 100,000 | `runs/stage3/superpoint.pth` |

Usually, proceed from the final Stage 2 weights to Stage 3. See the [Stage 2 guide](docs/stage2.md#strict-reproduction-and-checkpoint-selection) for checkpoint comparison and selection, and the [evaluation guide](docs/evaluation.md) for SuperPoint evaluation.

## License and acknowledgments

Project author: sato33. [GitHub repository](https://github.com/sato33/SuperPoint-Open-PyTorch)

The project's own code is under the [MIT License](LICENSE), and its own trained weights are distributed under the [MIT license for weights](models/LICENSE). Code ported from the TensorFlow implementation retains its upstream MIT notice. Code ported from Glue Factory is under Apache License 2.0. The bundled COCO metadata retains the CC BY 4.0 conditions for the COCO-derived portions. The original COCO images have separate terms, as do the photos and demo images. See [third-party attributions and terms](THIRD_PARTY.md) and the [photo and demo-image licenses](examples/images/LICENSE.md).

We thank the authors of the [SuperPoint paper](https://arxiv.org/abs/1712.07629), Rémi Pautrat and Paul-Edouard Sarlin for publishing the TensorFlow implementation, and Glue Factory contributors for publishing homography-generation code.
