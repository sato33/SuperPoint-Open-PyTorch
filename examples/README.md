# Keypoint detection and matching examples

[English](README.md) | [日本語](README_ja.md)


After [installation](../README.md#installation) and [preparing weights](../models/README.md), run commands from the repository root. Both examples use a SuperPoint `.pth`; the default path is `models/superpoint-open_v1.pth`. If the file is elsewhere or you trained a model, pass `--weights`. For MagicPoint detection, see the [Python API guide](../docs/inference.md).

## Try your own images

```bash
python examples/extract_keypoints.py --image image-a.jpg --output keypoints.jpg --device cuda
python examples/match_images.py --image-a image-a.jpg --image-b image-b.jpg \
  --output matches.jpg --device cuda
```

Replace `image-a.jpg` and `image-b.jpg` with paths to your photos. Choose the device with `--device cpu` or `--device cuda`.

Images preserve aspect ratio and are reduced to a maximum long edge of 960 px by default. Up to `--max-keypoints` detections are retained per image. Matching uses L2 mutual nearest neighbors (MNN), then filters with fundamental-matrix RANSAC (threshold 1.5 px, confidence 0.999, maximum 3,000 iterations). Each image is divided into a 4 × 4 grid to select up to `--matches` displayed correspondences to reduce spatial clustering. The image and log show correspondence, inlier, and display counts. Use `--no-ransac` to show matches before RANSAC.

## Recreate the README images

```bash
for i in 01 02 03 04; do
  python examples/extract_keypoints.py --image "examples/images/osaka_castle_${i}.jpg" \
    --max-keypoints 500 --output "runs/demo/keypoints_${i}.jpg" --device cuda
done
python examples/match_images.py --pair viewpoint --output runs/demo/matches_viewpoint.jpg --device cuda
python examples/match_images.py --pair illumination --output runs/demo/matches_illumination.jpg --device cuda
```

The viewpoint pair uses photos 01 and 02; the illumination pair uses 03 and 04. Matching extracts up to 1,000 points per image and displays up to 60 matches. Existing files with the same output names are overwritten.

See each script's `--help` for all options. [License for reuse of photos and derived images](images/LICENSE.md)
