# Extract keypoints and descriptors from Python

[English](inference.md) | [日本語](inference_ja.md)


After [installation](../README.md#installation), run these examples from the repository root. Pass `load_weights` a path to a [pretrained model](../models/README.md) or a compatible `.pth` file that you trained.

## Extract and match features with SuperPoint

```python
import cv2
import torch

from superpoint_open import load_weights
from superpoint_open.inference import extract
from superpoint_open.matching import mutual_nearest_matches

device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_weights("models/superpoint-open_v1.pth", device=device)

def read_image(path, model):
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(path)
    parameter = next(model.parameters())
    return torch.from_numpy(gray).to(parameter)[None, None] / 255.0

image_a = read_image("examples/images/osaka_castle_01.jpg", model)
image_b = read_image("examples/images/osaka_castle_02.jpg", model)
a = extract(model, image_a, top_k=500)[0]
b = extract(model, image_b, top_k=500)[0]
pairs, distances = mutual_nearest_matches(
    a.descriptors.cpu().numpy(), b.descriptors.cpu().numpy()
)
print(a.keypoints.shape, a.scores.shape, a.descriptors.shape)
print(len(pairs), "matches")
```

`extract` takes a grayscale tensor `[B, 1, H, W]` with values in `[0, 1]`, using the same device and floating-point type as the model. It returns a list, one item per image. `keypoints` are `(x, y)` coordinates in the input image; `scores` and `descriptors` have the same order, and `image_size` is `(width, height)`. Each row of `pairs` contains feature indices from the two images.

## Get positions and scores with MagicPoint

Use the same `read_image` and `device` definitions as above.

```python
from superpoint_open.inference import detect

detector = load_weights("models/magicpoint_coco_v1.pth", device=device)
image = read_image("examples/images/osaka_castle_01.jpg", detector)
points = detect(detector, image, top_k=500)[0]
print(points.keypoints.shape, points.scores.shape)
```

## Save features to an NPZ file

```bash
python scripts/extract_features.py \
  --weights models/superpoint-open_v1.pth \
  --image examples/images/osaka_castle_01.jpg --output features.npz --device cuda
```

`features.npz` contains `keypoints`, `scores`, and `descriptors`. For visualization, see the [examples guide](../examples/README.md).
