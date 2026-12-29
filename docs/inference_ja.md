# Python から特徴点と記述子を取り出す

[English](inference.md) | [日本語](inference_ja.md)


[インストール](../README_ja.md#インストール)後、リポジトリのルートで次の例を実行できます。`load_weights` には[学習済みモデル](../models/README_ja.md)または自分で学習した互換 `.pth` へのパスを渡します。

## SuperPoint で特徴点を抽出して照合する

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

`extract` の入力は値域 `[0, 1]` のグレースケールテンソル `[B, 1, H, W]` です。モデルと同じデバイスと浮動小数点型を使います。戻り値は画像ごとのリストです。`keypoints` は入力画像上の `(x, y)` 座標、`scores` と `descriptors` は同じ順序のスコアと記述子、`image_size` は `(幅, 高さ)` です。`pairs` の各行は両画像の特徴点インデックスです。

## MagicPoint で位置とスコアを求める

上の例と同じ `read_image` と `device` を使います。

```python
from superpoint_open.inference import detect

detector = load_weights("models/magicpoint_coco_v1.pth", device=device)
image = read_image("examples/images/osaka_castle_01.jpg", detector)
points = detect(detector, image, top_k=500)[0]
print(points.keypoints.shape, points.scores.shape)
```

## NPZ ファイルに保存する

```bash
python scripts/extract_features.py \
  --weights models/superpoint-open_v1.pth \
  --image examples/images/osaka_castle_01.jpg --output features.npz --device cuda
```

`features.npz` に `keypoints`、`scores`、`descriptors` が入ります。可視化には[サンプルガイド](../examples/README_ja.md)を参照してください。
