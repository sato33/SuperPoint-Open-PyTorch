# 特徴点検出とマッチングのサンプル

[English](README.md) | [日本語](README_ja.md)


[インストール](../README_ja.md#インストール)と[ウェイトの準備](../models/README_ja.md)を済ませ、リポジトリのルートで実行します。2本とも SuperPoint の `.pth` を使います。既定のパスは `models/superpoint-open_v1.pth` です。ファイルを別の場所に保存した場合や自分で学習した場合は `--weights` を指定してください。MagicPoint で検出する場合は [Python API ガイド](../docs/inference_ja.md)を参照してください。

## 独自の画像で試す

```bash
python examples/extract_keypoints.py --image image-a.jpg --output keypoints.jpg --device cuda
python examples/match_images.py --image-a image-a.jpg --image-b image-b.jpg \
  --output matches.jpg --device cuda
```

`image-a.jpg` と `image-b.jpg` は手元の写真へのパスに置き換えます。デバイスは `--device cpu` または `--device cuda` で指定できます。

画像は縦横比を保ち、長辺を既定の960 px以下に縮小します。検出点は画像ごとに `--max-keypoints` で指定した上限まで残します。マッチングでは記述子を L2 相互最近傍（MNN）で照合し、基礎行列の RANSAC（閾値1.5 px、信頼度0.999、最大3,000回）で絞り込みます。両画像を4×4の領域に分け、表示する対応が偏らないように `--matches` の上限まで選びます。画像とログには対応数、インライア数、表示数が出ます。RANSAC 前の対応を表示するには `--no-ransac` を指定します。

## README の掲載画像を作る

```bash
for i in 01 02 03 04; do
  python examples/extract_keypoints.py --image "examples/images/osaka_castle_${i}.jpg" \
    --max-keypoints 500 --output "runs/demo/keypoints_${i}.jpg" --device cuda
done
python examples/match_images.py --pair viewpoint --output runs/demo/matches_viewpoint.jpg --device cuda
python examples/match_images.py --pair illumination --output runs/demo/matches_illumination.jpg --device cuda
```

視点変化は写真01と02、照明変化は写真03と04の組です。マッチングでは各画像から最大1,000点を抽出し、最大60組を表示します。出力先に同名の画像がある場合は上書きされます。

全オプションは各スクリプトの `--help` で確認できます。[写真と加工画像を再利用する場合のライセンス](images/LICENSE.md)
