[English](README.md) | [日本語](README_ja.md)

# SuperPoint-Open-PyTorch

[インストール](#インストール) · [クイックスタート](#クイックスタート) · [ベンチマーク](#ベンチマーク) · [学習](#学習) · [評価](docs/evaluation_ja.md)

[Rémi Pautrat 氏と Paul-Edouard Sarlin 氏による TensorFlow 版 SuperPoint](https://github.com/rpautrat/SuperPoint) を PyTorch に移植し、画像マッチングの精度を高めるために学習方法を改良しました。合成図形から検出器を育てる最初の段階から、実画像で特徴点と記述子を同時に学習する最終段階まで、PyTorch で実行できます。

学習画像のペアの作り方、特徴点の正解座標、検出器と記述子の損失のバランスを見直しました。今回の評価条件では、本プロジェクトで学習したモデルは、HPatches のマッチ精度とマッチングスコア、MegaDepth と ScanNet の相対カメラ姿勢推定 AUC で、TensorFlow 版由来のモデルと Magic Leap 公式モデルの両方を上回りました。

## 実画像でのデモ

学習済みモデル `superpoint-open_v1.pth` を使い、同梱の大阪城写真4枚に検出スコア上位500点を重ねました。

### 特徴点検出（各画像500点）

<table>
<tbody>
<tr>
<td><img src="docs/images/demo/keypoints_01.jpg" alt="視点変化・写真1の特徴点検出" width="480"><br>視点変化・写真1</td>
<td><img src="docs/images/demo/keypoints_02.jpg" alt="視点変化・写真2の特徴点検出" width="480"><br>視点変化・写真2</td>
</tr>
<tr>
<td><img src="docs/images/demo/keypoints_03.jpg" alt="照明変化・写真1の特徴点検出" width="480"><br>照明変化・写真1</td>
<td><img src="docs/images/demo/keypoints_04.jpg" alt="照明変化・写真2の特徴点検出" width="480"><br>照明変化・写真2</td>
</tr>
</tbody>
</table>

### 視点変化に対するマッチング

![視点の異なる大阪城の写真の特徴点マッチング](docs/images/demo/matching_viewpoint.jpg)

### 照明変化に対するマッチング

![照明の異なる大阪城の写真の特徴点マッチング](docs/images/demo/matching_illumination.jpg)

色付きの線は、記述子の L2 相互最近傍マッチング（MNN）で得た対応のうち、基礎行列の RANSAC で残った最大60組です。写真は撮影条件の異なる作例です。[デモの実行条件](examples/README_ja.md) · [写真とデモ画像のライセンス](examples/images/LICENSE.md)

## 主な改良点

以下の数値は各改良を検討した比較実験の結果です。最終モデルの性能は次のベンチマークをご覧ください。

- **片方だけ変形していた学習画像を、両方とも独立に変形。** TensorFlow 版では元画像と、それを射影変換した画像を組み合わせます。本実装では [Glue Factory](https://github.com/cvg/glue-factory) の手法を取り入れ、同じ切り抜きから異なる二つの射影変換で画像ペアを作ります。同じ初期モデルからそれぞれ 5 万回更新した比較では、HPatches の視点変化ペアでマッチ精度（3 px）が 56.14% から 62.17% に向上しました。
- **合成図形の角と正解座標のずれを補正。** 画像を縮小する際、座標に倍率を掛けるだけでは、図形の角と教師点の位置がずれます。画像と同じ画素中心の規約で座標を変換すると、合成図形 512 枚での MagicPoint の検出精度（AP @ 1 px）が 78.84% から 92.48% に向上しました。
- **記述子の学習を重視。** 検出器の損失に対する記述子損失の重みを 10,000 から 20,000 に変更しました。開発時の比較実験では、ScanNet の相対姿勢推定 AUC @ 20° が 36.27% から 38.39% に向上しました。
- **画像端や変形で生じる境界への対策。** 二つの画像を変形する前に同じ量だけ平行移動し、視点間の対応を保ったまま、画像の外側が写り込む例を作ります。また、実画像での学習では画像端から 8 画素未満の教師点を除き、外周を背景として学習させます。推論時に外周の特徴点を一律に削除する処理はありません。

画像サイズに応じた切り抜き、縮小時のアンチエイリアシング、画像全体からの教師点の生成、記述子の座標補正についても、[改良点と比較実験](docs/improvements_ja.md)で解説しています。

## ベンチマーク

各画像から最大1,000点を抽出し、L2 相互最近傍で照合しました。比較には TensorFlow 版から PyTorch に変換した `superpoint_v6_from_tf.pth` と、Magic Leap の `superpoint_v1.pth` を使用しました。HPatches では比較対象に合わせて従来の記述子サンプリング座標を使用しています。

表は保存済みの測定結果です。単位は % で、太字は各閾値での最高値です。[評価条件と詳細](docs/benchmarks/comparison_ja.md)

### HPatches での画像マッチング

照明や視点の異なる 580 ペアで評価しました。マッチ精度は対応付けた点のうち正しい割合、マッチングスコアは特徴点数が少ない側の検出点に対する正しい対応の割合です。

| 指標 | 本モデル | TensorFlow 版由来 | Magic Leap 公式 |
|---|---:|---:|---:|
| マッチ精度 @ 1 / 3 / 5 px | **41.91 / 70.53 / 78.96** | 40.24 / 64.63 / 72.53 | 37.75 / 67.71 / 75.59 |
| マッチングスコア @ 1 / 3 / 5 px | **28.46 / 46.64 / 51.94** | 24.31 / 37.62 / 41.85 | 25.11 / 43.68 / 48.41 |
| ホモグラフィ推定精度 @ 1 / 3 / 5 px | 47.41 / 82.76 / **90.52** | **48.79 / 83.10** / 89.31 | 42.76 / 81.72 / **90.52** |

### 相対カメラ姿勢の推定

対応点から 2 枚の写真を撮影したカメラ間の回転と移動方向を推定し、屋外と屋内で各 1,500 ペアを評価しました。

| データセット | 本モデル | TensorFlow 版由来 | Magic Leap 公式 |
|---|---:|---:|---:|
| MegaDepth（屋外）AUC @ 5 / 10 / 20° | **22.10 / 38.58 / 54.85** | 17.40 / 30.93 / 46.65 | 19.58 / 34.94 / 50.53 |
| ScanNet（屋内）AUC @ 5 / 10 / 20° | **10.24 / 22.68 / 37.22** | 6.52 / 16.05 / 28.04 | 9.35 / 21.15 / 36.10 |

## インストール

Python 3.10 以上を使います。取得したリポジトリのルートで、次のいずれかの方法でインストールします。以下は Linux の例です。

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install . --torch-backend=auto
python -c "import torch; print(torch.version.cuda, torch.cuda.is_available())"
```

NVIDIA GPU で実行する場合は、最後に CUDA のバージョンと `True` が表示されることを確認します。ビルドを指定する場合は上のインストール行を次の表から選びます。

| 環境 | インストール |
| --- | --- |
| 自動選択 | `uv pip install . --torch-backend=auto` |
| CUDA 12.6 | `uv pip install . --torch-backend=cu126` |
| CUDA 12.8 | `uv pip install . --torch-backend=cu128` |
| CUDA 13.0 | `uv pip install . --torch-backend=cu130` |
| CPU 専用 | `uv pip install . --torch-backend=cpu` |

[pip での導入・動作要件・学習環境](docs/environments_ja.md)

## 学習済みモデル

本プロジェクトで学習したウェイトは、[GitHub Releases (v0.1.0)](https://github.com/sato33/SuperPoint-Open-PyTorch/releases/tag/v0.1.0) から MIT ライセンスでダウンロードできます。取得したファイルを検証し、ウェイトの名前を変えずに `models/` に保存してください。[検証手順とファイル形式](models/README_ja.md)

| ファイル名 | 用途 | サイズ（バイト） |
| --- | --- | ---: |
| [`magicpoint_synth_v1.pth`](https://github.com/sato33/SuperPoint-Open-PyTorch/releases/download/v0.1.0/magicpoint_synth_v1.pth) | 合成図形の特徴点検出、Stage 2 の教師生成と初期化 | 3,799,569 |
| [`magicpoint_coco_v1.pth`](https://github.com/sato33/SuperPoint-Open-PyTorch/releases/download/v0.1.0/magicpoint_coco_v1.pth) | 実画像の特徴点検出、Stage 3 の教師生成と初期化 | 3,799,569 |
| [`superpoint-open_v1.pth`](https://github.com/sato33/SuperPoint-Open-PyTorch/releases/download/v0.1.0/superpoint-open_v1.pth) | 特徴点と記述子の抽出、画像マッチング | 5,256,039 |

## クイックスタート

同梱の写真と `models/superpoint-open_v1.pth` を使います。自分で学習した場合は両方のコマンドに `--weights runs/stage3/superpoint.pth` を追加してください。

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

CPU で実行する場合は `--device cuda` を `--device cpu` に変更します。独自の画像やウェイトの指定、掲載画像の再現手順は[サンプルガイド](examples/README_ja.md)、プログラムへの組み込みは[Python API ガイド](docs/inference_ja.md)を参照してください。

## 学習

Linux と CUDA を使い、Synthetic Shapes と COCO train2014 で順に学習します。

| 手順 | 更新数 | 次に使う出力 |
| --- | ---: | --- |
| [Stage 1 · Synthetic Shapes で MagicPoint を学習](docs/stage1_ja.md) | 50,000 | `runs/stage1/magicpoint.pth` と `runs/stage1/update-00050000.pt` |
| [Stage 2 · COCO の取得、教師生成と MagicPoint の学習](docs/stage2_ja.md) | 15,000 | `runs/stage2/magicpoint.pth` |
| [Stage 3 · 全画像の教師生成と SuperPoint の学習](docs/stage3_ja.md) | 100,000 | `runs/stage3/superpoint.pth` |

通常は Stage 2 の最終ウェイトから Stage 3 に進みます。チェックポイントの比較と選択は[Stage 2 ガイド](docs/stage2_ja.md#厳密な再現とチェックポイント選択)、SuperPoint の評価は[評価ガイド](docs/evaluation_ja.md)を参照してください。

## ライセンスと謝辞

プロジェクトの作者は sato33 です。[GitHubリポジトリ](https://github.com/sato33/SuperPoint-Open-PyTorch)

本プロジェクト独自のコードは [MIT ライセンス](LICENSE) で公開し、独自に学習したウェイトは [ウェイト用 MIT ライセンス](models/LICENSE) で配布しています。TensorFlow 版からの移植部分は上流の MIT 表示を保持し、Glue Factory からの移植部分には Apache License 2.0 が適用されます。同梱する COCO 由来のメタデータには CC BY 4.0 の条件を維持します。COCO の元画像と、作例の写真・デモ画像にはそれぞれ別の利用条件があります。[第三者への帰属と利用条件](THIRD_PARTY.md) · [写真とデモ画像のライセンス](examples/images/LICENSE.md)

[SuperPoint 原論文](https://arxiv.org/abs/1712.07629)の著者の皆さん、TensorFlow 版を公開してくださった Rémi Pautrat 氏と Paul-Edouard Sarlin 氏、ホモグラフィ生成の実装を公開してくださった Glue Factory の開発者の皆さんに感謝します。
