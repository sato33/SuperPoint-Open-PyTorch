# インストールと動作環境

[English](environments.md) | [日本語](environments_ja.md)


[README](../README_ja.md)

## 動作要件

- Python 3.10 以上、PyTorch 2.9.1 以上 3 未満
- NumPy 2.0.2 以上 3 未満、`opencv-python-headless` 4.10 以上 5 未満、PyYAML 6 系
- GPU を使う場合は、選んだ PyTorch の CUDA ビルドに対応する NVIDIA ドライバ

学習には Linux と CUDA 対応の PyTorch を推奨します。CPU でも推論、マッチング、独自データでの学習、評価を実行できます。公表モデルと同じ学習条件で実行する場合は CUDA が必要です。SuperPoint の教師生成は CPU・CUDA ともに Linux を使い、ファイルロックとアトミックなディレクトリ移動に対応した出力先が必要です。CUDA での全画像教師生成には `torch.compile` に対応するツールチェーンも必要です。[SuperPoint の教師生成](stage3_ja.md)

## uv で導入する

以下は Linux での例です。リポジトリのルートで仮想環境を作ります。

```bash
uv venv --python 3.12
source .venv/bin/activate
```

用途に合うコマンドを1つ選びます。

| PyTorch の種類 | コマンド |
| --- | --- |
| CPU 専用 | `uv pip install . --torch-backend=cpu` |
| CUDA 12.6 | `uv pip install . --torch-backend=cu126` |
| CUDA 12.8 | `uv pip install . --torch-backend=cu128` |
| CUDA 13.0 | `uv pip install . --torch-backend=cu130` |
| OS とドライバによる自動選択 | `uv pip install . --torch-backend=auto` |

[uv の PyTorch インストールガイド](https://docs.astral.sh/uv/guides/integration/pytorch/)

## pip で導入する

```bash
python3 -m venv .venv
source .venv/bin/activate
```

環境に合うインデックスから PyTorch を先に入れます。以下の2例から1つ選び、続けてプロジェクトをインストールしてください。

```bash
# CUDA 12.8
python -m pip install 'torch==2.10.0' --index-url https://download.pytorch.org/whl/cu128
```

```bash
# CPU 専用
python -m pip install 'torch==2.10.0' --index-url https://download.pytorch.org/whl/cpu
```

```bash
python -m pip install .
```

CUDA 12.6 や 13.0 を使う場合は、Python・OS・ドライバに対応する wheel を選びます。ビルド済みの CUDA 版 PyTorch は CUDA ランタイムを依存パッケージとして導入します。[PyTorch の配布一覧](https://pytorch.org/get-started/previous-versions/) · [NVIDIA のドライバ互換性](https://docs.nvidia.com/deploy/cuda-compatibility/latest/why-cuda-compatibility.html)

導入した PyTorch のバージョン、CUDA ビルド、GPU の利用可否を確認します。

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

CUDA 版で最後の値が `False` の場合は、ドライバと利用できる GPU を確認してください。CPU 専用版では `None` と `False` が表示されます。

## 学習済みモデルの作成環境

| 項目 | 環境 |
| --- | --- |
| OS・GPU | Ubuntu 22.04.5 LTS、Linux x86-64、NVIDIA GeForce RTX 4090 |
| Python・PyTorch | CPython 3.10.14、PyTorch 2.10.0+cu128 |
| CUDA Runtime・cuDNN | 12.8.90、9.10.2.21 |
| NumPy・OpenCV・PyYAML | 2.2.6、4.14.0.94（headless）、6.0.3 |

固定条件での画像数と更新数は[Stage 1](stage1_ja.md)・[Stage 2](stage2_ja.md)・[Stage 3](stage3_ja.md)を参照してください。保存済みの全量データで確認した容量例を下に示します。これは利用者の環境で必要となる総容量を保証する値ではなく、データとチェックポイントの置き場所を計画するための実測値です。

| 対象 | 確認できた容量 | 内容 |
| --- | ---: | --- |
| COCO train2014 ZIP | 13.51 GB | 圧縮アーカイブ。ダウンロード時は展開画像とは別に置かれます。 |
| COCO 注釈 ZIP | 0.253 GB | 圧縮アーカイブの応答サイズ。展開後の注釈容量は実測記録がないため、別途余裕を見込みます。 |
| COCO train2014 展開後 | 13.50 GB | 82,783 枚の JPEG。安全な展開中は ZIP と同時に必要です。 |
| Stage 3 疑似教師の全量例 | 0.996 GB | 82,118 画像の生成物。使用ウェイトと設定が異なるため、現在の生成結果の容量を保証しません。 |
| Synthetic Shapes 全量 | 0.472 GB | 66,000 学習、1,320 検証、3,300 テスト画像とラベル。 |
| Stage 1 / 2 学習チェックポイント | 10.3～11.4 MB／個 | optimizer 状態を含む `.pt` の実測例。 |
| Stage 3 学習チェックポイント | 15.8 MB／個、101個で1.58 GB | optimizer 状態を含む `.pt` の実測例。更新0から100,000まで1,000更新ごとの保存を含みます。 |

容量は10進単位で丸めています。COCO の画像 ZIP と展開画像だけで約27.01 GBを同時に要します。これに注釈アーカイブと展開物、疑似教師、合成図形、保持する各チェックポイント、ログ、一時ファイルの領域を加えてください。Stage 3 の教師例は別の生成ウェイトを使った結果なので、現在の教師生成容量は実行前に余裕を見込んでください。別ファイルシステムのディレクトリを使う場合も、ダウンロードキャッシュと展開先それぞれの空き容量を確認してください。所要時間は画像サイズや点密度、GPU、ワーカー数で変わります。[教師生成の部分計測](benchmarks/comparison_ja.md#教師生成の処理時間)

## 動作を確認した組み合わせ

Ubuntu 22.04.5 LTS（x86-64）で、モデルのロードと推論、小規模な教師生成・学習・評価を CPU で確認しました。

| インストール | Python | PyTorch | NumPy |
| --- | --- | --- | --- |
| uv、CPU 専用 | 3.10.14 | 2.9.1+cpu | 2.0.2 |
| uv、既定インデックス | 3.12.16 | 2.16.0（CUDA 13.2 ビルド） | 2.5.5 |
| uv、自動選択 | 3.13.18 | 2.16.0+cu132 | 2.5.5 |
| uv、CUDA 12.6 指定 | 3.11.18 | 2.10.0+cu126 | 2.4.6 |
| uv、CUDA 12.8 指定 | 3.10.14 | 2.10.0+cu128 | 2.2.6 |
| uv、CUDA 13.0 指定 | 3.12.16 | 2.10.0+cu130 | 2.5.5 |
| venv と pip、CPU 専用 | 3.11.18 | 2.16.0+cpu | 2.4.6 |

表の CUDA ビルドはインストールと CPU 実行を確認した組み合わせです。
