# Stage 1 · Synthetic Shapes で MagicPoint を学習する

[English](stage1.md) | [日本語](stage1_ja.md)


[環境を準備](environments_ja.md)し、リポジトリのルートで実行します。公開モデルでは 9 種類の合成図形で検出器をゼロから学習しました。各段階で新しい出力先を使います。

## 通常学習の全量生成と 50,000 更新

`.pth` は推論や次段階の初期化に使うモデル重みです。`.pt` はモデルに加えて Adam、更新番号、乱数状態、データ読み込み位置を含む学習チェックポイントで、途中再開に使います。Stage 2 の正式な入力には、同じ実行で作成された最終 `.pth` と `.pt` の両方が必要です。

学習66,000枚、検証1,320枚、テスト3,300枚を生成します。

```bash
python scripts/setup_data.py --generate-shapes --output data/shapes
python scripts/setup_data.py --verify-shapes data/shapes
```

Shapes の生成は CPU プロセスで並列化できます。12 論理 CPU で測定した標準値は8ワーカーです。ワーカー数を指定する場合は、上の生成コマンドに代えて次のいずれか一方を実行します。生成後は同じ `--verify-shapes data/shapes` で検査します。

```bash
# 4 ワーカーで生成
python scripts/setup_data.py --generate-shapes --output data/shapes --workers 4

# 直列生成
python scripts/setup_data.py --generate-shapes --output data/shapes --workers 1
```

自動設定は利用可能な論理 CPU 数から1つを空け、最大8ワーカーに制限します。進捗表示は標準エラーに出力します。測定で無効にする場合は `SUPERPOINT_PROGRESS=0` を設定します。測定条件と性能結果は[Shapes生成ベンチマーク](benchmarks/shapes_generation_ja.md)を参照してください。

PNG 画像、XY 座標の NPZ、分割一覧の `manifest.json` ができます。画像縮小時の座標には[半画素補正](improvements_ja.md#2-特徴点検出)を使います。

```bash
python scripts/train_magicpoint.py \
  --config configs/magicpoint_shapes_half_pixel.yaml \
  --data-root data/shapes --output runs/stage1 --device cuda
```

[学習設定](../configs/magicpoint_shapes_half_pixel.yaml)では Xavier 一様分布で初期化し、seed 0、FP32、バッチ64、Adam（学習率0.001）で50,000更新します。DataLoader は標準で10ワーカーを使い、2バッチを先読みしてワーカーを維持します。CPU数やストレージ速度に合わせて `--workers` を指定してください。0はメインプロセスで読み込み、値を増やすと読み込み待ちが減ることがありますが、メモリ使用量も増えます。光学的な拡張の後に射影変換し、各セルを「64画素のいずれかに点がある」か「点なし」の65クラスで学習します。検証には固定順の先頭64枚、バッチサイズ50を使用します。開始時、100・300・1,000更新時、以後5,000更新ごとと終了時に検証・保存します。

[Stage 2](stage2_ja.md) には `runs/stage1/magicpoint.pth` と、同じ学習の最終チェックポイント `runs/stage1/update-00050000.pt` を渡します。

完了時は `runs/stage1/run.json` の `status` が `COMPLETED` になります。損失は `training.jsonl`、実行設定は `resolved_config.json` で確認できます。

## 通常学習の変更・初期ウェイトからの追加学習

互換の MagicPoint から始めるには学習コマンドに `--initialize models/magicpoint_synth_v1.pth` を追加し、出力先を変えます。Adam は初期化されます。`--learning-rate`、`--batch-size`、`--workers`、`--updates`、`--seed` で設定を変更できます。独自の実画像は [Stage 2 の独自データ](stage2_ja.md#独自データ代替手順)から使えます。初期値や学習条件を変えた場合もそちらに進んでください。

## 途中再開

例えば 25,000 更新で中断した場合は、保存済みの状態から残りを実行します。計画的に止める場合は初回に `--stop-after 25000` を付けます。

```bash
python scripts/train_magicpoint.py --resume runs/stage1/update-00025000.pt \
  --output runs/stage1-resumed --device cuda
```

`.pt` からモデル、Adam、データ読み込みの状態を復元します。隣の `resolved_config.json` がないときは `--data-root data/shapes` を指定します。再開後は Stage 2 の入力を両方とも再開先に変更します。更新を追加する場合は最終の `.pt` に対して `--updates 60000` のように新しい総更新数を指定します。

## 動作確認（任意・小規模）

9種類の図形を学習・検証・テスト用に各1枚、合計27枚生成し、CUDA で3回のパラメータ更新を試します。

```bash
python scripts/setup_data.py --shapes-fixture --output data/shapes-fixture
python scripts/setup_data.py --verify-shapes data/shapes-fixture
python scripts/train_magicpoint.py \
  --data-root data/shapes-fixture --output runs/check-stage1 \
  --updates 3 --batch-size 2 --workers 0 --device cuda
```


## 任意の品質確認 Synthetic Shapes

生成したテスト用3,300枚で検出精度を測れます。検証用1,320枚は `--split validation` と別の実行IDを指定します。

```bash
python scripts/eval_detector.py --dataset shapes --split test \
  --checkpoint runs/stage1/magicpoint.pth --dataset-root data/shapes \
  --output runs/evaluation --run-id shapes_test --mode formal --device cuda
```
