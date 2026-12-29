# Stage 2 · COCO で MagicPoint を学習する

[English](stage2.md) | [日本語](stage2_ja.md)


[Stage 1](stage1_ja.md) と同じ環境のリポジトリルートで実行します。合成図形で学習した検出器を使い、変形した画像での検出結果を元の座標に戻して集約します（Homographic Adaptation）。ここでの `--cohort formal` は同梱の COCO 固定分割と Stage 1 の最終状態を使う指定です。チェックポイントの比較用データは不要です。

## COCO train2014 の取得と検査

[COCO の利用条件](https://cocodataset.org/dataset/termsofuse.htm)を確認し、対話プロンプトで同意して取得するか、取得済み画像を `data/coco/train2014/` に置いてください。`--accept-terms` は条件に同意済みの非対話環境で使えます。取得元設定の選択には `--sources PATH` を使います。

```bash
python scripts/download_data.py coco --data-root data
python scripts/setup_data.py --verify-coco data/coco/train2014
```

ダウンロードスクリプトは学習画像とアノテーションを展開します。教師点には画像のみを使います。検査では COCO train2014 の82,783枚についてファイル名と固定分割の整合を確認し、固定メタデータに含まれる78,592枚の画像ハッシュを照合します。既定の `--decode sample` はサンプル1枚をデコードし、`--decode all` はこの78,592枚すべてをデコードします。固定の画像ID、ハッシュ、分割と変換の情報はパッケージ内の `superpoint_open/recipes/cohorts/` から読み込みます。

## 教師点の校正と全量生成

校正は、HA の100観測を集約した後の検出点数が既存の目標値になるようスコア閾値を決める処理です。固定 COCO レシピでは、既定の校正集合256枚で平均203.67578125点／視点を目標にします。決定した閾値を全量教師生成に渡し、同じ前処理・推論条件で75,824枚を生成します。独自データでは目標点数を調整して校正し、生成教師の平均点数を確認してください。正式レシピの目標値や計算方法は変更しません。

教師データの生成を途中から再開する場合は、生成開始時と同じバージョンのソースコードを使用してください。異なるバージョンを使用する場合は、新しい出力先に教師データを生成してください。この制約は教師生成の途中再開に適用され、学習チェックポイントの再開とは別です。

スコアの同点を含めて閾値以上の点を採用するため、点数は目標と一致しないことがあります。校正・生成には同じ50,000更新の `.pth` と `.pt` が必要です。

```bash
python scripts/generate_pseudo_labels.py --mode calibrate --cohort formal \
  --image-root data/coco/train2014 --weights runs/stage1/magicpoint.pth \
  --parent-checkpoint runs/stage1/update-00050000.pt \
  --output runs/stage2-calibration.json --device cuda

python scripts/generate_pseudo_labels.py --mode generate --cohort formal \
  --image-root data/coco/train2014 --weights runs/stage1/magicpoint.pth \
  --parent-checkpoint runs/stage1/update-00050000.pt \
  --calibration runs/stage2-calibration.json --output data/stage2-teachers --device cuda
```

## 通常学習 · 固定 COCO 教師を使う

```bash
python scripts/train_magicpoint.py --stage 2 --cohort formal \
  --config configs/magicpoint_coco_border8.yaml --data-root data/coco/train2014 \
  --teachers data/stage2-teachers --initialize runs/stage1/magicpoint.pth \
  --output runs/stage2 --device cuda
```

[学習設定](../configs/magicpoint_coco_border8.yaml)に従い、教師生成は 100 観測、CUDA FP32、TF32 無効、channels-last、16 観測ずつのバッチ推論で行います。

前段階のモデルウェイトを引き継ぎ、Adam を新規に初期化します。学習率 0.001、バッチ 32、seed 0、FP32、DataLoader 8 ワーカーで 15,000 更新します。入力は 240 × 320 です。画像外周 8 画素の教師点を除き、空セルを含む全セルに交差エントロピー損失を適用します。学習中の検証は行いません。

`run.json` の `formal_recipe: true` は、固定 COCO 分割と教師の来歴、学習設定が Stage 2 の正式レシピの条件を満たしたことを示します。独自データで学習した場合は `false` です。CUDA では同じ条件でも実行ごとに数値差が生じることがあり、この値はモデルや optimizer の状態がビット単位で一致することを保証しません。

公開モデルに採用したのは 15,000 更新のウェイトです。通常は **`runs/stage2/magicpoint.pth` をそのまま [Stage 3](stage3_ja.md) の教師生成と初期化に使います**。厳密な再現モードを使う場合のみ、先に[チェックポイント選択](stage2_ja.md#厳密な再現とチェックポイント選択)を行い、実行ディレクトリ全体を残します。

## 厳密な再現とチェックポイント選択

通常の Stage 3 には15,000更新の最終ウェイトを使います。チェックポイントを比較し、厳密な再現モードで選択来歴を残す場合だけ、以下を実行します。選択には正式レシピで完了した Stage 2 が必要です。指標を新規に生成するには[固定評価入力一覧](stage2-inventory_ja.md)を揃えてください。対応する `runs/stage2/candidate_metrics.json` が既にある場合は、下の2番目のコマンドから実行できます。

```bash
python scripts/select_magicpoint.py --mode evaluate --run runs/stage2 \
  --image-root data/coco/train2014 --scannet-root data/scannet \
  --megadepth-root data/megadepth --inventory-root data/selection/inventory --device cuda
python scripts/select_magicpoint.py --run runs/stage2
```

選択は1,000・3,000・5,000・7,000・10,000・15,000更新の候補を比較します。100観測後の平均検出点数が200に最も近くなる閾値を校正し、独立比較集合で3 px以内の再検出率を評価します。最高値から0.5ポイント以内を残し、外周8画素の検出率、人工境界内の検出数、条件付き1 px以内の対応率、対応点RMSE、更新数の順に決定します。結果は `runs/stage2/selected/` に保存されます。厳密な Stage 3 には、選択済みウェイトに加えて元の `runs/stage2` 全体と評価入力が必要です。

## 独自データ（代替手順）

画像を `data/my-images/` に置きます。JPEG、PNG、BMP、TIFF を使用でき、サブディレクトリも読み込みます。Stage 3 でも同じ画像を使う場合は、[画像の大きさとファイル名の条件](stage3_ja.md#独自画像代替手順)に合わせて直下に配置します。

下の例は[第1段階](stage1_ja.md)の出力を使います。十分に学習した MagicPoint があれば、`--weights` と `--initialize` を、その `.pth` または[合成図形で学習したウェイト](../models/README_ja.md)に置き換えられます。

### 疑似教師点を作って学習する

```bash
IMAGES=data/my-images
INITIAL=runs/stage1/magicpoint.pth

python scripts/generate_pseudo_labels.py --mode calibrate \
  --image-root "$IMAGES" --weights "$INITIAL" \
  --output runs/my-calibration.json --target-points-per-view 100 --device cuda

python scripts/generate_pseudo_labels.py --mode generate \
  --image-root "$IMAGES" --weights "$INITIAL" \
  --calibration runs/my-calibration.json --output runs/my-teachers --device cuda

python scripts/train_magicpoint.py --stage 2 --data-root "$IMAGES" \
  --teachers runs/my-teachers --initialize "$INITIAL" \
  --output runs/my-stage2 --learning-rate 0.001 --batch-size 32 \
  --seed 0 --updates 15000 --device cuda
```

校正結果は `runs/my-calibration.json`、教師点とその一覧は `runs/my-teachers/` に保存します。校正の目標点数と画像数の積は整数にしてください。点を増やしたい場合は `--target-points-per-view` を上げ、減らしたい場合は下げて再校正します。閾値を直接指定する場合は、低くすると採用される点が増え、高くすると減ります。

校正結果の代わりにスコア閾値を直接指定する場合は、教師生成コマンドの `--calibration runs/my-calibration.json` を `--threshold 0.01` に置き換えます。`0.01` は指定方法の例で、正式レシピの推奨値ではありません。固定 COCO 分割を使う通常の学習では、上記の校正コマンドで閾値を求めてください。

校正と生成には同じウェイト、デバイスの種類、実行環境を使います。教師生成が中断した場合は同じ引数に `--resume` を追加します。完成済みの出力は保持されるため、画像や設定を変更した場合は新しい出力先を指定してください。

DataLoader のワーカー数は `--workers` で変更できます。未指定の場合は標準の8ワーカーを使います。CPU数やストレージ速度に合わせ、0（メインプロセス）や少数から試し、GPU入力待ちが減る範囲で調整してください。画像数が 32 未満ならバッチサイズを画像数以下に変更します。学習率、バッチサイズ、seed、総更新数は上の引数で調整します。追加学習では `--initialize` に学習済み MagicPoint を指定すると Adam を初期化して開始できます。

## 途中再開

```bash
python scripts/train_magicpoint.py --resume runs/stage2/update-00010000.pt \
  --output runs/stage2-resumed --device cuda
```

`--resume` は Adam と読み込み位置も復元します。初回に `--stop-after 10000` を付けるとこの時点で停止します。再開後は Stage 3 で `runs/stage2-resumed/magicpoint.pth` を使います。学習の途中再開で `--workers 8` のようにワーカー数だけを変更できます。未指定なら保存時の値を使用します。

## 追加学習

最終の `update-00015000.pt` から Adam を引き継いで延長するには、`--resume` と `--updates 20000` のような新しい総更新数を指定します。Adam を初期化する場合は独自データの学習例で、新しい出力先と `--initialize runs/stage2/magicpoint.pth` を指定します。

## 動作確認（任意・小規模）

学習済みの Stage 1 のウェイトと同梱写真を使います。次の例は 1 枚だけを校正・生成・学習に使い、入出力を確認します。

```bash
mkdir -p data/check-images
cp examples/images/osaka_castle_02.jpg data/check-images/
python scripts/generate_pseudo_labels.py --mode calibrate \
  --image-root data/check-images --weights runs/stage1/magicpoint.pth \
  --target-points-per-view 100 --output runs/check-stage2-calibration.json --device cuda
python scripts/generate_pseudo_labels.py --mode generate \
  --image-root data/check-images --weights runs/stage1/magicpoint.pth \
  --calibration runs/check-stage2-calibration.json --output data/check-stage2-teachers --device cuda
python scripts/train_magicpoint.py --stage 2 --data-root data/check-images \
  --teachers data/check-stage2-teachers --initialize runs/stage1/magicpoint.pth \
  --output runs/check-stage2 --batch-size 1 --updates 2 --workers 0 --device cuda
```


## 任意の品質確認: 実画像と境界診断

COCO train2014を使って変形前後の再検出率と画像端への反応を測れます。MagicPointとSuperPointに対応します。独自画像の診断には、JPEGまたはPNGを平坦なディレクトリに置きます。

```bash
WEIGHTS=runs/stage2/magicpoint.pth
python scripts/eval_detector.py --dataset coco --checkpoint "$WEIGHTS" \
  --dataset-root data/coco/train2014 --output runs/evaluation \
  --run-id coco_all --mode custom --device cuda
python scripts/eval_detector.py --dataset edge --checkpoint "$WEIGHTS" \
  --dataset-root data/coco/train2014 --output runs/evaluation \
  --run-id edge_all --mode custom --device cuda
python scripts/eval_detector.py --dataset boundary --condition both \
  --checkpoint "$WEIGHTS" --output runs/evaluation \
  --run-id boundary_all --mode custom --device cuda
```

`coco` の独自評価ではCOCOアノテーションは不要です。`boundary` は人工画像を生成し、画像内の境界への反応を測ります。CUDAでは `--condition Native`、`HA100`、`both` を選べます。学習に使った画像の診断は未知画像への汎化性能を示しません。

SuperPoint の固定 COCO 評価は、[評価ガイドの補助評価](evaluation_ja.md#固定-coco-で-superpoint-の検出器を評価する任意)を参照してください。
