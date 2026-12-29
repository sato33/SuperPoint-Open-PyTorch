# Stage 3 · SuperPoint の検出器と記述子を共同学習する

[English](stage3.md) | [日本語](stage3_ja.md)


[Stage 2](stage2_ja.md) の **15,000 更新の `runs/stage2/magicpoint.pth`** を教師生成と学習の初期化に使います。[Linux と CUDA の環境](environments_ja.md)で、リポジトリのルートから実行します。通常の学習に必要な入力は COCO train2014 とこのウェイトです。

## 通常学習

### 1. 固定 COCO 画像集合を準備する

Stage 3 専用の固定メタデータから、教師生成用の適格な 82,118 枚、学習用 81,927 枚、監視用 191 枚を選びます。画像の複製や一覧の手作業は不要です。同じ `data/coco/train2014/` を校正・教師生成・学習に指定します。Stage 2 の検査も済ませます。

```bash
python scripts/setup_data.py --verify-coco data/coco/train2014 --decode sample
```

### 2. 画像全体の教師点を生成する

Stage 2 最終ウェイトから二段階で校正します。Generation 校正は全画像に保存する教師点のスコア閾値を決め、平均約775点／画像を目標にして教師の密度をそろえます。Retain 校正は学習時のクロップに残す正例セルの閾値を決め、平均約106セル／視点を目標にして学習教師の密度をそろえます。Generation 校正は固定校正集合128枚で行い、独立した比較集合384枚で確認します。保持閾値には、クロップ可能な校正用126枚（252視点）と比較用382枚（764視点）を使います。閾値の決定には校正集合だけを使い、比較結果が許容範囲を外れた場合はエラーで停止します。教師生成では240 × 320のタイルを縦176、横256 pxずつ移動し、各タイルで100観測を集約します。推論にはFP16 autocast、集約にはFP32を使い、タイル内と統合後にNMSサイズ4を適用します。

```bash
python scripts/generate_pseudo_labels.py --stage 3 --mode calibrate \
  --fixed-coco-cohorts --image-root data/coco/train2014 \
  --weights runs/stage2/magicpoint.pth \
  --output runs/stage3-calibration --device cuda

python scripts/generate_pseudo_labels.py --stage 3 --mode generate \
  --fixed-coco-cohorts --image-root data/coco/train2014 \
  --weights runs/stage2/magicpoint.pth --calibration runs/stage3-calibration \
  --output data/stage3-teachers --device cuda
```

校正結果は `runs/stage3-calibration/generation.json` と `runs/stage3-calibration/retain.json` に保存されます。生成が中断した場合は同じ引数に `--resume` を追加します。完了すると `data/stage3-teachers/manifest.json` と画像ごとの NPZ が揃います。

### 3. SuperPoint を 100,000 更新する

```bash
python scripts/train_superpoint.py --config configs/superpoint_coco_stage3.yaml \
  --fixed-coco-cohort --data-root data/coco/train2014 \
  --teachers data/stage3-teachers --initialize runs/stage2/magicpoint.pth \
  --output runs/stage3 --device cuda
```

[公開モデルの学習設定](../configs/superpoint_coco_stage3.yaml)では、共有部と検出器のウェイトを引き継ぎ、記述子ヘッドと Adam を初期化します。seed 0、FP32、8 ワーカー、1 更新あたり 32 画像ペアです。学習率は 70,000 更新まで 0.0004、残りはコサイン減衰で 0.00004 まで下げます。独立に変形した二視点で外周 8 px の教師点を除き、記述子損失の係数は 20,000 とします。[画像生成と損失の詳細](improvements_ja.md)

DataLoader の標準ワーカー数は8です。`--workers` で環境に合わせて調整し、CPU数やストレージ速度に対して値を上げすぎないようにします。学習中の検証は行いません。`runs/stage3/run.json` が `COMPLETED` になったら、`runs/stage3/superpoint.pth` を[評価](evaluation_ja.md)やマッチングに使えます。

```bash
python examples/match_images.py --weights runs/stage3/superpoint.pth \
  --image-a examples/images/osaka_castle_01.jpg --image-b examples/images/osaka_castle_02.jpg \
  --output matches.jpg --device cuda
```

校正した教師と同じ Stage 2 ウェイトを `--initialize` に渡します。Stage 3 は親ウェイトのハッシュを照合してから学習します。

## 厳密な再現（固定来歴が必要な場合）

この節を使う場合は、通常手順の校正・生成・学習コマンドの代わりに実行します。通常学習では新しく学習した Stage 2 最終モデルから固定 COCO 校正集合128枚で生成閾値・保持閾値を求め、独立した比較集合384枚で確認します。MegaDepth・ScanNetの評価画像、Stage 2選択用inventory、正式な選択記録は不要です。厳密な再現モードでは[Stage 2 のチェックポイント選択](stage2_ja.md#厳密な再現とチェックポイント選択)を行い、選択されたモデルから閾値を校正します。その後、教師点数、保持セル数、再検出率、位置誤差、タイル境界などを含む13項目の品質確認を行います。全項目を満たした場合にのみ全画像の疑似教師生成へ進みます。選択結果や評価記録は学習ごとに変わり得ます。固定入力が入手できず、対応する選択結果もない場合は通常学習を使います。`.pth` 単体や通常学習で作成した教師は厳密な再現モードでは使えません。

COCO train2014 と第2段階の実行ディレクトリを使います。まず、全画像に保存する教師点の閾値と、学習視点に投影して保持する閾値を校正します。512画像を用いた事前確認の後、条件を満たす82,118画像分の教師を生成します。うち81,927画像を学習に使用します。

```bash
python scripts/generate_pseudo_labels.py --stage 3 --mode calibrate \
  --cohort formal --image-root data/coco/train2014 \
  --stage2-run runs/stage2 --output runs/stage3-evidence/calibration --device cuda

python scripts/generate_pseudo_labels.py --stage 3 --mode pilot \
  --cohort formal --image-root data/coco/train2014 \
  --stage2-run runs/stage2 --calibration runs/stage3-evidence/calibration \
  --output runs/stage3-evidence/pilot --device cuda

python scripts/generate_pseudo_labels.py --stage 3 --mode generate \
  --cohort formal --image-root data/coco/train2014 \
  --stage2-run runs/stage2 --calibration runs/stage3-evidence/calibration \
  --pilot runs/stage3-evidence/pilot --output data/stage3-formal-teachers --device cuda

python scripts/train_superpoint.py --formal \
  --config configs/superpoint_coco_stage3.yaml \
  --data-root data/coco/train2014 --teachers data/stage3-formal-teachers \
  --stage2-run runs/stage2 --evidence runs/stage3-evidence \
  --output runs/stage3-formal --device cuda
```

校正は 128 枚と比較用 384 枚で行います。最終ウェイトは `runs/stage3-formal/superpoint.pth` です。

`run.json` の `formal_recipe: true` は、`--formal` で固定の学習設定を使い、Stage 2 の選択記録と教師生成の来歴検証を通過したことを示します。通常学習の `--fixed-coco-cohort` では `false` になります。CUDA では同じ条件でも実行ごとに数値差が生じることがあり、この値はモデルや optimizer の状態がビット単位で一致することを保証しません。

## 独自画像（代替手順）

画像は `data/my-images/` 直下に置きます。JPEG、PNG、BMP、TIFF が使えます。全画像を高さ 240 px、幅 320 px 以上とし、拡張子を除く名前は英数字・`_`・`-` の 1～128 文字で一意にします。シンボリックリンクは使えません。以下の `--weights` と `--initialize` には同じ MagicPoint（例として `models/magicpoint_coco_v1.pth`）を指定します。

両方の閾値を校正する場合は、独自画像を 2 枚以上用意します。
ファイル名順の先頭およそ 80% を校正用、残りを比較用とし、
各分割にクロップ可能な画像が必要です。`--target-points` は画像あたりの保存点数、
`--target-cells` は視点あたりの保持セル数の目標です。比較側の目標値は
`--comparison-points` と `--comparison-cells` で指定できます。
目標値を満たせない場合、校正は失敗します。

```bash
python scripts/generate_pseudo_labels.py --stage 3 --mode calibrate \
  --image-root data/my-images --weights runs/my-stage2/magicpoint.pth \
  --output runs/my-stage3-calibration --device cuda \
  --target-points 775 --target-cells 106

python scripts/generate_pseudo_labels.py --stage 3 --mode generate \
  --image-root data/my-images --weights runs/my-stage2/magicpoint.pth \
  --calibration runs/my-stage3-calibration --output data/my-stage3-teachers --device cuda
```

```bash
python scripts/train_superpoint.py --data-root data/my-images \
  --teachers data/my-stage3-teachers --initialize runs/my-stage2/magicpoint.pth \
  --output runs/my-stage3 --learning-rate 0.0004 --batch-size 32 \
  --seed 0 --updates 100000 --workers 8 --device cuda
```

校正と生成には同じ画像集合とウェイトを使います。画像数に合わせてバッチサイズを下げてください。`--config` には同梱の YAML を使い、設定は上の引数で調整します。更新数を変更すると減衰開始は総更新数の約 70% になります。

スコア閾値を直接指定する場合は、教師生成時に `--calibration` の代わりに `--threshold` と `--retain-threshold` を両方指定します。

## 途中再開

学習を再開する際は新しい出力先を指定します。再開先の `resume_link.json` は、読み込んだチェックポイントの SHA-256、ソースfingerprint、更新番号、相対パスを記録します。再開元の出力先に親リンクがある場合は、その相対パスと SHA-256 も記録します。参照先を移動・削除すると、記録は残りますが、そのパスでの照合はできません。

ソースfingerprintは指定されたソースファイル群を識別する値です。実行環境やすべての依存関係が完全に同一であることを保証しません。

ここで説明する学習チェックポイントの再開は、教師データ生成の途中再開とは別の処理です。教師データの生成を途中から再開する場合は、生成開始時と同じバージョンのソースコードを使用してください。異なるバージョンを使用する場合は、新しい出力先に教師データを生成してください。

1,000 更新ごとの保存状態から再開できます。初回に `--stop-after 50000` を付けると 50,000 更新で停止します。再開時は総更新数と学習設定を維持し、Adam、学習率、読み込み位置、固定 COCO 分割の使用有無をチェックポイントから復元します。

```bash
python scripts/train_superpoint.py --resume runs/stage3/update-00050000.pt \
  --output runs/stage3-resumed --device cuda
```

## 追加学習

完了後の追加学習は、既存の SuperPoint から Adam を初期化して始めます。次は同じ固定 COCO 学習分割と教師データで 10,000 更新を追加する例です。教師には生成元 MagicPoint の来歴が残り、追加学習の初期値には学習済み SuperPoint を指定します。

```bash
python scripts/train_superpoint.py --fixed-coco-cohort --data-root data/coco/train2014 \
  --teachers data/stage3-teachers --initialize runs/stage3/superpoint.pth \
  --output runs/stage3-finetuned --updates 10000 --device cuda
```

## 動作確認（任意・小規模）

学習済みの Stage 2 のウェイトと同梱写真を使い、2 更新だけ実行します。CPU の場合は両方の `--device cuda` を `--device cpu` に変更します。CPU では教師の推論・集約ともに FP32 です。

```bash
mkdir -p data/check-images
cp examples/images/osaka_castle_02.jpg data/check-images/
python scripts/generate_pseudo_labels.py --stage 3 --mode generate \
  --image-root data/check-images --weights runs/stage2/magicpoint.pth \
  --threshold 0.023713722976582315 --retain-threshold 0.11133705079555511 \
  --output data/check-stage3-teachers --device cuda
python scripts/train_superpoint.py --data-root data/check-images \
  --teachers data/check-stage3-teachers --initialize runs/stage2/magicpoint.pth \
  --output runs/check-stage3 --batch-size 1 --updates 2 --workers 0 --device cuda
```
