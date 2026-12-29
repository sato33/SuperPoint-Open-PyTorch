# 特徴点・マッチング・相対姿勢の評価

[English](evaluation.md) | [日本語](evaluation_ja.md)


[README](../README_ja.md) · [保存済み結果](benchmarks/comparison_ja.md)

[インストール](../README_ja.md#インストール)後に、リポジトリのルートから実行します。位置・マッチング・姿勢の評価には FP32 の `.pth` を用意します。以下の学習出力は[学習済みモデル](../models/README_ja.md)に置き換えられます。マッチングと姿勢の評価には記述子を出力する SuperPoint が必要です。引数名は `--checkpoint` ですが、学習再開用の `.pt` とは形式が異なります。

## 主要評価を選ぶ

各評価は独立して実行できます。必要なデータだけを準備してください。以下では CUDA で対象全件を処理します。`--mode formal` は固定の評価条件、`--mode custom` は指定した入力を使います。主要評価は HPatches マッチングと MegaDepth・ScanNet 相対姿勢です。Shapes 検出、COCO再検出、外周・人工境界診断、性能測定、モデル比較は補助または任意評価です。どちらも件数を制限しなければ全量評価です。

| データ | 主な目的 | 固定評価の規模 |
| --- | --- | ---: |
| HPatches | 照明・視点変化に対する画像マッチングとホモグラフィ推定 | 116 系列、580 ペア |
| MegaDepth-1500 | 屋外での相対カメラ姿勢推定 | 1,500 ペア |
| ScanNet-1500 | 屋内での相対カメラ姿勢推定と深度による診断 | 100 シーン、1,500 ペア |
| Synthetic Shapes | 既知の特徴点に対する検出精度 | テスト 3,300 枚 |
| COCO train2014 | 射影変換に対する再検出率と位置誤差 | 256 ペア |
| 実画像の外周・人工境界 | 画像端や変形で生じる境界への反応 | 実画像 260 枚、人工境界 38 条件 |

## データを取得または生成する

データ取得・展開コマンドは次のとおりです。HPatches と MegaDepth は自動取得・展開できます。ScanNet は申請後に手動取得します。

```bash
python scripts/download_data.py hpatches --data-root data
python scripts/setup_data.py --verify-evaluation hpatches --data-root data
python scripts/download_data.py megadepth --data-root data
python scripts/setup_data.py --verify-evaluation megadepth --data-root data
```

COCO と Shapes の補助評価には、[Stage 2 で取得した COCO](stage2_ja.md#coco-train2014-の取得と検査)と [Stage 1 で生成した Shapes](stage1_ja.md#通常学習の全量生成と-50000-更新)を再利用できます。初めて準備する場合は、必要なデータのコマンドだけを実行してください。

```bash
python scripts/download_data.py coco --data-root data
python scripts/setup_data.py --generate-shapes --output data/shapes
```

### ScanNet-1500 の準備

ScanNet の利用規約に同意し、所属機関のメールアドレスで申請して承認を受けてください。利用は非商用の研究・教育目的に限られます。[ScanNet の申請手順](https://github.com/ScanNet/ScanNet#scannet-data) · [利用規約](https://kaldir.vc.cit.tum.de/scannet/ScanNet_TOS.pdf)

固定評価には、[Glue Factory の評価実装](https://github.com/cvg/glue-factory/blob/2d17e3b3bd7d30f0c828d4c4d3eac4ecefbf283d/gluefactory/eval/scannet1500.py#L56-L64)が参照する [ETH CVG の `scannet1500.zip`](https://cvg-data.inf.ethz.ch/scannet/) を使えます。配布ページと評価実装には、この ZIP 独自の利用・再配布許諾や ScanNet の申請を免除する記載は確認できていません。アーカイブの利用範囲が承認内容に含まれるか不明な場合は、取得前に ScanNet または ETH CVG に確認してください。

利用条件に沿って ZIP を手動で入手し、展開後の `scannet1500/` を `data/scannet/` に配置します。`pairs_calibrated.txt` と `scene…/` が同じ階層に並ぶ構成です。確認した配布物には、1,500 ペアが参照する100シーンのカラー画像、未加工の 640 × 480 の uint16 深度 PNG、フレームごとの姿勢、カラーと深度の内部・外部行列が揃っています。ZIP に含まれる画像をそのまま使用してください。`.sens` の展開は不要です。

```bash
sha256sum data/scannet/pairs_calibrated.txt
python scripts/setup_data.py --verify-evaluation scannet --data-root data
```

ペア一覧を[固定 SHA-256](#固定プロトコルでの実行)と照合し、検査が `VERIFIED_FIXED` を返したら、下の固定評価コマンドを実行できます。相対姿勢の AUC はカラー画像とペア一覧の内部行列・相対変換を使用します。現行評価器は姿勢やカメラ情報の整合性も検査し、深度診断を同時に実行するため、深度画像とフレーム姿勢、シーンの内部・外部行列も配置してください。Stage 2 選択や固定 COCO の外周診断には別途[選択用の入力一覧](stage2-inventory_ja.md)が必要です。

#### 生の ScanNet データから独自ペアを評価する場合

固定評価 ZIP の展開先 `data/scannet/` はそのまま残し、生の ScanNet データから独自ペアを作る場合は別ルート `data/custom/scannet/` に出力します。公式手順で取得した `.sens` を対象シーンごとに SensReader で展開します。公式 SensReader 用に Python 2.7 の別環境を用意し、その環境に Python 2.7 対応の NumPy、OpenCV（`cv2`）、imageio、PyPNG（`png`）を入れます。変換コマンド自体は本プロジェクトの Python 3 環境で実行し、`--python2` に用意した Python 2.7 の実行ファイルを指定します。全シーンを変換する場合は `--scene` を省略します。個別に変換する場合はシーン ID を繰り返し指定します。

```bash
python scripts/prepare_scannet.py --sens-root /path/to/ScanNet/raw/scans \
  --reader-dir /path/to/ScanNet/SensReader/python \
  --output-root data/custom/scannet --python2 /path/to/sensreader-env/bin/python2.7
python scripts/setup_data.py --verify-evaluation scannet --data-root data/custom
```

検査結果が `EXPORTED_NO_PAIR_LIST` の場合は、独自のペア一覧を `data/custom/scannet/pairs_calibrated.txt` に置いて `--mode custom` で評価してください。各行は同一シーン内の `<scene>/color/<frame>.jpg` 形式のパス2つ、両画像の3×3内部行列、相対変換4×4を行優先で並べた36フィールドです。SensReader はカラー、深度、姿勢、内部・外部パラメータを出力します。追跡に失敗したフレームの姿勢は検査で無効と数え、評価用ペアから除いてください。

独自ペアではカラーの内部行列を使い、フレームのカメラから世界への姿勢を `P0`、`P1` とすると相対変換は `inv(P1) @ P0` です。評価器はカラーと深度の外部パラメータが一致する入力を想定しています。画像の事前リサイズは不要です。

## HPatches でマッチングを評価する

[データの取得](#データを取得または生成する)を参考に画像とホモグラフィを入手します。ウェイトには[第3段階の出力](stage3_ja.md)か、[学習済み SuperPoint](../models/README_ja.md)を指定します。

```bash
python scripts/eval_hpatches.py \
  --checkpoint runs/stage3/superpoint.pth --dataset-root data/hpatches \
  --output runs/evaluation --run-id hp_trained --mode formal --device cuda \
  --profile both
```

## MegaDepth と ScanNet で相対姿勢を評価する

ScanNet の固定評価には [ScanNet-1500 の準備](#scannet-1500-の準備)で検査したデータを使います。独自のペア一覧を使う場合は `--mode custom` を指定します。

データセットの画像とカメラ情報を[所定の形](#ディレクトリ構成とファイル形式参考)で用意します。下の `WEIGHTS` は互換の FP32 SuperPoint ウェイトに置き換えられます。

```bash
WEIGHTS=runs/stage3/superpoint.pth
python scripts/eval_megadepth.py --checkpoint "$WEIGHTS" --dataset-root data/megadepth \
  --output runs/evaluation --run-id mega_all --mode formal --device cuda
python scripts/eval_scannet.py --checkpoint "$WEIGHTS" --dataset-root data/scannet \
  --output runs/evaluation --run-id scan_all --mode formal --device cuda
```

MegaDepth でも独自のペアには `--mode custom` を指定します。どちらも一覧の全ペアを処理します。

## CPU または小規模な動作確認

確認用には `--mode custom --limit 1 --device cpu` のように指定します。`--limit` は固定評価モードでは使えません。次は MegaDepth の先頭1ペアだけを処理する例です。HPatches と ScanNet でも同様に `--mode custom --limit N` を指定できます。固定 ScanNet ZIP を `data/scannet/` に置いている場合は、その ZIP の `pairs_calibrated.txt` にある先頭 N ペアを使えます。独自データは `--dataset-root data/custom/scannet` を指定します。件数を制限した値は全量の固定評価結果と比較しません。

```bash
python scripts/eval_megadepth.py --checkpoint runs/stage3/superpoint.pth \
  --dataset-root data/megadepth --output runs/evaluation \
  --run-id mega_cpu_smoke --mode custom --limit 1 --device cpu
```

MagicPoint の補助診断（Shapes、COCO、外周、人工境界）は各学習段階の任意の品質確認として、[Stage 1 ガイド](stage1_ja.md#任意の品質確認-synthetic-shapes)と[Stage 2 ガイド](stage2_ja.md#任意の品質確認-実画像と境界診断)にまとめています。

## 固定 COCO で SuperPoint の検出器を評価する（任意）

保存済み比較と同じ固定集合で測る場合は、[画像一覧と追加で必要な画像](stage2-inventory_ja.md)を入手してから実行します。固定評価にはCOCO以外に選択用inventoryと外周診断のMegaDepth・ScanNet画像が必要です。256組の変形前後の再検出率、外周、人工境界をまとめて測ります。

```bash
python scripts/eval_detector.py --dataset coco --checkpoint runs/stage3/superpoint.pth \
  --dataset-root data/coco/train2014 --inventory data/selection/inventory \
  --output runs/evaluation --run-id coco_fixed --mode formal --device cuda
```

## 出力の読み方

結果は `--output/<評価の種類>/<run-id>/` に保存されます。再実行時は新しい run ID を指定します。 既定の標準出力には終了状態、主要指標、件数、所要時間、保存先を表示します。HPatches と姿勢評価で複数の点数上限を測った場合、標準出力では K=1,000 の値を表示し、全 K の指標はファイルに保存します。

標準出力を機械処理する場合は `--json` で保存済みの `summary.json` を、`--print-manifest` で検証結果を含む完了manifest全体を取得できます。どちらか一方を指定します。進捗メッセージは標準エラーに出力します。

| ファイル | 内容 |
| --- | --- |
| `summary.json` | 集計指標。HPatches の `--profile both` では、従来の記述子座標を使用した値が `per_k`、セル中心の値が `exact_3_5_per_k` |
| `per_image_or_pair.jsonl` | 画像やペアごとの結果 |
| `run_manifest.json` | 実行条件と入力データの情報 |
| `completion.json` | 正常終了の記録 |
| `failure.json` | 実行中に失敗した場合の記録 |

`--workspace` を指定すると、相対指定したウェイトと性能測定用画像の基点になります。

HPatches・姿勢・Shapes の `--mode custom` では `--threshold`、`--nms-size`、
`--top-k` を変更できます。HPatches と姿勢の `--multi-topk` は固定の K（100、300、500、1,000、2,000）
について、それぞれマッチングと幾何推定をやり直します。件数を制限すると、評価コマンド自体の Multi Top-K の信頼区間は算出しません。COCO・外周・人工境界の診断には固有の点選択条件があります。

まず完了記録と件数を確認します。例えば `runs/evaluation/hpatches/hp_trained/summary.json` の `per_k` で点数上限ごとの成績を読みます。率や AUC を百分率で示すには 100 倍します。

| 評価 | 指標の読み方 |
| --- | --- |
| HPatches | 1・3・5 px 以内の正解対応数をマッチ数で割るとマッチ精度、点の少ない側の検出数で割るとマッチングスコアです。ホモグラフィ推定精度は四隅の平均誤差が閾値内のペアの割合です。いずれも高いほど良好です。 |
| MegaDepth・ScanNet | `executed_pair_count` と `per_k` を確認します。回転と並進方向の角度誤差の大きい方を使い、5・10・20° までの累積分布の正規化面積（AUC）を求めます。高いほど良好です。 |
| Synthetic Shapes | `precision` は検出点に占める正解の割合、`recall` は正解点に占める検出の割合です。`macro_` 付きは画像ごとの平均です。 |
| COCO | `native_repeatability_by_k` と `ha100_repeatability_by_k` は各視点からスコア上位 K 点を使う固定点数の比較です。`native_repeatability_by_cm` と `ha100_repeatability_by_cm` は検証集合で平均検出点数を100・200・500点に近づける閾値を校正して使います。`summary.json` の `threshold_calibration` で条件ごとの閾値と実現点数を確認してください。再検出率は高く、対応点の位置誤差は小さいほど良好です。 |
| 外周・人工境界 | 外周点の割合と人工領域内の検出数が小さいほど境界への反応が少ないことを示します。総検出数や再検出率も併せて確認します。 |

## 評価方法

| 評価 | 主な処理 |
| --- | --- |
| HPatches | TensorFlow 方式のリサイズと中央クロップによる 480 × 640、閾値 0.001、NMS サイズ 8、最大 1,000 点。従来の記述子座標は `--profile historical`、間隔 8 画素のセル中心は `--profile exact`。後者は双線形補間、ゼロパディングと補間前後の L2 正規化を使います。`both` は検出点・スコアを共有し、マッチングとホモグラフィ推定を各方式で行います。検出器単体の再現率は 240 × 320、NMS サイズ 4 です。 |
| MegaDepth・ScanNet | 長辺 640、セル中心の記述子、NMS サイズ 8、最大 1,000 点で Essential 行列を推定します。MegaDepth は COLMAP の画素角座標、ScanNet は整数画素中心と半画素リサイズに従います。ScanNet の深度診断はミリメートル単位の生の深度を使い、姿勢推定前のマッチフィルタには使いません。 |
| Shapes | 半画素補正した XY 座標を使用し、3 px 以内で対応数を優先した一対一の対応を求めます。 |
| COCO・外周・人工境界 | COCO は単一視点（`Native`）と 100 観測の Homographic Adaptation を比較します。検出数をそろえる校正と、双方から見える点を分母にする方向別の集計を行います。外周は画像端 8 px 内にある点の割合を、人工境界は推論後に指定領域内の点を数えます。 |

マッチングには OpenCV の総当たり L2 と双方向照合を使います。固定 HPatches の
ホモグラフィ推定は RANSAC 3 px、2,000 反復、信頼度 0.995 です。
ホモグラフィや姿勢の推定に失敗したペアも全体集計に含めます。
指標の分母や姿勢 AUC の計算は[ベンチマーク詳細](benchmarks/comparison_ja.md)を参照してください。

## 異なる SuperPoint モデルの評価結果を比較する（任意）

上で評価した `hp_trained` と、別の SuperPoint を同じ条件で評価した `hp_baseline` を比較します。下の `.pth` は手元の基準モデルに置き換えられます。実行ごとに異なる ID を使い、コード、画像の順序、抽出条件、記述子の座標を揃えます。

```bash
python scripts/eval_hpatches.py --checkpoint models/superpoint-open_v1.pth \
  --dataset-root data/hpatches --output runs/evaluation --run-id hp_baseline \
  --mode formal --device cuda --profile both
python scripts/compare_evaluation_runs.py --domain hpatches \
  --runs-root runs/evaluation --baseline-run hp_baseline \
  --candidate-run hp_trained --output runs/hpatches-comparison.json
```

3 モデル以上の場合も基準を固定し、比較先の ID と JSON 出力先を変えて繰り返します。姿勢評価では `--domain megadepth1500` または `--domain scannet1500` に変更し、該当する 2 件の実行 ID を使います。検出器の評価は各 `summary.json` を同一条件で比較します。

差は比較先から基準を引いた値です。対応付きブートストラップは seed 0、2,000 回で、
HPatches は系列、MegaDepth はペア、ScanNet はシーンを単位とし、最低 2 群を必要とします。

## 固定プロトコルでの実行

`--mode formal` は入力の順序とハッシュ、スコア閾値などの条件を固定し、
`--limit` や抽出条件の変更を受け付けません。インストールされたパッケージの
識別情報を記録するため、Git のない環境でも対応ファイルがあれば実行できます。
固定ペア、カメラ情報、画像一覧を入手した場合は、次の SHA-256 と照合してから使ってください。ScanNet の固定ペア一覧は [ScanNet-1500 の評価用 ZIP](#scannet-1500-の準備)に含まれます。固定ファイルが揃わない場合は、上記の入力形式に従って `--mode custom` で評価できます。

| ファイル | SHA-256 |
| --- | --- |
| MegaDepth `pairs.txt` | `fa1491be3c6c7819db3bc1aef18283e552c98bba4ff4953919cc233a1cc1ac71` |
| MegaDepth `views.txt` | `1a8ebb4c378238ca5affbee7de6dd0f56c8b7135e3c93459a90703e34340a564` |
| ScanNet `pairs_calibrated.txt` | `90c3b1e7f9ea3d6cb21796237039d2e7da62da55198b8359a560c1b99d61da83` |

固定 COCO 評価には `--device cuda` が必要です。`--cohorts` に固定メタデータの場所、`--inventory` に選択用の入力一覧を
指定できます。外周診断の MegaDepth・ScanNet は作業領域の `data/megadepth` と
`data/scannet`、または Python の `EvaluationPaths` で指定したルートに置きます。
`--mode custom --fixed-cohort-subset --limit N` は固定集合の先頭 N 件ずつを使います。
固定メタデータと対象画像を用意してください。
[取得元の設定](../configs/data_sources.yaml) · [配布条件](../THIRD_PARTY.md)

## 性能測定（任意）

同梱画像で単画像の推論と画像ペアの照合にかかる時間を測ります。

```bash
python scripts/eval_performance.py \
  --checkpoint models/superpoint-open_v1.pth \
  --image examples/images/osaka_castle_01.jpg \
  --match-image examples/images/osaka_castle_02.jpg \
  --output runs/performance.json --device cuda --dtype float32 \
  --size 240 320 --warmup 8 --repeats 30
```

この任意測定では `--nms-size` の既定値は8で、ペア照合も既定では8です。保存済みの固定測定条件である単画像NMSサイズ4・ペアNMSサイズ8に合わせる場合は `--nms-size 4 --matching-nms-size 8` を加えます。`--dtype float16` は CUDA でのみ使用できます。コンパイル時の性能を測るには CUDA 環境で `--compile` を追加します。

性能 CLI は既定で主要な処理時間とGPUメモリを簡潔に表示し、完了記録を保存します。`--json` で保存した計測 JSON を、`--print-manifest` で保存したmanifest、計測 JSON、検証結果をまとめて取得できます。`--compile` を省くと eager 実行です。
初回呼び出し時間は `--compile` を指定した場合にコンパイルを含む初回 forward として記録され、eager 実行では記録されません。FP32 と FP16 の eager／コンパイル比較では、コンパイル時の初回実行を別に記録します。
単画像とペアを別々にウォームアップし、GPU の割当・予約メモリのピークを計測します。
画像は指定サイズに BGR からグレースケールへ変換した後、線形補間でリサイズします。

固定の測定条件は RTX 4090、ウォームアップ 8 回、繰り返し 30 回、PyTorch の
intra-op／inter-op と OpenCV のスレッド数は各 1、単画像の NMS サイズ 4、
ペアの NMS サイズ 8 です。`--formal` は外部から取得した指定ウェイトと画像ペアの
ハッシュも照合します。指定画像は別途用意する必要があり、上の同梱写真の例は任意入力の測定に使用します。サイズは 240 × 320、480 × 640、720 × 1280 が対象です。
各条件を別プロセスで測定します。任意入力では `--nms-size` と
`--matching-nms-size` を別々に指定できます。

| 固定測定の外部入力 | SHA-256 |
| --- | --- |
| SuperPoint ウェイト | `fe26343cc0084cfb5ed678178bbee7a46cd26d24b0bd5880e6a047cd430f2a72` |
| 1 枚目の画像 | `0c94142a89a41170c070c8ab611b4a96349edd93e65af10c5ad52d372d72319d` |
| 2 枚目の画像 | `14203da9b499a9918d6d8e903d75f0ce41b3e887d29e54f9e929a4ad6fbe5c64` |

計測の開始点はデコード済みテンソルをデバイスに置いた時点です。レポートには
推論、NMS、疎な記述子抽出、CPU マッチング、初回コンパイル、GPU メモリが記録されます。
取得できる場合にはドライバ・GPU 情報と計測後の電力情報も記録されます。
[保存済みの測定値](benchmarks/comparison_ja.md#推論の処理時間)

## 補足 · CPU と少数の入力で試す

`--mode custom` で `--limit` を指定します。例えば同梱写真の先頭 1 枚で検出器を確認できます。

```bash
python scripts/eval_detector.py --dataset coco --checkpoint runs/stage3/superpoint.pth \
  --dataset-root examples/images --mode custom --device cpu --limit 1 \
  --output runs/evaluation --run-id coco_check
```

HPatches では `--limit 2` は 1 系列内の 2 ペアです。系列間の比較には少なくとも 2 系列が必要です。CPU の性能測定には `--device cpu --dtype float32` を使います。


## ディレクトリ構成とファイル形式（参考）

| データ | ファイル配置と取得方法 |
| --- | --- |
| HPatches | パッチ画像の配布物ではなく full image sequences を使います。自動取得は 116 系列を含む `hpatches-sequences-release.zip` を展開し、系列ごとの `1.ppm`～`6.ppm` と `H_1_2`～`H_1_6` を配置します。[公式配布元](https://github.com/hpatches/hpatches-dataset) |
| MegaDepth | `images/<ファイル名>`、回転・並進・カメラ情報を含む `views.txt`、画像名の順付き対を持つ `pairs.txt` が必要です。姿勢評価では深度マップは使用しません。自動取得は [ETH CVG の `megadepth1500.zip`](https://cvg-data.inf.ethz.ch/megadepth/megadepth1500.zip) を展開します。元画像には個別の条件があります。[Cornell の配布元・利用条件](https://research.cs.cornell.edu/megadepth/) |
| ScanNet | Glue Factory が案内する ScanNet-1500 評価用 ZIP に固定ペア一覧と処理済みデータが含まれます。利用申請、配置、検査は [ScanNet-1500 の準備](#scannet-1500-の準備)を参照してください。 |
| COCO | `train2014/` またはその親を指定します。Stage 2 学習に使った画像ディレクトリを再利用できます。独自評価には任意の画像ディレクトリも使えます。固定の実画像評価では [選択用の入力一覧](stage2-inventory_ja.md)と外周診断の MegaDepth・ScanNet 画像が必要です。[COCO 配布元](https://cocodataset.org/#download) · [利用条件](https://cocodataset.org/dataset/termsofuse.htm) |
| Shapes | 合成図形の `manifest.json`、PNG、XY 座標の NPZ を用意します。独立した 120 × 160 px の 512 画像の分割（`--split native120`）には専用の `data/independent_eval/manifest.json` と参照先の画像・ラベルが別途必要です。このデータは同梱されません。Stage 1 で生成した `test` 分割を再利用できます。通常の評価には合成図形ガイドで生成する `test` 分割を使えます。 |


配置例です。各 `--dataset-root` にはデータセット名のディレクトリを指定します。

```text
data/
  shapes/manifest.json
  coco/train2014/COCO_train2014_*.jpg
  selection/inventory/
    monitor_cohort.json
    monitor_image_sha256.csv
  hpatches/
    i_steps/
      1.ppm ... 6.ppm
      H_1_2 ... H_1_6
  megadepth/
    images/
    pairs.txt
    views.txt
  scannet/
    pairs_calibrated.txt
    <scene>/
      color/<frame>.jpg
      depth/<frame>.png
      pose/<frame>.txt
      intrinsic/intrinsic_color.txt
      intrinsic/intrinsic_depth.txt
      intrinsic/extrinsic_color.txt
      intrinsic/extrinsic_depth.txt
```

HPatches は配布元の **full image sequences** を展開し、`i_*` と `v_*` が直接並ぶ階層を指定します。MegaDepth の独自入力では `pairs.txt` の各行に画像名 2 つ、`views.txt` の各行に画像名、回転 9 値、並進 3 値、COLMAP カメラモデル、幅、高さ、モデル固有のパラメータを空白区切りで記載します。

HPatches と MegaDepth はコマンドで自動取得・展開できます。固定データの検査に成功してから所定の位置に移し、再実行時は取得済みデータを保護します。配布元がアーカイブ SHA-256 を公開していないため、完了記録に保存する値は取得内容から計算したローカル SHA-256 であり、公式チェックサムではありません。固定評価の検査では HPatches の116系列・580ペアと画像・ホモグラフィ、MegaDepth の1,500ペア・カメラ情報・固定ファイルハッシュを検証します。

HPatches の配布元は全画像の権利を一括して保証するライセンスを示していません。配布元と画像ごとの帰属・利用条件を確認してください。MegaDepth のアーカイブにも第三者の写真が含まれます。コードのライセンスとデータの条件は[第三者ライセンス一覧](../THIRD_PARTY.md)で分けて扱っています。
