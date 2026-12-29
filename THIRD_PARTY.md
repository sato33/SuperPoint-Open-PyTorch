# 第三者への帰属と利用条件

## TensorFlow 版 SuperPoint

Rémi Pautrat 氏と Paul-Edouard Sarlin 氏の SuperPoint
（リビジョン `1411bbd68c50163555d39c1b26e9e046ebd48f27`）から、
モデル構造、推論処理、Synthetic Shapes の図形生成、拡張・幾何処理の一部を移植しました。
Copyright (c) 2018 Paul-Edouard Sarlin & Rémi Pautrat.
移植部分には上流の MIT 著作権表示と許諾文を添付します。
[上流ライセンス](https://github.com/rpautrat/SuperPoint/blob/1411bbd68c50163555d39c1b26e9e046ebd48f27/LICENSE.txt) · [同梱の原文](licenses/rpautrat-superpoint-MIT.txt)

## Glue Factory

`src/superpoint_open/training/stage3_geometry.py` の共同学習用サンプラーは、Glue Factory の
中央パッチ生成、凸性判定、四隅・回転・並進のサンプリング、4 点からホモグラフィを解く処理を
移植したものです。固定キャンバス、視点別の乱数列、試行回数の上限、行列の正規化と型変換を
加えています。クロップ、共通並進、アンチエイリアシングと教師点処理は
SuperPoint-Open-PyTorch で組み合わせました。学習には移植部分を使用します。

移植部分には Apache License 2.0 が適用されます。固定した上流リビジョンのソースに
個別の著作権ヘッダーや `NOTICE` はありません。ライセンス原文をソースと wheel に添付します。
[上流コード](https://github.com/cvg/glue-factory/blob/2d17e3b3bd7d30f0c828d4c4d3eac4ecefbf283d/gluefactory/geometry/homography.py) · [上流の学習設定](https://github.com/cvg/glue-factory/blob/2d17e3b3bd7d30f0c828d4c4d3eac4ecefbf283d/gluefactory/configs/superpoint%2Blightglue_homography.yaml) · [同梱の原文](licenses/glue-factory-Apache-2.0.txt)

## COCO の固定メタデータ

MS COCO train2014 の画像名と ID の出典は COCO Consortium です。COCO Consortium は
アノテーションを CC BY 4.0 で提供しており、取り込まれた同アノテーションにも同条件が適用されます。
原画像は別途取得し、画像ごとの利用条件に従ってください。ファイルごとの選定・追記は
SuperPoint-Open-PyTorch プロジェクトが行いました。
[COCO 配布元](https://cocodataset.org/#download) · [COCO 利用条件と免責](https://cocodataset.org/dataset/termsofuse.htm) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

以下は `superpoint_open/recipes/` からの相対パスです。ID は画像ファイル名の拡張子を除いた値です。SHA-256 は入力やプロジェクト成果物から計算し、画像寸法はデコード結果から記録しました。メタデータを配布する場合は、この帰属と変更表示を保持してください。

| ファイル | COCO 由来の項目 | プロジェクトでの処理・追記 |
| --- | --- | --- |
| `cohorts/coco_stage2_train_v1.csv.gz` | train2014 の ID とファイル名 | 学習集合の選定・順序、画像ハッシュ、変換 seed と変換列ハッシュ |
| `cohorts/coco_stage2_b6_validation_v1.csv` | train2014 の ID とファイル名 | 検証集合の選定、画像ハッシュ、変換 seed と変換列ハッシュ、評価用 seed と合成変換 |
| `cohorts/coco_stage2_calibration_v1.csv` | train2014 の ID とファイル名 | 校正集合の選定、画像ハッシュ、変換 seed と変換列ハッシュ、校正用幾何と seed・ハッシュ |
| `cohorts/coco_stage2_trajectory_v1.csv` | train2014 の ID とファイル名 | 変形系列用集合の選定、画像ハッシュ、評価用 seed・合成変換・そのハッシュ |
| `cohorts/coco_stage2_main_v1.csv` | train2014 の ID とファイル名 | 主評価集合の選定、画像ハッシュ、評価用 seed・合成変換・そのハッシュ |
| `cohorts/coco_stage2_known_eval_excluded_v1.csv` | train2014 の ID | 既存の評価集合の ID の統合と除外理由 |
| `cohorts/coco_stage2_fixed_cohorts_v1.json` | 参照する train2014 の各表 | 検証用の件数、ハッシュ、幾何設定、出典 |
| `cohorts/coco_stage3_full_image_v1.csv.gz` | train2014 の ID とファイル名 | 対象画像選定、画像ハッシュ、寸法、分割、出力順 |
| `cohorts/coco_stage3_fixed_cohorts_v1.json` | 参照する train2014 の各表 | 適格性、件数、ハッシュ、事前確認用データへの参照 |
| `references/stage3_teacher_quality_references_v1.json` | 事前確認用の train2014 ID | 選定順、生成した幾何、該当する画像ハッシュと寸法、測定した統計と品質確認の条件 |

## ウェイトと評価データ

本プロジェクトが学習した[ウェイト3件](models/README_ja.md)は、[ウェイト用 MIT ライセンス](models/LICENSE)を添えて GitHub Releases から配布する方針です。第三者の許諾が必要な場合は、別途確認が必要です。

ベンチマークの比較評価には、Pautrat 氏らの TensorFlow 版から変換された `superpoint_v6_from_tf.pth` と、Magic Leap 公式の `superpoint_v1.pth` を使用しました。Pautrat 氏らの上流 README では PyTorch 変換ウェイトを MIT としています。Magic Leap のウェイトには同社の利用条件が適用されます。配布候補に含めるウェイトは本プロジェクトで学習した3件です。[Pautrat 氏らの上流 README](https://github.com/rpautrat/SuperPoint/blob/1411bbd68c50163555d39c1b26e9e046ebd48f27/README.md) · [Magic Leap の公式利用条件](https://github.com/magicleap/SuperPointPretrainedNetwork/blob/master/LICENSE)

評価で使うデータの配置と取得手続きは[評価ガイド](docs/evaluation_ja.md#データを取得または生成する)と
[チェックポイント選択用の入力](docs/stage2-inventory_ja.md)を参照してください。
