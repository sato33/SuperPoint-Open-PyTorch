# 設定ファイル

[English](README.md) | [日本語](README_ja.md)


| ファイル | 用途 |
| --- | --- |
| [shapes_half_pixel.yaml](shapes_half_pixel.yaml) | 9 種類の合成図形と教師座標を生成 |
| [magicpoint_shapes_half_pixel.yaml](magicpoint_shapes_half_pixel.yaml) | 合成図形で MagicPoint を学習 |
| [magicpoint_coco_border8.yaml](magicpoint_coco_border8.yaml) | 外周 8 px の教師点を除いて実画像で MagicPoint を学習 |
| [superpoint_coco_stage3.yaml](superpoint_coco_stage3.yaml) | 全画像の疑似教師を使い検出器と記述子を共同学習 |
| [data_sources.yaml](data_sources.yaml) | データ取得元と利用条件 |

設定を省略すると、インストールしたパッケージの `superpoint_open/recipes/` にある既定値を読み込みます。固定の画像一覧と参照データも同ディレクトリの `cohorts/` と `references/` が読み込み先です。

独自データでの学習では、各 CLI の `--data-root`、`--batch-size`、`--updates` などを指定します。SuperPoint の `--config` には同梱のレシピを指定し、設定の変更には CLI オプションを使います。
[合成図形](../docs/stage1_ja.md) · [実画像での検出器学習](../docs/stage2_ja.md) · [共同学習](../docs/stage3_ja.md)
