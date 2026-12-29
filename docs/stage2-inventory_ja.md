# チェックポイント選択用の入力

[English](stage2-inventory.md) | [日本語](stage2-inventory_ja.md)


[チェックポイント選択](stage2_ja.md#厳密な再現とチェックポイント選択) · [評価ガイド](evaluation_ja.md)

次の2ファイルは、固定条件でチェックポイントの評価や COCO の検出器評価を行う場合に使います。通常の学習には不要です。ファイルを同じディレクトリに置き、`select_magicpoint.py` の `--inventory-root` または `eval_detector.py` の `--inventory` に指定します。

| ファイル | SHA-256 |
| --- | --- |
| `monitor_cohort.json` | `9a79e667666faca4d4d9484861ee1a083de9e3cd3d977a7f0a7b147d0ab60e06` |
| `monitor_image_sha256.csv` | `b624f386f29531e7a89ee87e6362a1d076b8cad1b4d173b7bad6bdacf4591d87` |

JSON には画像の順序と出典、CSV には画像ハッシュと取得時の情報があります。内訳は COCO
監視用 191 枚、ScanNet の無作為抽出 32 枚と画像端での挙動検証用 5 枚、MegaDepth 32 枚です。
評価にはこれらに加え、固定の COCO 検証用・変形系列用画像集合のメタデータを使います。

画像は各データルートの COCO `train2014/`、処理済み ScanNet `<scene>/color/`、
MegaDepth `images/` に用意します。ファイル名と内容が原本の記録に一致する必要があり、
ダウンロード後の前処理によってはハッシュが異なります。

対応するチェックポイントと指標ファイルが揃っている場合は、その指標から選択できます。画像一覧と画像は `--mode evaluate` で指標を新たに生成する際に必要です。

## 取得と配布条件

2ファイルはリポジトリや wheel に含まれません。一般向けの取得先は確認できていません。入手済みのファイルを上の SHA-256 と照合してください。揃わない場合は、[通常の学習](stage2_ja.md)または[手元の画像の評価](stage2_ja.md#任意の品質確認-実画像と境界診断)を利用できます。

- COCO のアノテーションは CC BY 4.0 です。画像には個別の条件があります。[取得元](https://cocodataset.org/#download) · [利用条件](https://cocodataset.org/dataset/termsofuse.htm)
- ScanNet は公式の手順で申請し、条件に従って画像を展開します。[公式取得手順](https://github.com/ScanNet/ScanNet#scannet-data)
- MegaDepth の深度・SfM データは CC BY 4.0 で、元写真には個別の条件があります。[評価データと利用条件](https://research.cs.cornell.edu/megadepth/)

[第三者への帰属](../THIRD_PARTY.md#coco-の固定メタデータ)に、同梱メタデータの出典と
変更内容を記載しています。
