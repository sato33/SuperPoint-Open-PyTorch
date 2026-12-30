# 学習済みモデル

[English](README.md) | [日本語](README_ja.md)


本プロジェクトで学習した3件のウェイトは、[GitHub Releases (v0.1.0)](https://github.com/sato33/SuperPoint-Open-PyTorch/releases/tag/v0.1.0) から [ウェイト用 MIT ライセンス](LICENSE) でダウンロードできます。wheel にはウェイトを同梱しません。

| ファイル名 | バイト数 | SHA-256 | 用途 |
| --- | ---: | --- | --- |
| [`magicpoint_synth_v1.pth`](https://github.com/sato33/SuperPoint-Open-PyTorch/releases/download/v0.1.0/magicpoint_synth_v1.pth) | 3,799,569 | `7fbdfad0beace538667587e20fc70863ac3117c978c6b0cd87cc676cac8dd73f` | 合成図形の検出器、実画像の教師と初期値 |
| [`magicpoint_coco_v1.pth`](https://github.com/sato33/SuperPoint-Open-PyTorch/releases/download/v0.1.0/magicpoint_coco_v1.pth) | 3,799,569 | `94e710e12e9d831a4e0bd7fe5df942d682bcd3f23fbcdd169043b2c211012e77` | 実画像の検出器、共同学習の教師と初期値 |
| [`superpoint-open_v1.pth`](https://github.com/sato33/SuperPoint-Open-PyTorch/releases/download/v0.1.0/superpoint-open_v1.pth) | 5,256,039 | `fe26343cc0084cfb5ed678178bbee7a46cd26d24b0bd5880e6a047cd430f2a72` | 特徴点検出、記述子抽出、マッチング |

上のウェイト3件、[`LICENSE`](https://github.com/sato33/SuperPoint-Open-PyTorch/releases/download/v0.1.0/LICENSE)、[`SHA256SUMS`](https://github.com/sato33/SuperPoint-Open-PyTorch/releases/download/v0.1.0/SHA256SUMS) を同じディレクトリにダウンロードし、そのディレクトリで次のコマンドを実行します。

```bash
sha256sum -c SHA256SUMS
```

検証に成功したら、ウェイトの名前を変えずにリポジトリの `models/` に保存してください。ウェイトを1件だけ取得する場合は、そのファイルの SHA-256 を計算して上の表と照合できます。

3件とも PyTorch のウェイトのみを収めた `state_dict`（`.pth`）です。推論・評価、または新しい学習の初期値に使えます。学習状態を引き継ぐ `--resume` には、その学習が保存した `.pt` チェックポイントを使います。[Python API](../docs/inference_ja.md) · [学習環境](../docs/environments_ja.md#学習済みモデルの作成環境)

MIT の許諾文は、本プロジェクトが許諾して配布する表の3ファイルに適用されます。これは本プロジェクトの配布方針です。第三者の許諾が必要な場合は、別途確認が必要です。COCO train2014 の画像には画像ごとの条件があり、比較用のウェイトには各提供元の条件が適用されます。[第三者への帰属と利用条件](../THIRD_PARTY.md)
