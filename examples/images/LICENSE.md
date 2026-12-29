# 写真とデモ画像のライセンス

本ファイルに記載する写真と、それらの写真を含むデモ画像には、コードとは別の利用条件が適用されます。写真は Wikimedia Commons のプレビューサイズで収録しています。

## 同梱写真

| ファイル | Commons 上の原本ファイル名 | 作者・出典 | ライセンス | 再配布・加工・商用利用 |
|---|---|---|---|---|
| `osaka_castle_01.jpg` | `OsakaCastleM0719.jpg` | [Fg2 / Wikimedia Commons](https://commons.wikimedia.org/wiki/File:OsakaCastleM0719.jpg) | Public domain（作者がパブリックドメインに提供）。[Commons のライセンス記載](https://commons.wikimedia.org/wiki/File:OsakaCastleM0719.jpg#Licensing) | いずれも可。Commons のページでは、画像中の人物・組織等に別の権利がある場合を除く旨が記載されています。 |
| `osaka_castle_02.jpg` | `Osaka Castle (30887781510).jpg` | [David Stanley（カナダ・ナナイモ）/ Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Osaka_Castle_%2830887781510%29.jpg)。原投稿は [Flickr](https://flickr.com/photos/79721788@N00/30887781510)。 | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | 再配布・加工・商用利用可。作者表示、ライセンスへのリンク、変更した場合の表示が必要です。 |
| `osaka_castle_03.jpg` | `Osaka Osaka-jo Hauptturm 11.jpg` | [Zairon / Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Osaka_Osaka-jo_Hauptturm_11.jpg) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | 再配布・加工・商用利用可。作者表示、ライセンスへのリンク、変更した場合の表示が必要です。加工物は同一または互換ライセンスで共有します。 |
| `osaka_castle_04.jpg` | `Osaka Castle - Japan.jpg` | [Manish Prabhune / Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Osaka_Castle_-_Japan.jpg) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | 再配布・加工・商用利用可。作者表示、ライセンスへのリンク、変更した場合の表示が必要です。加工物は同一または互換ライセンスで共有します。 |

画像の出典ページにある説明とライセンスを確認し、作者名と変更の有無を次のように表示してください。

- `osaka_castle_01.jpg`: “OsakaCastleM0719.jpg” by Fg2, Wikimedia Commons. Public domain dedication by the author. ファイルを縮小・注釈した場合はその旨を記載してください。
- `osaka_castle_02.jpg`: “Osaka Castle (30887781510).jpg” by David Stanley, Wikimedia Commons, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). ファイルを縮小・注釈した場合はその旨を記載してください。
- `osaka_castle_03.jpg`: “Osaka Osaka-jo Hauptturm 11.jpg” by Zairon, Wikimedia Commons, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). ファイルを縮小・注釈した場合はその旨を記載してください。
- `osaka_castle_04.jpg`: “Osaka Castle - Japan.jpg” by Manish Prabhune, Wikimedia Commons, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). ファイルを縮小・注釈した場合はその旨を記載してください。

## 生成したデモ画像

デモ画像は入力写真を縮小し、推論で得た500特徴点またはRANSACインライアを重ねて作成しています。加工画像には入力写真の作者と出典を表示し、表のライセンス条件を適用します。

| ファイル | 入力写真 | デモ画像のライセンス |
|---|---|---|
| `docs/images/demo/keypoints_01.jpg` | `osaka_castle_01.jpg` | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)（元写真はPublic domain） |
| `docs/images/demo/keypoints_02.jpg` | `osaka_castle_02.jpg` | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| `docs/images/demo/keypoints_03.jpg` | `osaka_castle_03.jpg` | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| `docs/images/demo/keypoints_04.jpg` | `osaka_castle_04.jpg` | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| `docs/images/demo/matching_viewpoint.jpg` | `osaka_castle_01.jpg`, `osaka_castle_02.jpg` | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| `docs/images/demo/matching_illumination.jpg` | `osaka_castle_03.jpg`, `osaka_castle_04.jpg` | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |

上記の各デモ画像は、表の入力写真に対応する作者・出典表示と変更の説明を含めて再配布してください。CC BY-SA 4.0 の写真を含む加工画像は同ライセンスで共有します。ほかの写真のライセンス義務も引き続き適用されます。パブリックドメインの写真に関する権利状態は変わりません。
