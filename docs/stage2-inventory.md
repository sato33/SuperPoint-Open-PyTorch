# Inputs for checkpoint selection

[English](stage2-inventory.md) | [日本語](stage2-inventory_ja.md)


[Checkpoint selection](stage2.md#strict-reproduction-and-checkpoint-selection) · [Evaluation guide](evaluation.md)

These two files are used for fixed-condition checkpoint comparison or COCO detector evaluation. They are not needed for standard training. Place both in the same directory and pass it to `--inventory-root` in `select_magicpoint.py` or `--inventory` in `eval_detector.py`.

| File | SHA-256 |
| --- | --- |
| `monitor_cohort.json` | `9a79e667666faca4d4d9484861ee1a083de9e3cd3d977a7f0a7b147d0ab60e06` |
| `monitor_image_sha256.csv` | `b624f386f29531e7a89ee87e6362a1d076b8cad1b4d173b7bad6bdacf4591d87` |

The JSON records image order and sources; the CSV records image hashes and acquisition information. The inventory contains 191 COCO monitoring images, 32 randomly selected ScanNet images plus 5 images for border-behavior checks, and 32 MegaDepth images. Evaluation also uses metadata for fixed COCO validation and transformation-series image sets.

Prepare images under the corresponding data roots: COCO `train2014/`, processed ScanNet `<scene>/color/`, and MegaDepth `images/`. Filenames and contents must match the original records. Preprocessing after download may change hashes.

If matching checkpoints and metric files are already available, selection can use those metrics. Image lists and images are needed to create new metrics with `--mode evaluate`.

## Availability and terms

The two files are not included in the repository or wheel. A public download location has not been confirmed. Verify files you obtain against the SHA-256 values above. If they are unavailable, use [standard training](stage2.md) or [evaluation on your own images](stage2.md#optional-quality-checks-real-images-and-border-diagnostics).

- COCO annotations are CC BY 4.0; images have individual terms. [Download](https://cocodataset.org/#download) · [Terms](https://cocodataset.org/dataset/termsofuse.htm)
- Request ScanNet through its official process and extract images according to its terms. [Official data instructions](https://github.com/ScanNet/ScanNet#scannet-data)
- MegaDepth depth and SfM data are CC BY 4.0; original photographs have individual terms. [Evaluation data and terms](https://research.cs.cornell.edu/megadepth/)

[Third-party attributions](../THIRD_PARTY.md#coco-の固定メタデータ) describe the source and modifications of the bundled metadata.
