# Configuration files

[English](README.md) | [日本語](README_ja.md)


| File | Purpose |
| --- | --- |
| [shapes_half_pixel.yaml](shapes_half_pixel.yaml) | Generate nine synthetic shape classes and ground-truth coordinates |
| [magicpoint_shapes_half_pixel.yaml](magicpoint_shapes_half_pixel.yaml) | Train MagicPoint on synthetic shapes |
| [magicpoint_coco_border8.yaml](magicpoint_coco_border8.yaml) | Train MagicPoint on real images while excluding teacher points within 8 px of the image border |
| [superpoint_coco_stage3.yaml](superpoint_coco_stage3.yaml) | Jointly train the detector and descriptor using pseudo-labels from all images |
| [data_sources.yaml](data_sources.yaml) | Dataset sources and terms of use |

If no configuration is specified, defaults are loaded from `superpoint_open/recipes/` in the installed package. Fixed image lists and reference data are loaded from `cohorts/` and `references/` in the same directory.

For custom data, use options such as `--data-root`, `--batch-size`, and `--updates` on each CLI. For SuperPoint, pass the bundled recipe to `--config` and use CLI options to override settings.

[Synthetic Shapes](../docs/stage1.md) · [Detector training on real images](../docs/stage2.md) · [Joint training](../docs/stage3.md)
