# Pretrained models

[English](README.md) | [日本語](README_ja.md)


The three weights trained by this project are available from [GitHub Releases (v0.1.0)](https://github.com/sato33/SuperPoint-Open-PyTorch/releases/tag/v0.1.0) under the [MIT license for weights](LICENSE). The wheel does not include the weights.

| Filename | Bytes | SHA-256 | Purpose |
| --- | ---: | --- | --- |
| [`magicpoint_synth_v1.pth`](https://github.com/sato33/SuperPoint-Open-PyTorch/releases/download/v0.1.0/magicpoint_synth_v1.pth) | 3,799,569 | `7fbdfad0beace538667587e20fc70863ac3117c978c6b0cd87cc676cac8dd73f` | Synthetic-shape detector; real-image teacher and initialization |
| [`magicpoint_coco_v1.pth`](https://github.com/sato33/SuperPoint-Open-PyTorch/releases/download/v0.1.0/magicpoint_coco_v1.pth) | 3,799,569 | `94e710e12e9d831a4e0bd7fe5df942d682bcd3f23fbcdd169043b2c211012e77` | Real-image detector; joint-training teacher and initialization |
| [`superpoint-open_v1.pth`](https://github.com/sato33/SuperPoint-Open-PyTorch/releases/download/v0.1.0/superpoint-open_v1.pth) | 5,256,039 | `fe26343cc0084cfb5ed678178bbee7a46cd26d24b0bd5880e6a047cd430f2a72` | Keypoint detection, descriptor extraction, and matching |

Download the three weight files above, [`LICENSE`](https://github.com/sato33/SuperPoint-Open-PyTorch/releases/download/v0.1.0/LICENSE), and [`SHA256SUMS`](https://github.com/sato33/SuperPoint-Open-PyTorch/releases/download/v0.1.0/SHA256SUMS) into one directory. Run the following command in that directory.

```bash
sha256sum -c SHA256SUMS
```

After verification succeeds, save the weight files in the repository's `models/` directory without renaming them. If you need only one weight file, compute its SHA-256 and compare it with the table above.

Each of the three files contains only a PyTorch model `state_dict` (`.pth`). Use it for inference, evaluation, or initialization of a new training run. To restore training state with `--resume`, use the `.pt` checkpoint saved by that run. See the [Python API](../docs/inference.md) and the [training environment](../docs/environments.md#environment-used-to-create-the-pretrained-models).

The MIT notice applies to the three listed files in distributions authorized by the project. This is the project's distribution policy. Any required third-party permissions are subject to separate confirmation. COCO train2014 images have image-specific terms, and the comparison weights are governed by their providers' terms. See [third-party attributions and terms](../THIRD_PARTY.md).
