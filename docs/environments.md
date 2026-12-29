# Installation and environment

[English](environments.md) | [日本語](environments_ja.md)


[README](../README.md)

## Requirements

- Python 3.10 or later; PyTorch 2.9.1 or later and below 3
- NumPy 2.0.2 or later and below 3, `opencv-python-headless` 4.10 or later and below 5, and PyYAML 6.x
- For GPU use, an NVIDIA driver compatible with the selected PyTorch CUDA build

Linux and a CUDA-enabled PyTorch build are recommended for training. Inference, matching, custom-data training, and evaluation can also run on CPU. CUDA is required to use the same training conditions as the published model. Stage 3 teacher generation uses Linux with either CPU or CUDA and requires an output filesystem that supports file locking and atomic directory moves. Full teacher generation on CUDA also requires a toolchain compatible with `torch.compile`. See [Stage 3 teacher generation](stage3.md).

## Install with uv

The following is a Linux example. Create a virtual environment from the repository root:

```bash
uv venv --python 3.12
source .venv/bin/activate
```

Choose one command for your environment:

| PyTorch build | Command |
| --- | --- |
| CPU only | `uv pip install . --torch-backend=cpu` |
| CUDA 12.6 | `uv pip install . --torch-backend=cu126` |
| CUDA 12.8 | `uv pip install . --torch-backend=cu128` |
| CUDA 13.0 | `uv pip install . --torch-backend=cu130` |
| Select automatically for OS and driver | `uv pip install . --torch-backend=auto` |

[uv PyTorch installation guide](https://docs.astral.sh/uv/guides/integration/pytorch/)

## Install with pip

```bash
python3 -m venv .venv
source .venv/bin/activate
```

First install PyTorch from the index for your environment. Choose one of these examples, then install the project:

```bash
# CUDA 12.8
python -m pip install 'torch==2.10.0' --index-url https://download.pytorch.org/whl/cu128
```

```bash
# CPU only
python -m pip install 'torch==2.10.0' --index-url https://download.pytorch.org/whl/cpu
```

```bash
python -m pip install .
```

For CUDA 12.6 or 13.0, select a wheel that supports your Python, OS, and driver. Prebuilt CUDA PyTorch packages install the CUDA runtime as a dependency. See [PyTorch package versions](https://pytorch.org/get-started/previous-versions/) · [NVIDIA driver compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/why-cuda-compatibility.html).

Check the installed PyTorch version, CUDA build, and GPU availability:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

For a CUDA build, if the final value is `False`, check the driver and available GPU. A CPU-only build prints `None` and `False`.

## Environment used to create the pretrained models

| Item | Environment |
| --- | --- |
| OS and GPU | Ubuntu 22.04.5 LTS, Linux x86-64, NVIDIA GeForce RTX 4090 |
| Python and PyTorch | CPython 3.10.14, PyTorch 2.10.0+cu128 |
| CUDA Runtime and cuDNN | 12.8.90, 9.10.2.21 |
| NumPy, OpenCV, PyYAML | 2.2.6, 4.14.0.94 (headless), 6.0.3 |

See [Stage 1](stage1.md), [Stage 2](stage2.md), and [Stage 3](stage3.md) for fixed image and update counts. The table below gives observed storage sizes for saved full datasets. These measurements do not guarantee total storage requirements on another system; use them to plan dataset and checkpoint locations.

| Item | Observed size | Contents |
| --- | ---: | --- |
| COCO train2014 ZIP | 13.51 GB | Compressed archive; separate from extracted images during download. |
| COCO annotation ZIP | 0.253 GB | Response size of compressed archive. Extracted annotation size was not measured; allow additional space. |
| Extracted COCO train2014 | 13.50 GB | 82,783 JPEGs. ZIP and extracted files coexist during safe extraction. |
| Full Stage 3 pseudo-label example | 0.996 GB | Outputs for 82,118 images. Different weights and settings were used, so this does not guarantee current output size. |
| Full Synthetic Shapes | 0.472 GB | 66,000 training, 1,320 validation, and 3,300 test images and labels. |
| Stage 1 / 2 training checkpoints | 10.3–11.4 MB each | Observed `.pt` examples including optimizer state. |
| Stage 3 checkpoints | 15.8 MB each; 1.58 GB for 101 | Observed `.pt` examples including optimizer state, saved every 1,000 updates from 0 through 100,000. |

Sizes are rounded to decimal units. The COCO image ZIP and extracted images alone require about 27.01 GB at the same time. Also allow space for annotation archives and extracted files, pseudo-labels, synthetic shapes, retained checkpoints, logs, and temporary files. The Stage 3 teacher example used a different generating weight, so allow extra space before generating the current teachers. If using directories on separate filesystems, check available space for both download cache and extraction destination. Runtime varies with image size, point density, GPU, and worker count. See [partial teacher-generation timings](benchmarks/comparison.md#teacher-generation-time).

## Verified environment combinations

Model loading and inference, and small CPU runs of teacher generation, training, and evaluation, were checked on Ubuntu 22.04.5 LTS (x86-64).

| Install method | Python | PyTorch | NumPy |
| --- | --- | --- | --- |
| uv, CPU only | 3.10.14 | 2.9.1+cpu | 2.0.2 |
| uv, default index | 3.12.16 | 2.16.0 (CUDA 13.2 build) | 2.5.5 |
| uv, automatic selection | 3.13.18 | 2.16.0+cu132 | 2.5.5 |
| uv, CUDA 12.6 | 3.11.18 | 2.10.0+cu126 | 2.4.6 |
| uv, CUDA 12.8 | 3.10.14 | 2.10.0+cu128 | 2.2.6 |
| uv, CUDA 13.0 | 3.12.16 | 2.10.0+cu130 | 2.5.5 |
| venv and pip, CPU only | 3.11.18 | 2.16.0+cpu | 2.4.6 |

The CUDA builds listed above were verified for installation and CPU execution.
