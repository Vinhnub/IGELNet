# IGELNet: Illumination-Guided Mamba with Edge-Modulated Lightweight Cross-Attention for Low-Light Image Enhancement

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-orange.svg)](https://pytorch.org/)

Official implementation of **IGELNet**, a low-light image enhancement (LLIE) framework built on HVI color-intensity decoupling (`net/igelnet.py`, class `CIDNet`). It combines **Edge-Modulated Lightweight Cross-Attention (`Edge_Guided_I_LCA`)** for structure-aware illumination restoration with **Illumination-Guided Mamba (`IG_Mamba`)** for linear-complexity global color modeling.

---

## Contents
- [1. Architecture](#1-architecture)
- [2. Pretrained Models & Benchmarks](#2-pretrained-models--benchmarks)
- [3. Repository Structure](#3-repository-structure)
- [4. Installation](#4-installation)
- [5. Quick Start: Single-Image Inference](#5-quick-start-single-image-inference)
- [6. Dataset Preparation & Training](#6-dataset-preparation--training)
- [7. Batch Evaluation, Metrics & Profiling](#7-batch-evaluation-metrics--profiling)
- [8. Citation & Acknowledgements](#8-citation--acknowledgements)

---

## 1. Architecture

![IGELNet Architecture](pic/Main%20Pipeline.png)

### Key Highlights
- **HVI Color-Intensity Decoupling ([`net/HVI_transform.py`](net/HVI_transform.py)):** Converts RGB inputs into chrominance (`HV`) and intensity (`I`) branches so brightness enhancement and color restoration are learned separably.
- **Structural Edge Extractor ([`net/edge_filter.py`](net/edge_filter.py)):** Applies Gaussian blur pre-filtering followed by Sobel-X, Sobel-Y, and Laplacian filters fused via a learnable $1\times 1$ convolution and Min-Max + Sigmoid priority mapping.
- **Edge-Guided Cross-Attention ([`net/Edge_LCA.py`](net/Edge_LCA.py)):** `Edge_Guided_I_LCA` modulates $Q$ and $K$ with $(1 + \text{edge\_scale} \cdot \text{edge})$, computes transposed channel cross-attention ($I$ as Query; $HV$ as Key/Value), and applies spatial edge gating at the output to suppress dark-region noise.
- **Illumination-Guided Mamba ([`net/IG_Mamba.py`](net/IG_Mamba.py)):** Performs a 4-directional 2D selective scan on `HV` features while the refined `I` branch dynamically modulates SSM step size $\Delta$ and output projection $C$ via `i_delta_mod` and `i_c_mod`. Automatically uses `mamba_ssm` CUDA kernels when available and falls back to Pure-PyTorch on Windows/CPU.
- **Multi-Objective Loss ([`loss/losses.py`](loss/losses.py)):** Optimizes both RGB and HVI outputs using $\mathcal{L}_1$, SSIM, VGG19 perceptual, Edge, and Dark-Focused Spatial Gradient Loss (`DarkFocusedGradientLoss` / `LSGD`), with optional warmup/transition scheduling (`--number_warmup_epoch`, `--number_transition_epoch`).

---

## 2. Pretrained Models & Benchmarks

Checkpoints and training logs are included under `pretrained_models/` (best logged validation metrics across `metrics*.md`):

| Dataset | Checkpoints (`pretrained_models/`) | Standard (PSNR / SSIM / LPIPS) | GT-Mean (PSNR / SSIM / LPIPS) |
| :--- | :--- | :---: | :---: |
| **LOLv1** | `LOLv1/{best_PSNR, best_SSIM, best_LPIPS}.pth` | `24.78` / `0.8641` / `0.0804` | `28.12` / `0.8820` / `0.0739` |
| **LOLv2-Real** | `LOLv2_Real/{best_PSNR, best_SSIM, best_LPIPS}.pth` | `24.33` / `0.8687` / `0.1263` | `28.03` / `0.8860` / `0.1195` |
| **LOLv2-Syn** | `LOLv2_Syn/{best_PSNR, best_SSIM_LPIPS}.pth` | `26.10` / `0.9422` / `0.0407` | `30.12` / `0.9511` / `0.0372` |
| **Unpaired** | `Unpaired/best_NIQE.pth` | For DICM, LIME, MEF, NPE, VV | — |

---

## 3. Repository Structure

```text
IGELNet/
├── net/                    # Network architectures & modules
│   ├── igelnet.py          # [Main] IGELNet (CIDNet with Edge_Guided_I_LCA + IG_Mamba)
│   ├── IG_Mamba.py         # 4-way Illumination-Guided Mamba (CUDA + PyTorch fallback)
│   ├── Edge_LCA.py         # Edge-Modulated Lightweight Cross-Attention
│   ├── edge_filter.py      # EdgeExtractor (Gaussian + Sobel X/Y + Laplacian)
│   ├── HVI_transform.py    # RGB <-> HVI color space conversion
│   ├── CIDNet_base.py      # Baseline HVI-CIDNet & related variants (CIDNet.py, etc.)
│   └── ...                 # Ablation & helper modules (CIDNet_ablation.py, standard_mamba.py)
├── data/                   # Dataloaders, LR schedulers, and CLI options (options.py)
├── loss/                   # L1, SSIM, VGG19 perceptual, Edge, LSGD, Exposure, NIQE utils
├── pretrained_models/      # Pretrained checkpoints and metric logs
├── pic/                    # Pipeline diagrams and visual comparison figures
├── train.py                # Single-GPU training script
├── train_ddp.py            # Multi-GPU DDP training script
├── infer_single.py         # Single-image inference script with dataset presets
├── eval.py                 # Batch evaluation script
├── measure.py              # Full-reference metrics (PSNR, SSIM, LPIPS)
├── measure_niqe_bris.py    # No-reference metrics (NIQE, BRISQUE)
├── net_test.py             # Parameter, FLOPs, and latency profiler
├── app.py                  # Gradio demo UI
└── requirements.txt        # Python package dependencies
```

---

## 4. Installation

1. **Create environment & install PyTorch** (matching your CUDA version):
   ```bash
   conda create -n igelnet python=3.10 -y
   conda activate igelnet
   # Example for CUDA 13.x (adjust index URL for your CUDA toolkit)
   pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 --index-url https://download.pytorch.org/whl/cu130

   ```
2. **Optional Mamba CUDA acceleration (Linux):**
   ```bash
   pip install causal-conv1d>=1.2.0 mamba-ssm>=2.0.0
   ```
   > On Windows or environments without `mamba_ssm`, `net/IG_Mamba.py` automatically falls back to a Pure-PyTorch selective scan implementation.
3. **Install remaining dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   > Note: `requirements.txt` pins `torch==1.13.1` / `torchvision==0.14.1`. If using PyTorch 2.x (recommended for `mamba-ssm`), keep your PyTorch 2.x installation aligned and install the remaining packages.

---

## 5. Quick Start: Single-Image Inference

Use [`infer_single.py`](infer_single.py) to enhance any image using the included presets in `pretrained_models/` or a custom checkpoint:

```bash
# Built-in dataset presets (automatically selects pretrained_models/<Dataset>/best_*.pth)
python infer_single.py -i path/to/low.png --lol
python infer_single.py -i path/to/low.png --lol_v2_real
python infer_single.py -i path/to/low.png --lol_v2_syn
python infer_single.py -i path/to/low.png --unpaired

# Custom checkpoint, output path, brightness/gamma tuning, or CPU mode
python infer_single.py -i path/to/low.png -o ./output/result.png -w pretrained_models/LOLv1/best_PSNR.pth --alpha 1.0 --gamma 1.0
python infer_single.py -i path/to/low.png --unpaired --cpu
```

---

## 6. Dataset Preparation & Training

### Dataset Layout
Organize datasets under `dataset/` (or override paths via `--data_train_*`, `--data_val_*`, `--data_valgt_*`, or edit [`data/options.py`](data/options.py)):

```text
dataset/
├── LOL/
│   ├── LOLv1/{train/{low,high}, test/{low,high}}
│   ├── LOLv2-real/{Train/{Low,Normal}, Test/{Input,GT}}
│   └── LOLv2-synthetic/{Train/{Low,Normal}, Test/{Input,GT}}
└── UnPair/{DICM, LIME, MEF, NPE, VV}
```

### Training Commands
Both [`train.py`](train.py) and [`train_ddp.py`](train_ddp.py) import `net.igelnet.CIDNet` by default:

```bash
# Single-GPU training
python train.py --dataset lol_v1 --cropSize 256 --batchSize 4 --lr 1e-4 --nEpochs 1000 --snapshots 5 \
  --data_train_lol_v1 ./dataset/LOL/LOLv1/train \
  --data_val_lol_v1 ./dataset/LOL/LOLv1/test/low \
  --data_valgt_lol_v1 ./dataset/LOL/LOLv1/test/high/

# Multi-GPU DDP training (e.g., 2 GPUs)
torchrun --nproc_per_node=2 train_ddp.py --dataset lolv2_real --cropSize 400 --batchSize 4 --dark_focus True \
  --number_warmup_epoch 5 --number_transition_epoch 10
```

### Key Training Arguments ([`data/options.py`](data/options.py))

| Argument | Default | Description |
| :--- | :---: | :--- |
| `--dataset` | `lol_v1` | `lol_v1`, `lolv2_real`, `lolv2_syn`, `lol_blur`, `SID`, `SICE_mix`, `SICE_grad`, `fivek`, `small` |
| `--batchSize` / `--cropSize` | `1` / `384` | Training batch size per GPU and random crop size |
| `--nEpochs` / `--lr` | `1000` / `1e-4` | Total epochs and initial Adam learning rate |
| `--snapshots` | `10` | Checkpoint & validation interval (saved to `./weights/train/epoch_*.pth`) |
| `--dark_focus` | `True` | Prioritizes underexposed regions in `IG_Mamba` and `LSGD` loss |
| `--HVI_weight` / `--L1_weight` | `1.0` / `1.0` | Weights for HVI branch loss and L1 MAE pixel loss |
| `--D_weight` / `--E_weight` | `0.5` / `50.0` | Weights for SSIM structural loss and Edge loss |
| `--P_weight` / `--LSGD_weight` | `0.01` / `1.0` | Weights for VGG19 perceptual loss and Dark-Focused Spatial Gradient loss |
| `--number_warmup_epoch` / `--number_transition_epoch` | `0` / `0` | Warmup and linear ramp epochs for `Edge` and `LSGD` losses |
| `--gamma` / `--start_epoch` | `False` / `0` | Random gamma augmentation and epoch index to resume from |

---

## 7. Batch Evaluation, Metrics & Profiling

- **Batch inference ([`eval.py`](eval.py)):** Supports `--lol`, `--lol_v2_real`, `--lol_v2_syn`, `--unpaired` (`--DICM`, `--LIME`, `--MEF`, `--NPE`, `--VV`), etc. Before running, ensure the model import is set to `from net.igelnet import CIDNet` and verify the local dataset/checkpoint paths in `eval.py`.
- **Full-reference metrics ([`measure.py`](measure.py)):** Computes PSNR, SSIM, and LPIPS (`--lol`, `--lol_v2_real`, `--lol_v2_syn`, optional `--use_GT_mean`). Verify `im_dir` and `label_dir` in `measure.py` match your output and ground-truth directories.
- **No-reference metrics ([`measure_niqe_bris.py`](measure_niqe_bris.py)):** Computes NIQE and BRISQUE; requires a dataset flag (`--DICM`, `--LIME`, `--MEF`, `--NPE`, or `--VV`). Verify `im_dir` in `measure_niqe_bris.py` before running.
- **Complexity profiling ([`net_test.py`](net_test.py)):** Reports parameters, FLOPs ($1\times 3\times 256\times 256$), and latency (update its import to `from net.igelnet import CIDNet` to profile IGELNet).

---

## 8. Citation & Acknowledgements

If you find this work helpful, please consider citing:

```bibtex
@article{igelnet2026,
  title={IGELNet: Illumination-Guided Mamba with Edge-Modulated Lightweight Cross-Attention for Low-Light Image Enhancement},
  author={Vinh Nub and Collaborators},
  journal={arXiv preprint},
  year={2026}
}
```

This codebase builds upon [HVI-CIDNet](https://github.com/Fediory/HVI-CIDNet). We thank the authors for releasing their implementation.
