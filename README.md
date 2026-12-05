# Learned per-pixel fusion of two resolutions for retinal vessel segmentation

Code for the paper

> F. Kutlu Onay. *A Learned Per-Pixel Weight for Fusing Two Resolutions in Retinal Vessel Segmentation: Effects on Overlap, Connectivity and Thin Vessels across Backbones.* Submitted to *Computerized Medical Imaging and Graphics*, 2026.

A segmentation network is applied to a fundus image twice, at half and at full resolution. A small fusion head (5,105 parameters), trained after the network has been frozen, predicts a weight α for every pixel from the two probability maps and their absolute difference, and the fused map is α·p_full + (1 − α)·p_low. The repository contains everything needed to train the backbones and heads, reproduce every table and figure of the paper and its Supplementary material, and run the statistical analyses.

## Contents

| Notebook | What it does | Paper |
|---|---|---|
| `FKO_v7.ipynb` | Trains the backbones (U-Net, U-Net_thin, U-Net_wide, ResNet-34 U-Net) and both fusion heads; selects thresholds on validation images; evaluates all rules; runs the planned comparisons P1–P11 | Tables 4, 6–8; Fig. 2; Suppl. S2, S7 |
| `FKO_v8.ipynb` | Break analysis of the vessel tree (gaps, breaks, components) with comparisons B1–B5 | Table 5; Fig. 3; Suppl. S2 |
| `FKO_v9.ipynb` | Feature-based fusion head (Tao et al. style) under identical training; comparisons T1–T4 | Section 5.4; Suppl. S6 |
| `FKO_v10.ipynb` | Ablation of the fusion head (inputs, receptive field, resolution, logits, thin-vessel weight) | Suppl. S5 |
| `FKO_ince.ipynb` | Thin-vessel recall for radius thresholds r_t = 1–4 without retraining | Suppl. S4 |
| `FKO_tohum.ipynb` | Training-seed robustness (three seeds), seed-averaged tests and two-level bootstrap | Suppl. S3 |
| `FKO_v11.ipynb` | Headroom analysis: two-pass oracle, available gain and the share realised by each rule | Discussion |
| `FKO_v12.ipynb` | Pre-registered pilot: fusion head trained only on pixels where the two passes disagree | Discussion |
| `FKO_figures.ipynb`, `FKO_examples.ipynb` | Paper figures and the selection of qualitative examples | Figs. 2–5; Suppl. S1 |
| `scripts/overview_schematic.py` | Method overview schematic (synthetic vessel tree) | Fig. 1 |
| `scripts/thin_threshold_figure.py` | Thin-threshold figure from the `FKO_ince` outputs | Suppl. Fig. S3 |

The notebooks are self-contained: each one installs missing packages, finds the data, and writes its results to `results/<notebook version>/<run name>/`. Markdown cells, comments and printed output are in Turkish; all settings are explained below in English.

## Installation

Python 3.11 and an NVIDIA GPU are recommended (all results were produced on a GeForce GTX 1650 with 4 GB).

```bash
pip install -r requirements.txt
# PyTorch with CUDA 12.1, as used in the paper:
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

## Data

Both datasets are public; download them from their original sources.

- **RETA** (Lyu et al., *Scientific Data* 9:397, 2022, https://doi.org/10.1038/s41597-022-01507-y). We use the 54 images whose vessel masks are public, at 1024 × 1024.
- **FIVES** (Jin et al., *Scientific Data* 9:475, 2022, https://doi.org/10.1038/s41597-022-01564-3; data: https://doi.org/10.6084/m9.figshare.19688169). We use the official 600/200 split at 2048 × 2048.

Expected layout (the notebooks search below `BASE_DIR`):

```
<BASE_DIR>/
├── reta/                       # RETA workspace; results and caches are written here
│   └── images/train/
│       ├── img/                IDRiD_XX.jpg
│       ├── vessel/             IDRiD_XX_vessel.png
│       └── mask/               IDRiD_XX_mask.png
└── fives/data/FIVES/
    ├── train/{Original, Ground truth}/
    └── test/{Original, Ground truth}/
```

## Running the experiments

Every notebook has one settings cell at the top; change only that cell.

| Setting | Meaning |
|---|---|
| `DATASET` | `"RETA"`, `"FIVES"` or `"FIVES1024"` (FIVES downsampled to 1024², the resolution control) |
| `BASE_DIR` | Folder that contains `reta/` and `fives/` |
| `BACKBONES` | Any of `"unet"`, `"unet_w"` (thin-weighted), `"unet_big"` (wide), `"resnet34"` (ImageNet-pretrained encoder) |
| `RUN_SEED` | Training seed (0 for the main runs; 1 and 2 for the seed repeats). The data split does not change. |
| `RUN_TAG` | Suffix of the run folder; `"resnet34"` is used for the pretrained backbone so that its runs do not overwrite the U-Net runs |
| `QUICK` | `True` runs a small subset for a code check |
| `PREPARE_ONLY` | `True` prepares thin-vessel masks and training caches on the CPU and stops |
| `REQUIRE_GPU`, `GPU_ID` | Stop if no GPU is found; select a GPU |

Order used for the paper:

1. `FKO_v7` with `DATASET = "RETA"`, `"FIVES"` and `"FIVES1024"` (U-Nets), and with `BACKBONES = ("resnet34",)`, `RUN_TAG = "resnet34"` on RETA and FIVES.
2. `FKO_v8`, `FKO_v9`, `FKO_v10`, `FKO_ince` on the same runs (no backbone retraining; they load the saved models and thresholds).
3. Seed repeats: `FKO_v7` and `FKO_v9` with `RUN_SEED = 1` and `2` (RETA: `unet`, `unet_w`; FIVES: `unet`), then `FKO_tohum`.
4. `FKO_v11` and `FKO_v12` on the same runs.
5. `FKO_figures` and `FKO_examples`.

Approximate times on a GTX 1650: one U-Net backbone 15–22 min, one ResNet-34 U-Net 38–43 min, one fusion head 80–100 s; a complete RETA run of `FKO_v7` with three U-Nets about 5 h, FIVES about 4 h.

## Reproducibility notes

- Folds (RETA: six-fold cross-validation, fold k tests, fold k+1 validates) and the FIVES validation split (120 of the 600 training images, stratified by disease group) are generated deterministically with seed 42 and saved as `splits.json` in each run folder. Copies of the splits used in the paper are in `splits/`.
- Every threshold is chosen on validation images only. Planned comparisons were fixed before the experiments; the decision rules of `FKO_v11` and `FKO_v12` were recorded before their results were seen.
- cuDNN autotuning and mixed precision are not bit-exact; repeated evaluations of the same models changed test measures by at most 0.1 percentage points on RETA and 0.4 on FIVES.
- In the paper, the RETA seed-0 weights of the plain U-Net were produced by an earlier version of this pipeline with the same architecture and training recipe. `FKO_v7` retrains them by default (`REUSE_V5 = False`); results agree within the run-to-run variation reported in the paper.

## Trained weights

The trained backbones and fusion heads of all runs reported in the paper are attached to the GitHub release of this repository. Unpack them into `<BASE_DIR>/reta/results/` so that the analysis notebooks (`FKO_v8` onwards) can be run without retraining.

## License and citation

Code: MIT License (see `LICENSE`). The datasets are subject to their own licences. If you use this code, please cite the paper (see `CITATION.cff`).

Contact: Funda Kutlu Onay, Amasya University, funda.kutlu@amasya.edu.tr
