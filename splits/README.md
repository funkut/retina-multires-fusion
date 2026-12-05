# Data splits used in the paper

Each `FKO_v7` run writes the folds it used to `results/FKO_v7/<run>/splits.json`. The files below are copies from the runs reported in the paper; the notebooks regenerate identical splits (seed 42); these copies are provided for reference and for use with other code.

| File | Source run | Content |
|---|---|---|
| `reta_splits.json` | `results/FKO_v7/full_reta_s2_r0/splits.json` | RETA, 54 images, six folds (train / validation / test indices) |
| `fives_splits.json` | `results/FKO_v7/full_fives_s2_r0/splits.json` | FIVES, 480 train / 120 validation / 200 official test |
| `fives1024_splits.json` | `results/FKO_v7/full_fives1024_s2_r0/splits.json` | FIVES downsampled to 1024², same split |
