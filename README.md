# ***Black hole spectroscopy: beyond quasinormal modes***: GW250114 analysis

This repo contains the notebook that reproduces the GW250114 results of ***Black hole spectroscopy: beyond quasinormal
modes***. The fits use [`ringdown`](https://github.com/maxisi/ringdown) with the direct wave (DW) added, in the fork
[`SeppeStaelens/ringdown`](https://github.com/SeppeStaelens/ringdown/tree/dw-paper-v1) (tag `dw-paper-v1`).

- `GW250114_direct_wave.ipynb`: data, noise, fits and figures.
- `dw_figures.py`: plotting functions for the paper figures.
- `stylesheet.mplstyle`: figure style (uses LaTeX).

## Setup

```
conda env create -f environment.yml
conda activate gw250114-dw
```

This installs the `ringdown` fork directly from GitHub, pinned to the tag used for the paper. Note that the fork of
`ringdown` differs slightly from the one 
[Richard's repository](https://github.com/Richardvnd/direct_waves_modelling/tree/main) 
with the NR results uses: the fork used here is based on a slightly more recent version.

## Run time

About 4.5 h on a laptop (Apple M3, 4 chains in parallel). Fits are saved to `results/` and loaded on later runs.

## Reproducibility

All fits use the same seed as the paper. With `environment.yml` on Apple silicon, the notebook should reproduce the 
paper's samples. Other set-ups may give different samples of the same posteriors, so results agree with the paper up to 
sampling noise.

## Data

Downloaded by the notebook into `data/` on first run:

- **Strain**: 16 kHz Hanford and Livingston data from [GWOSC](https://gwosc.org) (2 × ~160 MB).
- **IMR remnant**: the NRSur7dq4 samples of the GWTC-5.0 parameter-estimation release,
  [doi:10.5281/zenodo.20348006](https://doi.org/10.5281/zenodo.20348006) (1.7 GB).

## Citation

If you use this code, please cite the paper:

```bibtex
@article{Dyer:2026ssw,
    author = "Dyer, Richard and Moore, Christopher J. and Staelens, Seppe J.",
    title = "{Black hole spectroscopy: beyond quasinormal modes}",
    eprint = "2612.31193",
    archivePrefix = "arXiv",
    primaryClass = "gr-qc",
    month = "12",
    year = "2026"
}
```

You may also want to cite the light-ring direct-wave model it builds on, arXiv:2610.25176, and `ringdown`
([Isi & Farr 2021](https://arxiv.org/abs/2107.05609)).
