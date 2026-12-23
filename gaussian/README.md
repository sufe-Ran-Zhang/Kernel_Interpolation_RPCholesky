# Gaussian kernel: disconnected Smile domain

1200 constructions: iid, RPCholesky, P-greedy M=2048/4096, CVS with 10/50 Gibbs sweeps; n=16,24,32,48,64; 40 repetitions. The target is exp(-(x1-0.1)^2-x2^2/2). The first 2^15 ordinary three-dimensional Sobol points are mapped to the disconnected domain. Table 2 uses milliseconds, converted from the raw seconds. Gaussian CVS uses the same RP initializer and conditional core.

New runs use `ell=0.31` from `config.json` for node selection and interpolation,
including the RP initializer and all Gibbs updates for CVS. The original
`results/` and `figures/` use `ell=0.30`. Each saved run records its own length
scale in `PROTOCOL.json`, which verification and re-evaluation use.

## Contents

- `run.py`: standalone entry point for a fresh run into a new directory.
- `verify.py`: checksum, saved-result, and optional seed-replay checks.
- `render.py`: regenerate local figures and tables from saved results.
- `results/` contains the original data at `ell=0.30`.
- `results_ell031/` contains the new run at `ell=0.31`.
- `summary_ell031.csv` lists the relative error and construction time in milliseconds for each method and node count.
- `figures/`: the corresponding published figure and display statistics; fixed-target experiments also include `table.tex`.
- `provenance/`: original numerical validation and measurement context.

All three experiments import the single `../rpcholesky_core.py`. Shared
interpolation/P-greedy helpers and fixed-target orchestration also reside one
level above. Each experiment has its own entry points and results; no run of
another experiment or old dated directory is required.

## Commands

Run from the manuscript directory after installing `experiments/requirements.txt`:

    python -B experiments/gaussian/verify.py
    python -B experiments/gaussian/verify.py --replay
    python -B experiments/gaussian/verify.py --data experiments/gaussian/results_ell031 --replay
    python -B experiments/gaussian/render.py
    python -B experiments/gaussian/run.py --output NEW_OUTPUT_DIRECTORY

`render.py --output DIRECTORY` writes to a separate destination. Rendering
reads the original `results/` data and does not edit the manuscript or its top-level figures.
`--replay` checks representative original seeds without writing results.
`run.py --smoke --output NEW_OUTPUT_DIRECTORY` performs a small software check;
its measurements are not paper data. A fresh run refuses an existing output
directory and cannot overwrite this folder's `results/`.

The frozen records retain their original path strings, hashes and dates as
historical provenance. These strings are not runtime dependencies. See
`../REORGANIZATION.json` for the verified relocation map. The original timings
are unchanged and remain specific to the original machine/session. No full
experiment was rerun during this reorganization.

`sampling.py` deliberately preserves the historical five-coordinate random
number consumption for iid/greedy candidates, so their seed replay remains
exact. This is separate from `quadrature.py`, whose Sobol input is three-dimensional.
