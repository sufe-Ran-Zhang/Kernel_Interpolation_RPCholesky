# Matern kernel: Genz oscillatory target

640 constructions: iid, RPCholesky, P-greedy M=4096/8192; n=128,256,512,1024; 40 repetitions. Kernel nu=5/2, ell=0.4 on [0,1]^5; target cos(pi/2+pi*sum(x)). The first 2^15 ordinary five-dimensional Sobol points estimate relative L2 errors. Table 1 uses seconds.

## Contents

- `run.py`: standalone entry point for a fresh run into a new directory.
- `verify.py`: checksum, saved-result, and optional seed-replay checks.
- `render.py`: regenerate local figures and tables from saved results.
- `results/`: unchanged published raw nodes, error records, protocols, and summaries.
- `figures/`: the corresponding published figure and display statistics; fixed-target experiments also include `table.tex`.
- `provenance/`: original numerical validation and measurement context.

All three experiments import the single `../rpcholesky_core.py`. Shared
interpolation/P-greedy helpers and fixed-target orchestration also reside one
level above. Each experiment has its own entry points and results; no run of
another experiment or old dated directory is required.

## Commands

Run from the manuscript directory after installing `experiments/requirements.txt`:

    python -B experiments/matern/verify.py
    python -B experiments/matern/verify.py --replay
    python -B experiments/matern/render.py
    python -B experiments/matern/run.py --output NEW_OUTPUT_DIRECTORY

`render.py --output DIRECTORY` writes to a separate destination. Rendering
reads saved data and does not edit the manuscript or its top-level figures.
`--replay` checks representative original seeds without writing results.
`run.py --smoke --output NEW_OUTPUT_DIRECTORY` performs a small software check;
its measurements are not paper data. A fresh run refuses an existing output
directory and cannot overwrite this folder's `results/`.

The frozen records retain their original path strings, hashes and dates as
historical provenance. These strings are not runtime dependencies. See
`../REORGANIZATION.json` for the verified relocation map. The original timings
are unchanged and remain specific to the original machine/session. No full
experiment was rerun during this reorganization.
