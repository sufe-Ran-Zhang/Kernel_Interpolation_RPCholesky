# Green kernel: convergence experiment

100 independent RP paths, maximum n=2048, 14 checkpoints; uniform iid and exact P-greedy controls. The original Green kernel and diagonal-weighted sampling law are retained. Internal unit-diagonal scaling allows the same RP core to be used. Errors are evaluated by the exact gap formula. No construction-time comparison is reported for this experiment.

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

    python -B experiments/green/verify.py
    python -B experiments/green/verify.py --replay
    python -B experiments/green/render.py
    python -B experiments/green/run.py --output NEW_OUTPUT_DIRECTORY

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

The default is the current 2048-node, 100-repetition design. The historical
32768-node dataset and specialized interval sampler are retained only in the
external pre-cleanup backup, not as active dependencies.
