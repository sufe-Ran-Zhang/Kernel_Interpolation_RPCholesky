# Kernel Interpolation with Continuous Randomly Pivoted Cholesky

| Folder | Paper output | Preserved current data |
|---|---|---|
| `green/` | Figure 1, Section 4.2 | 100 RP paths to 2048 nodes; iid and exact P-greedy controls |
| `matern/` | Figure 2 and Table 1 | 640 constructions, four settings, 40 repetitions |
| `gaussian/` | Figure 3 and Table 2 | 1200 constructions, six settings, 40 repetitions |

Each folder contains its own runnable code, results, figure outputs, and
instructions. There are no execution dependencies on previous experiments,
pilots, alternative targets, retired samplers, or dated archive directories.

The only shared implementation files are:

- `rpcholesky_core.py`: the byte-identical compiled core used in all three experiments.
- `interpolation.py`: the necessary interpolation and finite P-greedy helpers, extracted without numerical changes from the original MIT-licensed snapshot.
- `fixed_target.py`: orchestration and error estimation for the two fixed-target experiments.
- `audit.py`: common read-only validation.

`requirements.txt` records the environment dependencies. `LICENSE` retains the
original license. `REORGANIZATION.json` maps every relocated result to its
original hash and records extracted function provenance.

Install dependencies with `python -m pip install -r experiments/requirements.txt`.
Run `python -B verify_experiments.py --replay` from the manuscript directory to
verify all three experiments. See each folder's README for individual commands.

This cleanup does not change the manuscript, figures, node sets, error values,
or reported timings. The old files were backed up outside the active package
before removal; that backup is not needed to use this package.
