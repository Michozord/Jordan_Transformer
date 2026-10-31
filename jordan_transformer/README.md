# Jordan Transformer experiments

Code for the paper *An Encoder-Transformer Architecture for Recognition of the
Jordan Structure of a Matrix*. Run every script from the repository root, so
that the package imports and relative paths resolve:

```powershell
.\venv\Scripts\python.exe -m jordan_transformer.<script>
```

Without arguments the scripts use the sizes and dimensions of the paper; see
`--help` of each script for the options (seed, dimensions, sizes).

## Layout

- `jordan.py`: the library. It contains the data generation (Eq. (10)), the
  model input (powers computed per batch), the labels L = m_gen ≤ m_* ≤ U with
  the uniform interval targets on [L, U], the model (`JordanNet`), training
  with the squared EMD loss, evaluation, and the shared paths and constants.
  The labels are described in `plans/2026-10-12_certified_interval_targets.md`
  and `plans/2026-10-24_baselines_and_final_experiments.md` (local only).
- `make_data.py`: generates and stores the training, validation and test sets
  (CPU only, in parallel).
- `baselines.py`: the two classical baselines computed from A alone, the
  numerical rank of the powers and the greedy staircase, with the tolerance
  tuned on the validation sets. `check_baselines.py` runs their correctness
  checks (about 10 s).
- `certify.py`: the certified numerical algorithm L_A ≤ m_* ≤ U_A (not used
  by the experiments; plan `plans/2026-10-17_certified_algorithm_and_hybrid.md`).
  `check_certify.py` runs its sanity checks.
- `checkpoints/`, `results/`: written by the scripts (redirect both with the
  environment variable `JORDAN_OUTPUT_DIR`, e.g. one directory per seed).
  `results/` is not tracked by git.
- `data/`: the stored data sets (redirect with `JORDAN_DATA_DIR`); not tracked.
- Figures are written to `latex/images/`.

## Pipeline

1. Data (CPU): `make_data --kind test`, `--kind oplus`, `--kind val`, and
   `--kind train --seeds 0 1 2 3 4`. Files `data/{train_s{s},val,test}_d{d}[_pad{d1}].npz`.
2. For every seed s (GPU), with `JORDAN_OUTPUT_DIR=runs/seed{s}`:

   | Step | Script | Paper | Output |
   |------|--------|-------|--------|
   | 1 | `train_from_scratch --seed s` | Sec. 3.3, Phase 1 | `checkpoints/model_jordan.pth`, `results/history_phase1.csv` |
   | 2 | `test` | Sec. 4.1, Tables 2–3 | `results/results_{d}.csv` for the Phase 1 dimensions |
   | 3 | `train_and_test_additional_dimensions --seed s` | Sec. 3.3, Phase 2, Tables 2–3 | `checkpoints/model_jordan_modified.pth`, `results/history_phase2_{d}.csv`, `results/results_{d}.csv` |
   | 4 | `test_oplus` | Sec. 4.1, Table 4 | `results/results_oplus_{d2}_{d1}.csv` |

3. Baselines (CPU): `baselines --out runs/baselines`, the same CSV layout.
4. `make_tables --runs runs/seed0 ... runs/seed4 --baselines runs/baselines
   --out runs/tables`: complete LaTeX tables (mean over seeds, std, network
   vs baselines). `plot_baseline --runs ... --baselines ...`: Fig. 4.

Other scripts:

| Script | Paper | Output |
|--------|-------|--------|
| `test_segre` | Sec. 4.2, Table 5 | `results/results_segre.csv` and printed metrics |
| `plot_target` | Fig. 2 | `latex/images/j8_target_eample.pdf` |
| `plot_inspection` | Fig. 5 | `latex/images/j8_attention.pdf` |

Sanity checks, which are quick to run:

- `check_baselines` checks the baselines and the labels.
- `check_parameter_counts` checks the formulas of Table 1.
- `experiment_small` trains and tests the model on d = 4 and 8 only (2
  seeds). It is used to try architecture changes cheaply before a full rerun.
  Its outputs go to `results/small_campaign/<RUN_NAME>/`.
- `check_frozen_transformer` checks that Phase 2 left every Phase 1 parameter
  unchanged: the Transformer, the LayerNorm, and the Phase 1 encoders and
  heads.

GPU support is selected by `jordanutils.get_device()`: DirectML first, then
CUDA, then CPU. The network input is set by the environment variables
`JORDAN_INPUT` (`schur` or `raw`) and `JORDAN_POWERS` (`single` or `double`;
the final experiments use `double`, see the plan of 2026-10-24); see
`jordan.py`. `make_data` and `baselines` use `JORDAN_WORKERS` processes (or
`--workers`) and must be started as modules (Windows needs the
`if __name__ == "__main__"` guard).
