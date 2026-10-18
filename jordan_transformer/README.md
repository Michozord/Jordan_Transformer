# Jordan Transformer experiments

Code for the paper *An Encoder-Transformer Architecture for Recognition of the
Jordan Structure of a Matrix*. Run every script from the repository root, so
that the package imports and relative paths resolve:

```powershell
.\venv\Scripts\python.exe -m jordan_transformer.<script>
```

The scripts take no command-line arguments. Seeds, dataset sizes and other
settings are constants at the top of each script.

## Layout

- `jordan.py`: the library. It contains the data generation (Eq. (10)), the
  model input (powers computed per batch), the certified label bounds
  L ≤ m_* ≤ U with the uniform interval targets, the model (`JordanNet`), training with the squared EMD
  loss, evaluation, and the shared paths and constants. The label bounds are
  described in `plans/2026-10-12_certified_interval_targets.md` (local only).
- `certify.py`: the certified numerical algorithm, L_A <= m_* <= U_A computed
  from the matrix alone (plan `plans/2026-10-17_certified_algorithm_and_hybrid.md`,
  local only). `check_certify.py` runs its sanity checks.
- `checkpoints/`: `model_jordan.pth` (Phase 1) and `model_jordan_modified.pth`
  (Phase 2).
  These were trained before the encoder input became [vec(T^k); k/d] and
  can no longer be loaded. Regenerate them with steps 1 and 3 below.
- `results/`: CSV results and training histories. This folder is not tracked
  by git.
- Figures are written to `latex/images/`.

## Pipeline

Run the scripts in this order:

| Step | Script | Paper | Output |
|------|--------|-------|--------|
| 1 | `train_from_scratch` | Sec. 3.3, Phase 1 | `checkpoints/model_jordan.pth`, `results/history_phase1.csv` |
| 2 | `test` | Sec. 4.1, Tables 2–3 | `results/results_{d}.csv` for the Phase 1 dimensions |
| 3 | `train_and_test_additional_dimensions` | Sec. 3.3, Phase 2, Tables 2–3 | `checkpoints/model_jordan_modified.pth`, `results/history_phase2_{d}.csv`, `results/results_{d}.csv` |
| 4 | `test_oplus` | Sec. 4.1, Table 4 | `results/results_oplus_{d2}_{d1}.csv` |
| 5 | `test_segre` | Sec. 4.2, Table 5 | `results/results_segre.csv` and printed metrics |
| 6 | `make_tables` | Tables 2–4 (needs the CSVs from steps 2–4) | LaTeX table bodies printed to the console |
| 7 | `plot_baseline` | Fig. 4 (needs `results/results_28.csv`) | `latex/images/j8_naive_{a,b}.pdf` |
| 8 | `plot_target` | Fig. 2 | `latex/images/j8_target_eample.pdf` |
| 9 | `plot_inspection` | Fig. 5 | `latex/images/j8_attention.pdf` |

Sanity checks, which are quick to run:

- `check_parameter_counts` checks the formulas of Table 1.
- `experiment_small` trains and tests the model on d = 4 and 8 only (2
  seeds). It is used to try architecture changes cheaply before a full rerun.
  Its outputs go to `results/small_campaign/<RUN_NAME>/`.
- `check_frozen_transformer` checks that Phase 2 left every Phase 1 parameter
  unchanged: the Transformer, the LayerNorm, and the Phase 1 encoders and
  heads.

Training and evaluation take a long time and need a lot of memory. Tests use
10,000 matrices per class, generated in chunks of 1,000. GPU support is
selected by `jordanutils.get_device()`: DirectML first, then CUDA, then CPU.

## Certified algorithm and the hybrid

These scripts take command-line arguments (they are also run as cluster jobs).
Run them in this order:

| Step | Command | Output |
|------|---------|--------|
| 1 | `make_certified_labels --d D --split train --per-class N` (and `--split test`) | `results/certified/{train,test}_d{D}.npz`: matrices, generator bounds, L_A, U_A, tries, time |
| 2 | `train_hint` (`--dims ...`) | `results/hint/`: hint network, hints for the test matrices, `hint_quality.md` |
| 3 | `evaluate_hybrid --per-class N` (`--dims ...`) | `results/hybrid/tables.md`: search with and without a hint |

Labels: `generate_dataset` always uses the lower label L = max(m_gen, L_A),
where L_A comes from the certified search on the matrix (run in parallel,
`JORDAN_WORKERS` processes). Scripts that generate data must therefore be
started as modules with an `if __name__ == "__main__"` guard (Windows).

`check_certify` runs the correctness checks of `certify.py` (about 20 s).
The network input is set by the environment variables `JORDAN_INPUT`
(`schur` or `raw`) and `JORDAN_POWERS` (`single` or `double`); see `jordan.py`.
