# Jordan Transformer experiments

Code for the paper *An Encoder-Transformer Architecture for Recognition of the
Jordan Structure of a Matrix* (`latex/nlaa_article.tex`). Section, equation,
table and figure numbers below refer to that paper. Run every script from the
repository root, so that the package imports and relative paths resolve:

```powershell
.\venv\Scripts\python.exe -m jordan_transformer.<script>
```

Without arguments the scripts use the sizes and dimensions of the paper; see
`--help` of each script for the options (seed, dimensions, sizes).

## Layout

- `jordan.py`: the library. It contains the data generation (Eq. (4.1)), the
  model input (powers computed per batch), the labels m_L = m_gen ≤ m_* ≤ m_U
  (witness of Theorem 3.1(i); condition (3.1) of Theorem 3.2(i), evaluated
  with rounding-safe upper bounds on the singular values) with the uniform
  interval targets (4.2), the model (`JordanNet`, Fig. 1, Table 1), training
  with the squared EMD loss (Sec. 4.3), evaluation with the quantile rule
  (Sec. 5), and the shared paths and constants. The labels are described in
  `plans/2026-10-12_certified_interval_targets.md` and
  `plans/2026-10-24_baselines_and_final_experiments.md` (local only).
- `make_data.py`: generates and stores the training, validation, test,
  padded and figure sets (CPU only, in parallel).
- `baselines.py`: the two classical baselines of Sec. 5.2 computed from A
  alone, the numerical rank of the powers and the staircase algorithm, with
  the tolerance tuned on the validation sets. `check_baselines.py` runs their
  correctness checks (about 10 s).
- `checkpoints/`, `results/`: written by the scripts (redirect both with the
  environment variable `JORDAN_OUTPUT_DIR`, e.g. one directory per seed).
  `results/` is not tracked by git.
- `data/`: the stored data sets (redirect with `JORDAN_DATA_DIR`); not tracked.
- Figures are written to `latex/images/` unless `--figures` is given.
- `../real_examples/`: notebooks of Sec. 5.4 (Table 7).

## Network input

The environment variables `JORDAN_INPUT` (`schur`, default, or `raw`) and
`JORDAN_POWERS` (`double`, default, or `single`) select the network input; see
`jordan.py`. With the defaults the model sees the powers T, T², …, T^d of the
real Schur form T of A, computed by repeated multiplication in float64 and
rounded to float32 (Sec. 4.2), as in all final runs. `single` (powers in
float32) is kept only for ablations: it loses the ε-level signal at the first
vanishing power for small ε.

## Pipeline

1. Data (CPU): `make_data --kind test`, `--kind oplus`, `--kind val`, and
   `--kind train --seeds 0 1 2 3 4`. Files
   `data/{train_s{s},val,test}_d{d}[_pad{D}].npz`.
2. For every seed s (GPU), with `JORDAN_OUTPUT_DIR=runs/seed{s}`:

   | Step | Script | Paper | Output |
   |------|--------|-------|--------|
   | 1 | `train_from_scratch --seed s` | Sec. 4.3, Phase 1 | `checkpoints/model_jordan.pth`, `results/history_phase1.csv` |
   | 2 | `test` | Sec. 5.1, Tables 2, 3, 8, 9 | `results/results_{d}.csv`, `results/alpha_d{d}.csv` for the Phase 1 dimensions |
   | 3 | `train_and_test_additional_dimensions --seed s` | Sec. 4.3, Phase 2; Sec. 5.1 | `checkpoints/model_jordan_modified.pth`, `results/history_phase2_{d}.csv`, `results/results_{d}.csv` |
   | 4 | `test_oplus` | Sec. 5.1, Table 4 | `results/results_oplus_{d1}_{D}.csv` |

3. Baselines (CPU): `baselines --out runs/baselines`, the same CSV layout.
4. `make_tables --runs runs/seed0 ... runs/seed4 --baselines runs/baselines
   --out runs/tables`: complete LaTeX tables (mean over seeds, std, network
   vs baselines): Tables 2–4 (`table{2,3,4}_*_main.tex`), Table 5 (columns of
   `compare_eps_acc.tex`), Tables 8–9 (`table{2,3}_*_appendix.tex`), and the
   tuned τ* and α*.

Padded sets A = A_0 ⊕ 0 (Eq. (5.1), Table 4) are given as pairs `d1:d2`,
as in the paper: d1 is the dimension of A_0 and d2 the number of zero rows and
columns, e.g. `--pairs 16:3`. The model sees the dimension D = d1 + d2, which
is also used in the file names (`test_d{d1}_pad{D}.npz`,
`results_oplus_{d1}_{D}.csv`). The default pairs are `OPLUS_DIMENSIONS` in
`jordan.py`: (16, 3), (27, 1), (29, 4).

### Fig. 3 (accuracy against the block size m, d = 50)

Fig. 3 uses its own test set (log ε ~ U(log 10⁻³, log 10⁻¹), no ε = 0,
4 independent parts of 1000 matrices per class), so that each panel has about
2000 matrices per value of m:

```powershell
$env:JORDAN_DATA_DIR = "runs/figure_set/data"
.\venv\Scripts\python.exe -m jordan_transformer.make_data --kind fig --dims 50 --seeds 0 1 2 3
.\venv\Scripts\python.exe -m jordan_transformer.eval_figure_set --d 50 --baselines runs/final/final_baselines --runs runs/final2/final_548965/seed0 runs/final2/final_548965/seed1 runs/final2/final_548965/seed2 runs/final2/final_548965/seed3 runs/final2/final_548965/seed4 --out runs/figure_set
.\venv\Scripts\python.exe -m jordan_transformer.plot_block_size --paper --set fig --runs runs/figure_set/seed0 runs/figure_set/seed1 runs/figure_set/seed2 runs/figure_set/seed3 runs/figure_set/seed4 --baselines runs/figure_set --figures runs/figure_set/figs
```

`eval_figure_set` reuses the tuned τ* of the baselines and the α* and
checkpoint of every seed (nothing is re-tuned). The figure
`acc_pm1_vs_m_d50_paper_fig.pdf` is copied to `latex/images/acc_vs_m_d50.pdf`.

## Other scripts

| Script | Paper | Output |
|--------|-------|--------|
| `plot_target` | Fig. 2 | `latex/images/j8_target_example.pdf` |
| `test_segre` | Sec. 5.3, Table 6 | `results_segre_samples.csv`, `segre_metrics.csv`, `segre_table_paper.tex` |
| `../real_examples/bus_example.ipynb`, `string_example_l300.ipynb` | Sec. 5.4, Table 7 | printed in the notebooks |
| `plot_inspection` | Sec. 6, Fig. 4 | `latex/images/j8_attention.pdf` |
| `tau_sweep` | not in the paper | sensitivity of the baselines to τ around τ* (plan 2026-12-09) |
| `plot_baseline` | earlier version of the paper | Acc vs ε and ρ(A) at d = 28 |
| `plot_random_matrices` | earlier version of the paper | `latex/images/random_matrices.pdf` |

Sanity checks, which are quick to run:

- `check_baselines` checks the baselines and the labels.
- `check_parameter_counts` checks the formulas of Table 1.
- `check_segre` checks the labels and the prediction path of `test_segre`.
- `experiment_small` trains and tests the model on d = 4 and 8 only (2
  seeds). It is used to try architecture changes cheaply before a full rerun.
  Its outputs go to `results/small_campaign/<RUN_NAME>/`.
- `check_frozen_transformer` checks that Phase 2 left every Phase 1 parameter
  unchanged: the Transformer, the LayerNorm, and the Phase 1 encoders and
  heads.

GPU support is selected by `jordanutils.get_device()`: DirectML first, then
CUDA, then CPU. With `JORDAN_POWERS=double` the powers are computed on the
GPU only with CUDA (DirectML has no float64; there they are computed on the
CPU). `make_data` and `baselines` use `JORDAN_WORKERS` processes (or
`--workers`) and must be started as modules (Windows needs the
`if __name__ == "__main__"` guard).
