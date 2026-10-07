# Jordan Transformer experiments

The Python scripts in this directory are runnable, section-by-section extractions
of `Jordan.ipynb`. Run them from the repository root so the existing package
imports and relative data/output paths resolve correctly.

```powershell
python -m jordan_transformer.train_from_scratch
python -m jordan_transformer.test
python -m jordan_transformer.train_and_test_additional_dimensions
python -m jordan_transformer.test_oplus
python -m jordan_transformer.compare_test_results
```

Each script initializes its own imports, plotting configuration, device, and
random seeds as in the notebook. The scripts do not accept command-line
arguments.

## Scripts

- `train_from_scratch.py` trains the Jordan Transformer on dimensions
  `[4, 6, 9, 12, 15, 28]` and saves checkpoints using the existing training
  code.
- `test.py` evaluates the saved base checkpoint on those training dimensions
  and writes per-dimension CSV results under `sandbox/jordan_results/`.
- `train_and_test_additional_dimensions.py` extends the pretrained model with
  dimensions `[35, 33, 25, 23, 19, 13, 7]`, trains the dimension-specific
  components, then loads the modified checkpoint and evaluates those
  dimensions.
- `test_oplus.py` evaluates zero-padded matrices `A \oplus 0` for the
  dimension pairs `(29, 33)`, `(27, 28)`, and `(16, 19)`. Results are written
  under `jordan_transformer/jordan_results/`.
- `compare_test_results.py` compares Transformer-related weights between the
  base and modified checkpoints, then plots model and soft-target
  distributions and saves the plot to `latex/images/j8_target_eample.pdf`.

The training and evaluation scripts can take substantial time and memory:
they retain the notebook's dataset sizes, epoch limits, and 10,000-matrix
evaluation settings. Required Python packages are the same as those used by
the notebooks and `jordan_transformer/jordan.py`.
