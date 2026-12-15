"""
Phase 2 (Sec. 4.3): train Encoders and Heads for the dimensions ``--dims``
(default ``PHASE2_DIMENSIONS``) with the Transformer of the Phase 1 model
frozen, then test them (Sec. 5.1) with the quantile rule of plan
2026-10-24 §8.2 (alpha* tuned on the validation sets).

Reads the training sets ``train_s{seed}_d{d}.npz`` and the test sets
``test_d{d}.npz`` of ``make_data.py`` (plan
2026-10-24_baselines_and_final_experiments, §5.1). The torch seed is
345 + ``--seed``.

Loads ``BASE_CHECKPOINT``, saves ``EXTENDED_CHECKPOINT``, the loss histories
``RESULTS_DIR/history_phase2_{d}.csv`` and the test results
``RESULTS_DIR/results_{d}.csv`` (set JORDAN_OUTPUT_DIR per seed).

Run from the repository root:
    python -m jordan_transformer.train_and_test_additional_dimensions --seed 0
"""

import argparse
import os
import random

import numpy as np
import torch

from jordanutils import get_device
from jordan_transformer.jordan import (
    BASE_CHECKPOINT,
    EXTENDED_CHECKPOINT,
    PHASE2_DIMENSIONS,
    RESULTS_DIR,
    data_path,
    evaluate,
    load_dataset,
    load_model,
    save_results,
    train_jordan_net,
    tuned_alpha,
)


def main():
    parser = argparse.ArgumentParser(description="Phase 2 training and tests.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dims", type=int, nargs="+", default=PHASE2_DIMENSIONS)
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()

    device = get_device()

    # ===== TRAINING =====
    np.random.seed(345 + args.seed)
    random.seed(345 + args.seed)
    torch.manual_seed(345 + args.seed)

    model = load_model(BASE_CHECKPOINT, device=device)
    for d in args.dims:
        model.add_dimension(d)
        datasets = {d: load_dataset(data_path("train", d, args.seed))}
        model = train_jordan_net(
            model,
            datasets,
            checkpoint_path=EXTENDED_CHECKPOINT,
            device=device,
            num_epochs=args.epochs,
            batch_size=64,
            lr=4e-4,
            patience=8,
            train_transformer=False,
            history_path=os.path.join(RESULTS_DIR, f"history_phase2_{d}.csv"),
        )

    # ===== TESTS =====
    model = load_model(EXTENDED_CHECKPOINT, device=device)
    for d in args.dims:
        print(f"Testing d={d}")
        alpha = tuned_alpha(model, d, device)  # plan 2026-10-24 §8.2
        results = evaluate(model, load_dataset(data_path("test", d)), device, alpha)
        save_results(results, os.path.join(RESULTS_DIR, f"results_{d}.csv"))


if __name__ == "__main__":
    main()
