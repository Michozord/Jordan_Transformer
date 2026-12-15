"""
Small experimental campaign: quick check of the current model on d = 4 and 8.

Plan: ``plans/2026-10-11_small_campaign_positional_encoding.md``.

Used to test changes cheaply before the full pipeline. The run name is
derived from the network input settings of ``jordan.py``, so different
settings can be compared on the same data, e.g.
    JORDAN_INPUT=raw JORDAN_POWERS=double python -m jordan_transformer.experiment_small

For every seed s the training sets are generated with numpy/random seeded
with s, the model is built right after ``torch.manual_seed(s)`` and trained
jointly on ``DIMENSIONS`` with the Phase 1 hyperparameters. Test sets are
generated with numpy/random seeded with 123 + d, so they are identical for
all runs and seeds.

Outputs in ``RESULTS_DIR/small_campaign/{RUN_NAME}/``: per seed
``seed{s}/model.pth``, ``seed{s}/history.csv``, ``seed{s}/results_{d}.csv``
(seeds whose result files exist are skipped), and ``summary.csv`` with the
metrics of ``make_tables`` overall and per eps bin.

Run from the repository root:
    python -m jordan_transformer.experiment_small
"""

import os
import random

import numpy as np
import pandas as pd
import torch

from jordanutils import get_device
from jordan_transformer.jordan import (
    NETWORK_INPUT,
    POWERS_PRECISION,
    RESULTS_DIR,
    TEST_NOISE,
    JordanNet,
    evaluate,
    generate_dataset,
    save_results,
    train_jordan_net,
)
from jordan_transformer.make_tables import EPS_BINS, bin_metrics

# Runs before 2026-10-12 (e.g. "baseline") used the soft target and KL loss;
# their result files have other columns and cannot be summarised any more.
# Runs before 2026-10-17 ("interval_emd") used the doubling filter.
# The run name follows the network input settings of jordan.py (environment
# variables JORDAN_INPUT and JORDAN_POWERS), e.g. "schur_double".
RUN_NAME = f"{NETWORK_INPUT}_{POWERS_PRECISION}"
DIMENSIONS = [4, 8]
SEEDS = [0, 1]
TRAIN_MATRICES_PER_CLASS = 2000
TEST_MATRICES_PER_CLASS = 2000

RUN_DIR = os.path.join(RESULTS_DIR, "small_campaign", RUN_NAME)
# Overall row plus the eps bins of Table 2; (-inf, inf] covers every sample.
SUMMARY_BINS = [("all", -np.inf, np.inf), *EPS_BINS]


def seed_dir(seed):
    return os.path.join(RUN_DIR, f"seed{seed}")


def is_done(seed):
    return all(
        os.path.exists(os.path.join(seed_dir(seed), f"results_{d}.csv"))
        for d in DIMENSIONS
    )


def run(seed, device):
    """Train the model for one seed and test it on every dimension."""
    out = seed_dir(seed)
    np.random.seed(seed)
    random.seed(seed)
    datasets = {d: generate_dataset(d, TRAIN_MATRICES_PER_CLASS) for d in DIMENSIONS}

    torch.manual_seed(seed)
    model = JordanNet(encode_dim=32)
    for d in DIMENSIONS:
        model.add_dimension(d)

    model = train_jordan_net(
        model,
        datasets,
        checkpoint_path=os.path.join(out, "model.pth"),
        device=device,
        num_epochs=40,
        batch_size=64,
        lr=5e-4,
        patience=8,
        train_transformer=True,
        history_path=os.path.join(out, "history.csv"),
    )

    for d in DIMENSIONS:
        np.random.seed(123 + d)
        random.seed(123 + d)
        data = generate_dataset(d, TEST_MATRICES_PER_CLASS, *TEST_NOISE)
        results = evaluate(model, data, device)
        save_results(results, os.path.join(out, f"results_{d}.csv"))


def summarize():
    """Collect the metrics of all seeds into one long-format table."""
    rows = []
    for seed in SEEDS:
        history = pd.read_csv(os.path.join(seed_dir(seed), "history.csv"))
        for d in DIMENSIONS:
            df = pd.read_csv(os.path.join(seed_dir(seed), f"results_{d}.csv"))
            metrics = bin_metrics(df, "E_norm", SUMMARY_BINS)
            for j, (label, _, _) in enumerate(SUMMARY_BINS):
                rows.append(
                    {
                        "seed": seed,
                        "d": d,
                        "bin": label,
                        "emd": metrics["Avg. EMD"][j],
                        "acc": metrics["Acc"][j],
                        "acc_pm1": metrics["Acc@$\\pm$1"][j],
                        "cert": metrics["Exact"][j],
                        "epochs": len(history),
                        "best_val_loss": history["val_loss"].min(),
                    }
                )
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(RUN_DIR, "summary.csv"), index=False)
    return summary


if __name__ == "__main__":
    device = get_device()
    for seed in SEEDS:
        if not is_done(seed):
            print(f"===== run={RUN_NAME}, seed={seed} =====")
            run(seed, device)

    summary = summarize()
    pd.set_option("display.width", 200)
    print(f"\n{RUN_NAME}: metrics per seed and eps bin")
    print(
        summary.pivot_table(
            index=["d", "bin"], columns="seed", values=["acc", "acc_pm1", "emd", "cert"]
        ).round(4)
    )
