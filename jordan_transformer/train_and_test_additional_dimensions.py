"""
Phase 2 (Sec. 3.3): train Encoders and Heads for ``PHASE2_DIMENSIONS`` with
the Transformer of the Phase 1 model frozen, then test them (Sec. 4.1).

Loads ``BASE_CHECKPOINT``, saves ``EXTENDED_CHECKPOINT``, the loss histories
``RESULTS_DIR/history_phase2_{d}.csv`` and the test results
``RESULTS_DIR/results_{d}.csv``.

Run from the repository root:
    python -m jordan_transformer.train_and_test_additional_dimensions
"""

import os
import random

import numpy as np
import torch

from jordanutils import get_device
from jordan_transformer.jordan import (
    BASE_CHECKPOINT,
    EXTENDED_CHECKPOINT,
    PHASE1_DIMENSIONS,
    PHASE2_DIMENSIONS,
    RESULTS_DIR,
    evaluate,
    generate_dataset,
    load_model,
    save_results,
    train_jordan_net,
)

MATRICES_PER_CLASS_TRAIN = 1200
MATRICES_PER_CLASS_TEST = 10_000


def main():
    device = get_device()

    # ===== TRAINING =====
    np.random.seed(345)
    random.seed(345)
    torch.manual_seed(345)

    model = load_model(BASE_CHECKPOINT, PHASE1_DIMENSIONS, device)
    for d in PHASE2_DIMENSIONS:
        model.add_dimension(d)
        datasets = {d: generate_dataset(d, MATRICES_PER_CLASS_TRAIN)}
        model = train_jordan_net(
            model,
            datasets,
            checkpoint_path=EXTENDED_CHECKPOINT,
            device=device,
            num_epochs=40,
            batch_size=64,
            lr=4e-4,
            patience=8,
            train_transformer=False,
            history_path=os.path.join(RESULTS_DIR, f"history_phase2_{d}.csv"),
        )

    # ===== TESTS =====
    model = load_model(
        EXTENDED_CHECKPOINT, PHASE1_DIMENSIONS + PHASE2_DIMENSIONS, device
    )
    np.random.seed(123)
    random.seed(123)
    torch.manual_seed(123)
    for d in PHASE2_DIMENSIONS:
        results = evaluate(model, d, device, matrices_per_class=MATRICES_PER_CLASS_TEST)
        save_results(results, os.path.join(RESULTS_DIR, f"results_{d}.csv"))


if __name__ == "__main__":
    main()
