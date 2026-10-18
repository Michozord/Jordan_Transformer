"""
Test on zero-padded matrices A_0 (+) 0 of dimension d_1 > d_2, Eq. (14)
(Table 4).

Loads ``EXTENDED_CHECKPOINT`` and writes
``RESULTS_DIR/results_oplus_{d2}_{d1}.csv``.

Run from the repository root:
    python -m jordan_transformer.test_oplus
"""

import os
import random

import numpy as np
import torch

from jordanutils import get_device
from jordan_transformer.jordan import (
    EXTENDED_CHECKPOINT,
    PHASE1_DIMENSIONS,
    PHASE2_DIMENSIONS,
    RESULTS_DIR,
    evaluate,
    load_model,
    save_results,
)

MATRICES_PER_CLASS = 10_000
# (d_2, d_1): dimension of A_0 and dimension seen by the model
TESTED_DIMENSIONS = [(29, 33), (27, 28), (16, 19)]


def main():
    device = get_device()
    np.random.seed(123)
    random.seed(123)
    torch.manual_seed(123)

    model = load_model(
        EXTENDED_CHECKPOINT, PHASE1_DIMENSIONS + PHASE2_DIMENSIONS, device
    )
    for d2, d1 in TESTED_DIMENSIONS:
        results = evaluate(
            model, d2, device, matrices_per_class=MATRICES_PER_CLASS, pad_to=d1
        )
        save_results(results, os.path.join(RESULTS_DIR, f"results_oplus_{d2}_{d1}.csv"))


if __name__ == "__main__":
    main()
