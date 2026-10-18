"""
In-distribution test (Sec. 4.1) of the Phase 1 model on ``PHASE1_DIMENSIONS``.

Loads ``BASE_CHECKPOINT`` and writes ``RESULTS_DIR/results_{d}.csv`` for every
dimension (columns: see ``jordan.RESULT_COLUMNS``).

Run from the repository root:
    python -m jordan_transformer.test
"""

import os
import random

import numpy as np
import torch

from jordanutils import get_device
from jordan_transformer.jordan import (
    BASE_CHECKPOINT,
    PHASE1_DIMENSIONS,
    RESULTS_DIR,
    evaluate,
    load_model,
    save_results,
)

MATRICES_PER_CLASS = 10_000


def main():
    device = get_device()
    np.random.seed(123)
    random.seed(123)
    torch.manual_seed(123)

    model = load_model(BASE_CHECKPOINT, PHASE1_DIMENSIONS, device)
    for d in PHASE1_DIMENSIONS:
        results = evaluate(model, d, device, matrices_per_class=MATRICES_PER_CLASS)
        save_results(results, os.path.join(RESULTS_DIR, f"results_{d}.csv"))


if __name__ == "__main__":
    main()
