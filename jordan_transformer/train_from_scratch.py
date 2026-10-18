"""
Phase 1 training (Sec. 3.3): Encoders E_d, Heads C_d and the Transformer are
trained together on dimensions ``PHASE1_DIMENSIONS``.

Saves the best checkpoint to ``BASE_CHECKPOINT`` and the loss history to
``RESULTS_DIR/history_phase1.csv``.

Run from the repository root:
    python -m jordan_transformer.train_from_scratch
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
    JordanNet,
    generate_dataset,
    train_jordan_net,
)

MATRICES_PER_CLASS = 2000


def main():
    device = get_device()
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)

    model = JordanNet(encode_dim=32)
    for d in PHASE1_DIMENSIONS:
        model.add_dimension(d)

    datasets = {d: generate_dataset(d, MATRICES_PER_CLASS) for d in PHASE1_DIMENSIONS}

    train_jordan_net(
        model,
        datasets,
        checkpoint_path=BASE_CHECKPOINT,
        device=device,
        num_epochs=40,
        batch_size=64,
        lr=5e-4,
        patience=8,
        train_transformer=True,
        history_path=os.path.join(RESULTS_DIR, "history_phase1.csv"),
    )


if __name__ == "__main__":
    main()
