"""
Phase 1 training (Sec. 4.3): Encoders E_d, Heads C_d and the Transformer are
trained together on the dimensions ``--dims`` (default ``PHASE1_DIMENSIONS``).

Reads the training sets ``train_s{seed}_d{d}.npz`` of ``make_data.py``
(plan 2026-10-24_baselines_and_final_experiments, §5.1); the torch seed
(initialisation, train/validation split, batch order) is ``--seed``.

Saves the best checkpoint to ``BASE_CHECKPOINT`` and the loss history to
``RESULTS_DIR/history_phase1.csv`` (set JORDAN_OUTPUT_DIR per seed).

Run from the repository root:
    python -m jordan_transformer.train_from_scratch --seed 0
"""

import argparse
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
    data_path,
    load_dataset,
    train_jordan_net,
)


def main():
    parser = argparse.ArgumentParser(description="Phase 1 training.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dims", type=int, nargs="+", default=PHASE1_DIMENSIONS)
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()

    device = get_device()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    model = JordanNet(encode_dim=32)
    for d in args.dims:
        model.add_dimension(d)

    datasets = {d: load_dataset(data_path("train", d, args.seed)) for d in args.dims}

    train_jordan_net(
        model,
        datasets,
        checkpoint_path=BASE_CHECKPOINT,
        device=device,
        num_epochs=args.epochs,
        batch_size=64,
        lr=5e-4,
        patience=8,
        train_transformer=True,
        history_path=os.path.join(RESULTS_DIR, "history_phase1.csv"),
    )


if __name__ == "__main__":
    main()
