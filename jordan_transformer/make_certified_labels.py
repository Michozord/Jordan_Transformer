"""
Save a dataset with certified labels for one dimension d (plan
``plans/2026-10-17_certified_algorithm_and_hybrid.md`` §5).

The labels come from ``generate_dataset``: lower label L = max(m_gen, L_A),
upper label U from the exclusion test. The certified algorithm runs in
parallel on the CPU (float64):
  - split "train": only matrices with m_gen < U are searched;
  - split "test":  every matrix is searched, because the hybrid comparison
    (§9) needs the number of tries and the time of the search without a hint.

Writes ``RESULTS_DIR/certified/{split}_d{d}.npz`` with (N matrices)
    A (N, d, d) float64, L (lower label), U (upper label), m_gen, L_A, U_A,
    mu_best (N, d) int (block sizes of the best certificate, zero-padded),
    n_tries, tries_to_final (tries until the first success at the final L_A),
    seconds (search time, U_A included), searched (bool), eps, rho, cond_S.

Run from the repository root, e.g.
    python -m jordan_transformer.make_certified_labels --d 8 --split train --per-class 2000
"""

import os

# One thread per worker process: the searches run in parallel instead.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import random
import time

import numpy as np

from jordan_transformer.jordan import RESULTS_DIR, WORKERS, generate_dataset

SEEDS = {"train": 0, "test": 1000}  # numpy/random seed = SEEDS[split] + d
SAVED_KEYS = [
    "A", "m_gen", "L_A", "U_A", "mu_best", "n_tries", "tries_to_final",
    "seconds", "searched", "eps", "rho", "cond_S",
]  # fmt: skip


def make_labels(d, split, per_class, workers):
    """Generate with certified labels and save; returns the output path."""
    seed = SEEDS[split] + d
    np.random.seed(seed)
    random.seed(seed)
    start = time.time()
    data = generate_dataset(d, per_class, search_all=split == "test", workers=workers)
    print(
        f"d={d} {split}: {len(data['eps'])} matrices in {time.time() - start:.0f} s",
        flush=True,
    )

    path = os.path.join(RESULTS_DIR, "certified", f"{split}_d{d}.npz")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    L = data["labels"].numpy() + 1
    U = data["upper"].numpy() + 1
    np.savez_compressed(path, L=L, U=U, **{k: data[k] for k in SAVED_KEYS})
    print(
        f"exact labels (L = U): {np.mean(L == U):.3f} "
        f"(with m_gen alone it would be {np.mean(data['m_gen'] == U):.3f}); "
        f"L_A > m_gen {np.mean(data['L_A'] > data['m_gen']):.3f}; saved {path}",
        flush=True,
    )
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Save a dataset with certified labels."
    )
    parser.add_argument("--d", type=int, required=True)
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--per-class", type=int, required=True)
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()
    make_labels(args.d, args.split, args.per_class, args.workers)
