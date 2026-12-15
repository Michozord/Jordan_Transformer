"""
Generate the data sets of the final experiments on CPUs and store them
(plan ``plans/2026-10-24_baselines_and_final_experiments.md``, §5.1).

Kinds of sets (file names: ``jordan.data_path``):
    train  training set of one seed (training noise law), 2000 matrices per
           class for the Phase 1 dimensions, 1200 for the Phase 2 ones;
    val    validation set for tuning the baselines (training noise law),
           500 per class;
    test   test set (test noise law), 10 000 per class for d <= 35 and 2 000
           for larger d;
    oplus  padded test sets A_0 (+) 0_{d_2}, Eq. (5.1) (test noise law), 10 000
           per class, for the pairs (d_1, d_1 + d_2) of ``OPLUS_DIMENSIONS``;
    fig    set for the accuracy-vs-m figure (plan 2026-12-09_figure_set_d50):
           log eps ~ U(log 1e-3, log 1e-1), no eps = 0, 1 000 per class and
           part; the parts are independent (``--seeds``, one file each), so
           that no single file exceeds the memory.

A set is generated in chunks of ``--chunk`` matrices per class. Chunk j is
generated right after seeding ``np.random`` and ``random`` with an integer
derived from (kind, seed, d, D, j), D the dimension after padding, by
``np.random.SeedSequence``, so the data do not depend on the number of worker processes. Each file contains
the arrays of ``jordan.generate_matrices`` (A, m_gen, U, eps, rho, cond_S),
rows ordered by chunk, then by class. Existing files are skipped.

Run from the repository root, e.g.
    python -m jordan_transformer.make_data --kind test --dims 4 6
    python -m jordan_transformer.make_data --kind train --seeds 0 1 2 3 4
    python -m jordan_transformer.make_data --kind oplus --pairs 16:19
"""

import argparse
import os
import random
import time

import numpy as np

from jordan_transformer.jordan import (
    DATA_DIR,
    OPLUS_DIMENSIONS,
    PHASE1_DIMENSIONS,
    PHASE2_DIMENSIONS,
    TEST_NOISE,
    TRAIN_NOISE,
    WORKERS,
    _map,
    data_path,
    generate_matrices,
)

KIND_IDS = {"train": 0, "val": 1, "test": 2, "oplus": 2, "fig": 3}
# Noise law of the "fig" set: eps log-uniform on (1e-3, 1e-1], no eps = 0
# (the two panels of Fig. acc_vs_m; plan 2026-12-09_figure_set_d50).
FIG_NOISE = ((1e-3, 1e-1), 0.0)


def default_per_class(kind, d):
    """Matrices per class of the final experiments (plan §4)."""
    if kind == "train":
        return 2000 if d in PHASE1_DIMENSIONS else 1200
    if kind == "val":
        return 500
    if kind == "test":
        return 10_000 if d <= 35 else 2000
    if kind == "fig":
        return 1000  # per part (seed)
    return 10_000  # oplus


def generate_chunk(task):
    """Worker: one seeded chunk. task = (kind, seed, d, pad_to, j, per_class)."""
    kind, seed, d, pad_to, j, per_class = task
    entropy = [KIND_IDS[kind], seed, d, pad_to, j]
    state = int(np.random.SeedSequence(entropy).generate_state(1)[0])
    np.random.seed(state)
    random.seed(state)
    if kind == "fig":
        noise = FIG_NOISE
    elif kind in ("test", "oplus"):
        noise = TEST_NOISE
    else:
        noise = TRAIN_NOISE
    return generate_matrices(d, per_class, *noise, pad_to=pad_to, verbose=False)


def make_set(kind, d, pad_to, seed, per_class, chunk, workers):
    """Generate one set in chunks and save it (atomically) to its file."""
    file_kind = "test" if kind == "oplus" else kind
    # Training and fig sets have one file per seed (fig: one per part).
    per_seed = kind in ("train", "fig")
    path = data_path(file_kind, d, seed if per_seed else None, pad_to)
    if os.path.exists(path):
        print(f"{path} exists, skipped.")
        return
    t0 = time.time()
    sizes = [min(chunk, per_class - s) for s in range(0, per_class, chunk)]
    tasks = [(kind, seed, d, pad_to, j, n) for j, n in enumerate(sizes)]
    parts = _map(generate_chunk, tasks, workers)
    data = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[: -len(".npz")] + "_tmp.npz"
    np.savez(tmp, **data)
    os.replace(tmp, path)
    print(
        f"{path}: {len(data['m_gen'])} matrices, L = U for "
        f"{np.mean(data['m_gen'] == data['U']):.3f}, {time.time() - t0:.0f} s"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--kind", required=True, choices=list(KIND_IDS))
    parser.add_argument("--dims", type=int, nargs="+", default=None)
    parser.add_argument(
        "--pairs",
        nargs="+",
        default=None,
        help="padded sets as d1:D, D = d1 + d2 (kind oplus)",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--per-class", type=int, default=None)
    parser.add_argument("--chunk", type=int, default=100)
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()

    if args.kind == "oplus":
        pairs = (
            [tuple(int(x) for x in p.split(":")) for p in args.pairs]
            if args.pairs
            else OPLUS_DIMENSIONS
        )
    else:
        dims = args.dims or PHASE1_DIMENSIONS + PHASE2_DIMENSIONS
        pairs = [(d, d) for d in dims]
    seeds = args.seeds if args.kind in ("train", "fig") else [0]
    print(f"DATA_DIR = {DATA_DIR}, workers = {args.workers}")
    for seed in seeds:
        for d, pad_to in pairs:
            per_class = args.per_class or default_per_class(args.kind, d)
            make_set(args.kind, d, pad_to, seed, per_class, args.chunk, args.workers)


if __name__ == "__main__":
    main()
