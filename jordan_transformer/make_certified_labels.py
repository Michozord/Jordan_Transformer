"""
Certified labels for one dimension d (plan
``plans/2026-10-17_certified_algorithm_and_hybrid.md`` §5).

Generates ``matrices_per_class`` matrices per class with ``generate_dataset``
and runs the certified algorithm (``certify.py``) on them, in parallel on the
CPU (float64):
  - split "train": only matrices with L < U are searched (where L = U the
    answer is already known: L_A = L);
  - split "test":  every matrix is searched, because the hybrid comparison
    (§9) needs the number of tries and the time of the search without a hint.

Writes ``RESULTS_DIR/certified/{split}_d{d}.npz`` with (N matrices)
    A (N, d, d) float64, m_gen, U (generator bounds), L_A, U_A,
    mu_best (N, d) int (block sizes of the best certificate, zero-padded),
    n_tries, tries_to_final (tries until the first success at the final L_A),
    seconds (search time, U_A included), searched (bool), eps, rho, cond_S.
The two lower labels of the plan: L_gen = m_gen, L_rep = max(m_gen, L_A).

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
from multiprocessing import Pool

import numpy as np

from jordan_transformer.certify import (
    LABEL_MARGIN,
    lower_bound,
    upper_bound_from_A,
)
from jordan_transformer.jordan import RESULTS_DIR, generate_dataset

SEEDS = {"train": 0, "test": 1000}  # numpy/random seed = SEEDS[split] + d


def search(args):
    """Worker: certified bounds of one matrix. Returns a dict (see module doc)."""
    A, m_gen, U, do_search = args
    start = time.perf_counter()
    U_A = upper_bound_from_A(A)
    if not do_search:
        return {
            "L_A": m_gen,
            "U_A": U_A,
            "mu": [],
            "n_tries": 0,
            "to_final": 0,
            "seconds": time.perf_counter() - start,
            "searched": False,
        }
    res = lower_bound(A, U_A=U_A, margin=LABEL_MARGIN)
    to_final = next(
        (i + 1 for i, t in enumerate(res.log) if t["success"] and t["mu"][0] == res.L),
        len(res.log),
    )
    return {
        "L_A": res.L,
        "U_A": U_A,
        "mu": res.mu or [],
        "n_tries": len(res.log),
        "to_final": to_final,
        "seconds": time.perf_counter() - start,
        "searched": True,
    }


def make_labels(d, split, per_class, workers):
    """Generate, search and save; returns the output path."""
    seed = SEEDS[split] + d
    np.random.seed(seed)
    random.seed(seed)
    data = generate_dataset(d, per_class)
    m_gen = data["labels"].numpy() + 1
    U = data["upper"].numpy() + 1
    do_search = (m_gen < U) if split == "train" else np.ones(len(U), dtype=bool)
    tasks = list(zip(data["A"], m_gen, U, do_search))
    print(
        f"d={d} {split}: {len(tasks)} matrices, {do_search.sum()} to search, {workers} workers",
        flush=True,
    )

    start = time.time()
    with Pool(workers) as pool:
        out = pool.map(search, tasks, chunksize=4)
    print(f"done in {time.time() - start:.0f} s", flush=True)

    L_A = np.array([o["L_A"] for o in out])
    if np.any(L_A > U):
        raise RuntimeError("Contradiction L_A > U: a certificate or a bound is wrong.")
    mu_best = np.zeros((len(out), d), dtype=int)
    for i, o in enumerate(out):
        mu_best[i, : len(o["mu"])] = o["mu"]
    path = os.path.join(RESULTS_DIR, "certified", f"{split}_d{d}.npz")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(
        path,
        A=data["A"],
        m_gen=m_gen,
        U=U,
        L_A=L_A,
        U_A=np.array([o["U_A"] for o in out]),
        mu_best=mu_best,
        n_tries=np.array([o["n_tries"] for o in out]),
        tries_to_final=np.array([o["to_final"] for o in out]),
        seconds=np.array([o["seconds"] for o in out]),
        searched=np.array([o["searched"] for o in out]),
        eps=data["eps"],
        rho=data["rho"],
        cond_S=data["cond_S"],
    )
    L_rep = np.maximum(m_gen, L_A)
    print(
        f"exact labels: generator {np.mean(m_gen == U):.3f} -> repaired {np.mean(L_rep == U):.3f}; "
        f"L_A > m_gen {np.mean(L_A > m_gen):.3f}; saved {path}",
        flush=True,
    )
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--d", type=int, required=True)
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--per-class", type=int, required=True)
    parser.add_argument(
        "--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2)
    )
    args = parser.parse_args()
    make_labels(args.d, args.split, args.per_class, args.workers)
