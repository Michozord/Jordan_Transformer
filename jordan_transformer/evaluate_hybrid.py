"""
Story 2: the certified search with and without a hint (plan
``plans/2026-10-17_certified_algorithm_and_hybrid.md`` §6, §9).

For a random subsample of the test matrices of ``make_certified_labels``
(``--per-class`` per class), the search for L_A (``certify.lower_bound``) is
run with
    none     no hint (the purely numerical algorithm),
    net_rep  hint of the network trained on label set R (``train_hint``),
    net_gen  hint of the network trained on label set G,
    perfect  hint = the L_A found without a hint (best possible saving),
    random   hint uniform in {1, ..., U_A} (reference).
All runs use the same pool of worker processes, so their times are
comparable. U_A is computed once per matrix and timed separately; the time of
the network hint is measured per single matrix (Schur form, powers, forward
pass on the CPU).

Writes the tables to ``RESULTS_DIR/hybrid/tables.md`` and prints them.

Run from the repository root, e.g.
    python -m jordan_transformer.evaluate_hybrid --per-class 300
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import time
from multiprocessing import Pool

import numpy as np
import torch

from jordan_transformer.certify import LABEL_MARGIN, lower_bound, upper_bound_from_A
from jordan_transformer.jordan import (
    RESULTS_DIR,
    load_model,
    network_input,
    power_features,
)
from jordan_transformer.train_hint import DIMENSIONS, EPS_BINS, bin_mask, load_split

SEED = 0


def timed_upper(A):
    start = time.perf_counter()
    U_A = upper_bound_from_A(A)
    return U_A, time.perf_counter() - start


def timed_search(args):
    """Worker: one search; returns (L_A, tries until the end, tries until the
    final value, seconds)."""
    A, U_A, hint = args
    start = time.perf_counter()
    res = lower_bound(A, U_A=U_A, hint=hint, margin=LABEL_MARGIN)
    seconds = time.perf_counter() - start
    to_final = next(
        (i + 1 for i, t in enumerate(res.log) if t["success"] and t["mu"][0] == res.L),
        len(res.log),
    )
    return res.L, len(res.log), to_final, seconds


def hint_seconds(labels, d, matrices, dims):
    """Mean time of one network hint for a single matrix (CPU)."""
    path = os.path.join(RESULTS_DIR, "hint", labels, "model.pth")
    model = load_model(path, dims)
    torch.set_num_threads(1)
    start = time.perf_counter()
    with torch.no_grad():
        for A in matrices:
            X = torch.as_tensor(network_input(A), dtype=torch.float64).unsqueeze(0)
            model(d, power_features(X)).argmax()
    return (time.perf_counter() - start) / len(matrices)


def run_dimension(d, per_class, pool, dims):
    test = load_split("test", d)
    rng = np.random.default_rng(SEED + d)
    idx = np.sort(
        rng.choice(
            len(test["U"]), size=min(per_class * d, len(test["U"])), replace=False
        )
    )
    A, eps = test["A"][idx], test["eps"][idx]
    upper = pool.map(timed_upper, list(A), chunksize=8)
    U_A = np.array([u for u, _ in upper])
    t_upper = np.array([t for _, t in upper])

    hints = {"none": [None] * len(idx)}
    for labels in ("rep", "gen"):
        path = os.path.join(RESULTS_DIR, "hint", labels, f"hints_d{d}.npy")
        if os.path.exists(path):
            hints[f"net_{labels}"] = list(np.load(path)[idx])
    runs, hint_time = {}, {}
    for name in ["none", "net_rep", "net_gen", "perfect", "random"]:
        if name == "perfect":
            hints[name] = list(runs["none"][:, 0].astype(int))
        if name == "random":
            hints[name] = [int(rng.integers(1, u + 1)) for u in U_A]
        if name not in hints:
            continue
        print(f"d={d}: {name} ({len(idx)} matrices)", flush=True)
        runs[name] = np.array(
            pool.map(timed_search, list(zip(A, U_A, hints[name])), chunksize=4)
        )
        hint_time[name] = (
            hint_seconds(name[4:], d, A[:200], dims) if name.startswith("net_") else 0.0
        )
    return idx, eps, U_A, t_upper, runs, hint_time


def tables(d, eps, U_A, t_upper, runs, hint_time):
    """Markdown tables for one dimension."""
    pure = runs["none"]
    total_pure = (pure[:, 3] + t_upper).sum()
    rows = [
        f"**d = {d}, {len(eps)} test matrices**",
        "",
        "| hint | tries until the end | tries until the final value | time per matrix [s] "
        "| speed-up vs no hint | same L_A as no hint | lower L_A | higher L_A | decided (L_A = U_A) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in runs.items():
        total = (r[:, 3] + t_upper + hint_time[name]).sum()
        rows.append(
            f"| {name} | {r[:, 1].mean():.2f} | {r[:, 2].mean():.2f} | {total / len(r):.3f} | "
            f"{total_pure / total:.2f}x | {np.mean(r[:, 0] == pure[:, 0]):.3f} | "
            f"{np.mean(r[:, 0] < pure[:, 0]):.3f} | {np.mean(r[:, 0] > pure[:, 0]):.3f} | "
            f"{np.mean(r[:, 0] == U_A):.3f} |"
        )
    if "net_rep" in runs:
        r = runs["net_rep"]
        rows += [
            "",
            f"**d = {d}, per noise bin: no hint vs hint of the network trained on label set R**",
            "",
            "| noise bin | matrices | time no hint [s] | time with hint [s] | speed-up "
            "| tries no hint | tries with hint | same L_A |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for label, lo, hi in EPS_BINS:
            s = bin_mask(eps, lo, hi)
            if not s.any():
                continue
            tp = (pure[s, 3] + t_upper[s]).sum()
            th = (r[s, 3] + t_upper[s] + hint_time["net_rep"]).sum()
            rows.append(
                f"| {label} | {s.sum()} | {tp / s.sum():.3f} | {th / s.sum():.3f} | {tp / th:.2f}x | "
                f"{pure[s, 1].mean():.2f} | {r[s, 1].mean():.2f} | {np.mean(r[s, 0] == pure[s, 0]):.3f} |"
            )
    rows += [
        "",
        f"Time of one network hint (CPU): "
        + ", ".join(f"{k}: {v * 1e3:.2f} ms" for k, v in hint_time.items() if v > 0)
        + f"; U_A: {t_upper.mean() * 1e3:.2f} ms (included in all times).",
    ]
    return "\n".join(rows)


def main(per_class, workers, dims):
    out = []
    with Pool(workers) as pool:
        for d in dims:
            _, eps, U_A, t_upper, runs, hint_time = run_dimension(
                d, per_class, pool, dims
            )
            out.append(tables(d, eps, U_A, t_upper, runs, hint_time))
    text = "# Search with and without a hint\n\n" + "\n\n".join(out) + "\n"
    path = os.path.join(RESULTS_DIR, "hybrid", "tables.md")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hybrid vs purely numerical search.")
    parser.add_argument("--per-class", type=int, default=300)
    parser.add_argument("--dims", type=int, nargs="+", default=DIMENSIONS)
    parser.add_argument(
        "--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2)
    )
    args = parser.parse_args()
    main(args.per_class, args.workers, args.dims)
