"""
Classical SVD-based baselines for the largest Jordan block, computed from
the matrix A alone (plan ``plans/2026-10-24_baselines_and_final_experiments.md``,
§3.2-§3.4):

- R, numerical rank of the powers (Golub & Wilkinson 1976):
      m_R(A; tau) = min{p in 1..d : sigma_1(A^p) <= tau}   (d if none);
- S, greedy staircase (Kublanovskaya 1966, Ruhe 1970, Kagstrom & Ruhe 1980):
      number of levels of the unitary nilpotent staircase reduction with
      numerical nullity max(1, #{sigma_j <= tau}) per level.

The absolute tolerance tau is tuned per dimension d (and per baseline) on
the validation set ``val_d{d}.npz`` (training noise law) for interval
accuracy; ties go to the smallest tau. Padded test sets A_0 (+) 0_{d_2} of size
D = d_1 + d_2 use the tau tuned for D (the dimension the model sees).

All computations are float64 NumPy on the CPU (DirectML has no float64; the
work consists of many small SVDs), in ``WORKERS`` processes.

Outputs in ``--out`` (default ``RESULTS_DIR/baselines``):
    tau_d{d}.csv                  chosen tau and validation accuracy (reused
                                  if it exists, so jobs per d can share --out),
    validation_curve_d{d}.csv     validation accuracy for every tau of the grid,
    results_{d}.csv               test predictions (0-based classes) with the
    results_oplus_{d1}_{D}.csv    label, eps, kappa(S) and rho(A) columns, in
                                  the row order of the test file.

Run from the repository root, after ``make_data`` (kinds val, test, oplus):
    python -m jordan_transformer.baselines
    python -m jordan_transformer.baselines --dims 4 6 --pairs 5:6
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import scipy.linalg

from jordan_transformer.jordan import (
    OPLUS_DIMENSIONS,
    PHASE1_DIMENSIONS,
    PHASE2_DIMENSIONS,
    RESULTS_DIR,
    WORKERS,
    _map,
    data_path,
)

# Grid G of plan §3.4: tau = 10^(-12 + 0.25 i), i = 0..52.
TAU_GRID = 10.0 ** (-12 + 0.25 * np.arange(53))
ROWS_PER_TASK = 500  # matrices per worker task


def svd(M, compute_uv=True):
    """
    SVD of one matrix (or a stack): NumPy (LAPACK gesdd, divide and conquer),
    and on non-convergence LAPACK gesvd (QR iteration), which computes the
    same decomposition with a slower but more robust algorithm. gesdd
    occasionally fails on matrices with many tiny singular values, i.e. on
    nearly nilpotent ones (cluster run 547672, d = 50, 64).

    Returns (s, Vt) if ``compute_uv``, else s; s in descending order.
    """
    try:
        if compute_uv:
            _, s, Vt = np.linalg.svd(M)
            return s, Vt
        return np.linalg.svd(M, compute_uv=False)
    except np.linalg.LinAlgError:
        if M.ndim == 3:
            out = [svd(X, compute_uv) for X in M]
            return (
                tuple(np.stack(z) for z in zip(*out)) if compute_uv else np.stack(out)
            )
        if compute_uv:
            _, s, Vt = scipy.linalg.svd(M, lapack_driver="gesvd")
            return s, Vt
        return scipy.linalg.svd(M, compute_uv=False, lapack_driver="gesvd")


def power_norms(A):
    """
    sigma_1(A^p) = ||A^p||_2 for p = 1..d, powers by repeated
    right-multiplication A^p = A^{p-1} A in float64.

    Parameters:
        A: np.ndarray (N, d, d), float64.
    Returns:
        np.ndarray (N, d), column p-1 = ||A^p||_2.
    """
    d = A.shape[-1]
    out = np.empty(A.shape[:-1])
    X = A
    for p in range(d):
        if p > 0:
            X = X @ A
        out[:, p] = svd(X, compute_uv=False)[:, 0]
    return out


def rank_baseline(norms, tau):
    """
    Baseline R (plan §3.2): m_R = min{p : sigma_1(A^p) <= tau}, d if none.

    Parameters:
        norms: np.ndarray (N, d) from ``power_norms``.
        tau: float or np.ndarray (G,) of tolerances.
    Returns:
        np.ndarray (N,) or (N, G) of int, 1-based block sizes.
    """
    tau = np.asarray(tau, dtype=float)
    d = norms.shape[1]
    below = norms[:, :, None] <= tau.reshape(1, 1, -1)  # (N, d, G)
    # First p with sigma_1(A^p) <= tau; argmax returns 0 if there is none.
    m = np.where(below.any(axis=1), below.argmax(axis=1) + 1, d)
    return m[:, 0] if tau.ndim == 0 else m


def staircase_sizes(A, tau):
    """
    Greedy nilpotent staircase of one matrix (plan §3.3); returns the level
    sizes w_1, w_2, ... (the Weyr characteristic for an exact nilpotent A).

    One level, for the current trailing matrix M (n x n), starting at M = A:
    SVD M = U Sigma V^T, nullity w = max(1, #{sigma_j <= tau}); with
    V_rest = the right singular vectors of the n - w largest singular values,
    continue with M' = V_rest^T M V_rest (the neglected block column
    M V_null has norm sigma_{n-w+1}). Stop when n = 0.

    Parameters:
        A: np.ndarray (d, d), float64.
        tau: absolute tolerance.
    Returns:
        list of int.
    """
    M = A
    sizes = []
    while M.shape[0] > 0:
        s, Vt = svd(M)
        # w >= 1: A is assumed nilpotent; this also bounds the levels by d.
        w = max(1, int(np.sum(s <= tau)))
        V_rest = Vt[: M.shape[0] - w].T
        M = V_rest.T @ M @ V_rest
        sizes.append(w)
    return sizes


def staircase_levels(A, tau):
    """Baseline S (plan §3.3): number of staircase levels of one matrix
    (``staircase_sizes``), i.e. the predicted largest block (1-based)."""
    return len(staircase_sizes(A, tau))


def predict_rows(task):
    """
    Worker: both baselines on a block of matrices for the given tolerances.
    task = (A (n, d, d), taus_rank (G_R,), taus_staircase (G_S,)).
    Returns (rank (n, G_R), staircase (n, G_S)), 1-based.
    """
    A, taus_rank, taus_stair = task
    rank = rank_baseline(power_norms(A), taus_rank)
    stair = np.array([[staircase_levels(X, t) for t in taus_stair] for X in A])
    return rank, stair.reshape(len(A), len(taus_stair))


def predict(A, taus_rank, taus_stair, workers):
    """``predict_rows`` on all rows of A, in blocks of ``ROWS_PER_TASK``."""
    tasks = [
        (A[i : i + ROWS_PER_TASK], taus_rank, taus_stair)
        for i in range(0, len(A), ROWS_PER_TASK)
    ]
    parts = _map(predict_rows, tasks, workers)
    return (
        np.concatenate([p[0] for p in parts]),
        np.concatenate([p[1] for p in parts]),
    )


def interval_accuracy(pred, L, U):
    """Mean of [L <= m_hat <= U] per column; pred (N, G), L and U (N,)."""
    return np.mean((pred >= L[:, None]) & (pred <= U[:, None]), axis=0)


def tune_tau(pred, L, U, grid):
    """
    Plan §3.4: smallest tau of ``grid`` with the largest interval accuracy.
    Returns (tau, accuracy, accuracy curve (G,)).
    """
    acc = interval_accuracy(pred, L, U)
    i = int(np.argmax(acc))  # first, i.e. smallest, maximiser
    if i in (0, len(grid) - 1):
        print(f"  WARNING: tau = {grid[i]:.2e} is at the edge of the grid.")
    return grid[i], acc[i], acc


def load_raw(path):
    with np.load(path) as f:
        return {key: f[key] for key in f.files}


def test_frame(data, rank, stair):
    """Result table of a test set (0-based classes, like the network CSVs)."""
    return pd.DataFrame(
        {
            "lower_class": data["m_gen"] - 1,
            "upper_class": data["U"] - 1,
            "pred_rank": rank - 1,
            "pred_staircase": stair - 1,
            "E_norm": data["eps"],
            "S_cond": data["cond_S"],
            "rad": data["rho"],
        }
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dims", type=int, nargs="+", default=None)
    parser.add_argument(
        "--pairs",
        nargs="*",
        default=None,
        help="d1:D, D = d1 + d2 (no value: no padded sets)",
    )
    parser.add_argument("--out", default=os.path.join(RESULTS_DIR, "baselines"))
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()

    dims = PHASE1_DIMENSIONS + PHASE2_DIMENSIONS if args.dims is None else args.dims
    pairs = (
        OPLUS_DIMENSIONS
        if args.pairs is None
        else [tuple(int(x) for x in p.split(":")) for p in args.pairs]
    )
    os.makedirs(args.out, exist_ok=True)

    # ===== TUNING (validation sets) =====
    # One file per d, so that jobs for different dimensions can share --out;
    # an existing file is reused.
    taus = {}
    for d in sorted(set(dims) | {D for _, D in pairs}):
        tau_path = os.path.join(args.out, f"tau_d{d}.csv")
        if os.path.exists(tau_path):
            row = pd.read_csv(tau_path).iloc[0]
            taus[d] = (row["tau_rank"], row["tau_staircase"])
            print(f"d={d}: tau from {tau_path}")
            continue
        t0 = time.time()
        val = load_raw(data_path("val", d))
        rank, stair = predict(val["A"], TAU_GRID, TAU_GRID, args.workers)
        tau_r, acc_r, curve_r = tune_tau(rank, val["m_gen"], val["U"], TAU_GRID)
        tau_s, acc_s, curve_s = tune_tau(stair, val["m_gen"], val["U"], TAU_GRID)
        taus[d] = (tau_r, tau_s)
        pd.DataFrame(
            {"d": d, "tau": TAU_GRID, "acc_rank": curve_r, "acc_staircase": curve_s}
        ).to_csv(os.path.join(args.out, f"validation_curve_d{d}.csv"), index=False)
        pd.DataFrame(
            [
                {
                    "d": d,
                    "tau_rank": tau_r,
                    "val_acc_rank": acc_r,
                    "tau_staircase": tau_s,
                    "val_acc_staircase": acc_s,
                }
            ]
        ).to_csv(tau_path, index=False)
        print(
            f"d={d}: tau_rank={tau_r:.2e} (val acc {acc_r:.4f}), "
            f"tau_staircase={tau_s:.2e} (val acc {acc_s:.4f}), {time.time() - t0:.0f} s"
        )

    # ===== TESTS =====
    sets = [(d, d, f"results_{d}.csv") for d in dims] + [
        (d1, D, f"results_oplus_{d1}_{D}.csv") for d1, D in pairs
    ]
    for d, D, name in sets:
        out_path = os.path.join(args.out, name)
        if os.path.exists(out_path):
            print(f"{out_path} exists, skipped.")
            continue
        t0 = time.time()
        test = load_raw(data_path("test", d, pad_to=D))
        tau_r, tau_s = taus[D]
        rank, stair = predict(
            test["A"], np.array([tau_r]), np.array([tau_s]), args.workers
        )
        test_frame(test, rank[:, 0], stair[:, 0]).to_csv(out_path, index=False)
        print(f"{out_path}: {len(rank)} matrices, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
