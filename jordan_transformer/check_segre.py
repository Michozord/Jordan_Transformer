"""
Verification of the reworked Segre test (plan
``plans/2026-10-31_segre_ood_rework.md``, §5, checks 2-5; check 1 runs inside
``test_segre``).

  2. witness: residual of the computed Jordan basis of A_0 at eps = 0; on
     matrices of the form (4.1) with known (S, J) the witness is accepted;
  3. ``direct_upper_bound`` >= L on stored test sets; agreement with the
     stored U (computed from the generator);
  4. prediction path: quantile-rule predictions and baselines reproduce the
     stored predictions on a subset of a stored test set;
  5. hand example J_(3,2), eps = 0: L = U = 3.

Run from the repository root with float64 powers:
    JORDAN_POWERS=double python -m jordan_transformer.check_segre \\
        --data runs/final/final_data --run runs/final2/final_548965/seed0 \\
        --baselines runs/final/final_baselines
"""

import argparse
import os
import random

import numpy as np
import pandas as pd

from jordanutils import get_device
from jordan_transformer.baselines import predict as baseline_predict
from jordan_transformer.jordan import KAPPA_FACTOR, generate_matrix
from jordan_transformer.test_segre import (
    MATRIX_TYPES,
    direct_upper_bound,
    jordan_witness,
    label_sample,
    network_predictions,
    read_taus,
    segre_matrices,
    structure_ok,
    witness_check,
)


def block_sizes(J):
    """Jordan block sizes of a nilpotent Jordan matrix J (superdiagonal runs)."""
    sizes, run = [], 1
    for x in np.diag(J, k=1):
        if x == 1.0:
            run += 1
        else:
            sizes.append(run)
            run = 1
    sizes.append(run)
    return tuple(sorted(sizes, reverse=True))


def check_witness(n_draws=50):
    print("2. Witness")
    np.random.seed(0)
    worst = {label: 0.0 for label, _, _ in MATRIX_TYPES}
    for _ in range(n_draws):
        for (label, _, segre), A0 in zip(MATRIX_TYPES, segre_matrices()):
            S, J = jordan_witness(A0, segre)
            res = np.linalg.norm(np.linalg.solve(S, A0 @ S) - J, 2)
            worst[label] = max(worst[label], res)
    for label, res in worst.items():
        status = "ok" if res <= 1e-6 else "FAILED"
        print(f"   {label}: max ||S^-1 A0 S - J|| at eps = 0: {res:.1e} [{status}]")

    np.random.seed(1)
    random.seed(1)
    accepted, ratios = 0, []
    n = 0
    for d, m in [(9, 3), (9, 5), (12, 4), (13, 6)]:
        for _ in range(25):
            A, _, cond_S, _, _, J0 = generate_matrix(d, m, 0.0)
            segre = block_sizes(J0)
            S, J = jordan_witness(A, segre)
            kappa, _, ok = witness_check(S, J, A, KAPPA_FACTOR * d)
            accepted += ok
            ratios.append(kappa / cond_S)
            n += 1
    print(
        f"   form (10), eps = 0: accepted {accepted}/{n}; "
        f"kappa_witness / kappa(S): median {np.median(ratios):.2f}, max {np.max(ratios):.2f}"
    )


def check_upper_bound(data_dir, n=1000):
    print("3. Direct upper bound vs stored labels")
    rng = np.random.default_rng(0)
    for d in (9, 12):
        with np.load(os.path.join(data_dir, f"test_d{d}.npz")) as f:
            idx = np.sort(rng.choice(len(f["m_gen"]), n, replace=False))
            A, L, U = f["A"][idx], f["m_gen"][idx], f["U"][idx]
        Ud = np.array([direct_upper_bound(M, KAPPA_FACTOR * d) for M in A])
        status = "ok" if np.all(Ud >= L) else "FAILED"
        print(
            f"   d={d}: U_direct >= L for {np.mean(Ud >= L):.4f} [{status}]; "
            f"U_direct = U {np.mean(Ud == U):.3f}, > U {np.mean(Ud > U):.3f}, < U {np.mean(Ud < U):.3f}"
        )


def check_predictions(data_dir, run_dir, baseline_dir, n=2000):
    print("4. Prediction path (d = 9)")
    d = 9
    with np.load(os.path.join(data_dir, f"test_d{d}.npz")) as f:
        rng = np.random.default_rng(1)
        idx = np.sort(rng.choice(len(f["m_gen"]), n, replace=False))
        A = f["A"][idx]
    stored_net = pd.read_csv(os.path.join(run_dir, "results", f"results_{d}.csv"))
    stored_base = pd.read_csv(os.path.join(baseline_dir, f"results_{d}.csv"))

    pred = network_predictions(run_dir, A, d, get_device())
    agree = np.mean(pred - 1 == stored_net["pred_alpha"].values[idx])
    print(f"   network (quantile rule) = stored pred_alpha: {agree:.4f}")

    tau_rank, tau_stair = read_taus(baseline_dir, d)
    rank, stair = baseline_predict(A, np.array([tau_rank]), np.array([tau_stair]), 1)
    print(
        f"   rank = stored: {np.mean(rank[:, 0] - 1 == stored_base['pred_rank'].values[idx]):.4f}; "
        f"staircase = stored: {np.mean(stair[:, 0] - 1 == stored_base['pred_staircase'].values[idx]):.4f}"
    )


def check_hand_example():
    print("5. Hand example J_(3,2), eps = 0")
    A0 = np.zeros((5, 5))
    A0[0, 1] = A0[1, 2] = A0[3, 4] = 1.0
    ok, kappa, r, L, U = label_sample(A0, A0.copy(), (3, 2))
    status = "ok" if (ok and L == 3 and U == 3) else "FAILED"
    print(
        f"   structure {ok}, kappa {kappa:.3f}, r {r:.1e}, L = {L}, U = {U} [{status}]"
    )
    print(
        f"   structure check on a wrong Segre (3,1,1): {structure_ok(A0, (3, 1, 1))} (expected False)"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--baselines", required=True)
    args = parser.parse_args()
    check_hand_example()
    check_witness()
    check_upper_bound(args.data)
    check_predictions(args.data, args.run, args.baselines)


if __name__ == "__main__":
    main()
