"""
Out-of-distribution test (Sec. 4.2, Table 5): matrices with prescribed Segre
characteristics, constructed as T^[*] T and T T^[*] following Ran & Wojtylak
(paper ref. [23]).

| Matrix         | d  | Segre characteristic | expected class (m - 1) |
|----------------|----|----------------------|------------------------|
| T2* T2 (+) 0   | 9  | (3, 2, 2, 1)         | 2                      |
| T2 T2* (+) 0   | 9  | (2, 2, 2, 2)         | 1                      |
| T3* T3         | 13 | (3, 3, 3, 3, 1)      | 2                      |
| T3 T3*         | 12 | (4, 3, 3, 2)         | 3                      |

Each test matrix is A = A_0 + eps E with log(eps) ~ U(log 1e-7, log 1e-3).
Accuracy and accuracy@+-1 are reported per bin of rho(A).

Loads ``EXTENDED_CHECKPOINT`` and writes ``RESULTS_DIR/results_segre.csv``.

Run from the repository root:
    python -m jordan_transformer.test_segre
"""

import csv
import os
import random

import numpy as np
import torch

from jordan_transformer.jordan import (
    EXTENDED_CHECKPOINT,
    PHASE1_DIMENSIONS,
    PHASE2_DIMENSIONS,
    RESULTS_DIR,
    doubling_error,
    load_model,
    per_power_features,
)

NUM_SAMPLES = 10_000
EPS_RANGE = (1e-7, 1e-3)
MATRIX_LABELS = ["T* T", "T T*", "T* T (13x13)", "T T* (12x12)"]
EXPECTED_CLASSES = np.array([2, 1, 2, 3])
RHO_BINS = [0.0, 0.01, 0.03, 1.0]


def swap_blocks(M, i, j):
    """Set the two off-diagonal 2x2 identity blocks M[i:i+2, j:j+2] and
    M[j:j+2, i:i+2] (in place)."""
    M[i : i + 2, j : j + 2] = np.eye(2)
    M[j : j + 2, i : i + 2] = np.eye(2)


def classify(model, A):
    """
    Predicted class (argmax of q_hat) of A, or NaN if A fails the doubling
    test.
    """
    d = A.shape[0]
    powers = per_power_features(A)
    # TODO(A5): threshold differs from DOUBLING_TOL = 1e-12 used elsewhere;
    # to be reworked together with this experiment.
    if not doubling_error(powers) <= 1e-9:
        return np.nan
    features = torch.tensor(powers.reshape(1, d, d * d), dtype=torch.float32)
    with torch.no_grad():
        return torch.argmax(model(d, features)).item()


def perturb_and_classify(model, A0, eps):
    """
    A = A_0 + eps E, rescaled to rho(A) <= 1; returns (class, rho(A)).
    """
    d = A0.shape[0]
    # TODO(A5): E is normalised in the Frobenius norm, the paper states
    # ||E||_2 = 1; to be reworked together with this experiment.
    E = np.random.randn(d, d)
    E /= np.linalg.norm(E)
    A = A0 + eps * E
    rho = np.max(np.abs(np.linalg.eigvals(A)))
    # TODO(A5, A11): the rho-normalisation was disabled in generate_dataset;
    # A_0 here is not of the form (10) and its rho is not bounded by 1.1,
    # so whether to rescale has to be decided when reworking this experiment.
    if rho > 1:
        A /= rho
        rho = 1
    return classify(model, A), rho


def run_test(model, eps):
    """Build the four test matrices for one random draw and classify them.
    Returns a list of four (class, rho) pairs, in the order of MATRIX_LABELS."""
    # 4x4 building blocks
    T1 = np.zeros((4, 4))
    T1[:2, 0] = np.random.randn(2)
    T1[:2, 2] = np.random.randn(2)

    H1 = np.zeros((4, 4))
    H1[0, 0], H1[1, 1], H1[3, 2], H1[2, 3] = 1, 1, 1, 1

    K1 = np.diag(np.ones(2), k=2) + np.diag(np.ones(2), k=-2)

    # 8x8 operator T2 and its adjoint T2* = H2 T2^T K2
    H2 = np.zeros((8, 8))
    H2[:4, :4] = H1
    swap_blocks(H2, 4, 6)

    K2 = np.zeros((8, 8))
    K2[:4, :4] = K1
    swap_blocks(K2, 4, 6)

    T2 = np.zeros((8, 8))
    T2[:4, :4] = T1
    T2[:4, 5:7] = np.random.randn(4, 2)
    T2[5:7, :4] = np.random.randn(2, 4)
    T2[5:7, 5:7] = np.random.randn(2, 2)
    T2_star = H2 @ T2.T @ K2

    # 8x8 products cast to d = 9 via Eq. (14)
    TstarT = np.zeros((9, 9))
    TstarT[:8, :8] = T2_star @ T2
    TTstar = np.zeros((9, 9))
    TTstar[:8, :8] = T2 @ T2_star

    results = [
        perturb_and_classify(model, TstarT, eps),
        perturb_and_classify(model, TTstar, eps),
    ]

    # 12x13 operator T3 and its adjoint T3* = H3 T3^T K3
    H3 = np.zeros((13, 13))
    H3[:8, :8] = H2
    H3[8, 8] = 1
    swap_blocks(H3, 9, 11)

    K3 = np.zeros((12, 12))
    K3[:8, :8] = K2
    swap_blocks(K3, 8, 10)

    T3 = np.zeros((12, 13))
    T3[:8, :8] = T2
    T3[:8, 9:11] = np.random.randn(8, 2)
    T3[8:10, :8] = np.random.randn(2, 8)
    T3[8:10, 9:11] = np.random.randn(2, 2)
    T3_star = H3 @ T3.T @ K3

    results.append(perturb_and_classify(model, T3_star @ T3, eps))
    results.append(perturb_and_classify(model, T3 @ T3_star, eps))
    return results


np.random.seed(1234)
torch.manual_seed(1234)
random.seed(1234)

model = load_model(EXTENDED_CHECKPOINT, PHASE1_DIMENSIONS + PHASE2_DIMENSIONS)

# results[i, j] = (predicted class, rho) of matrix type j in draw i
results = np.array(
    [
        run_test(
            model,
            np.exp(np.random.uniform(np.log(EPS_RANGE[0]), np.log(EPS_RANGE[1]))),
        )
        for _ in range(NUM_SAMPLES)
    ],
    dtype=float,
)

os.makedirs(RESULTS_DIR, exist_ok=True)
with open(os.path.join(RESULTS_DIR, "results_segre.csv"), "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["matrix", "true_class", "pred_class", "rad"])
    for draw in results:
        for label, true_class, (pred, rho) in zip(
            MATRIX_LABELS, EXPECTED_CLASSES, draw
        ):
            writer.writerow([label, true_class, pred, rho])

# ===== METRICS PER rho BIN =====
predictions, radii = results[..., 0], results[..., 1]
for j, label in enumerate(MATRIX_LABELS):
    print(f"=== Matrix type: {label} ===")
    for b, (left, right) in enumerate(zip(RHO_BINS[:-1], RHO_BINS[1:])):
        is_last_bin = b == len(RHO_BINS) - 2
        upper = radii[:, j] <= right if is_last_bin else radii[:, j] < right
        mask = (radii[:, j] >= left) & upper & ~np.isnan(predictions[:, j])
        valid = predictions[mask, j]

        closing = "]" if is_last_bin else ")"
        print(f"  Radius bin: [{left:.6g}, {right:.6g}{closing}")
        print(f"  Valid examples:              {valid.size}")
        if valid.size == 0:
            continue
        errors = np.abs(valid - EXPECTED_CLASSES[j])
        print(f"  Exact accuracy:              {np.mean(errors == 0)}")
        print(f"  Accuracy @ +-1:              {np.mean(errors <= 1)}")
    print()
