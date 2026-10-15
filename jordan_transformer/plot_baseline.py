"""
Fig. 4: accuracy of the model vs. a rank-based numerical baseline for d = 28,
as a function of (a) eps and (b) rho(A).

The baseline predicts the index of nilpotency, i.e. the smallest k with
numerical rank(A^k) = 0, cf. Eq. (9).

Reads the model results ``RESULTS_DIR/results_28.csv`` (written by
``test.py``) and saves ``FIGURES_DIR/j8_naive_a.pdf`` and
``FIGURES_DIR/j8_naive_b.pdf``.

Run from the repository root:
    python -m jordan_transformer.plot_baseline
"""

# TODO(A2): the baseline has to be reworked before rerunning this figure:
#   - the rank tolerance uses the true eps of each matrix (oracle),
#   - the baseline is evaluated without the doubling filter, on different
#     matrices than the model,
#   - baseline classes are 1-based, model classes in the CSV are 0-based.

import os
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plt_dict import matplotlib_update
from jordan_transformer.jordan import FIGURES_DIR, RESULTS_DIR, generate_matrix

D = 28
MATRICES_PER_CLASS = 1000


def naive_classifier(A, eps):
    """
    Smallest k with numerical rank(A^k) = 0 (or with a rank increase, which
    can only be caused by round-off); d if no such k < d exists.
    """
    k = 1
    d = A.shape[0]
    A_pow = np.eye(d)
    rk_prev = d
    while k < d:
        A_pow = A_pow @ A
        rk = np.linalg.matrix_rank(A_pow, rtol=eps * d if eps > 0 else None)
        if rk == 0 or rk > rk_prev:
            return k
        rk_prev = rk
        k += 1
    return k


def plot_acc_vs_metric(ax, df, metric, bins, k, label, color, marker):
    """
    Plot accuracy and accuracy@+-k of ``df`` (columns true_class, pred_class,
    ``metric``) in bins of ``metric``. Bins are right-closed; the first
    includes its left edge. Points are placed at the geometric mean of the
    smallest and largest value in the bin (0 for the bin containing 0).
    """
    data = df[["true_class", "pred_class", metric]].dropna().copy()
    data["bin"] = pd.cut(data[metric], bins=bins, include_lowest=True, right=True)
    data["acc"] = data["true_class"] == data["pred_class"]
    data["acc_k"] = np.abs(data["true_class"] - data["pred_class"]) <= k

    grouped = data.groupby("bin", observed=True)
    left = grouped[metric].min()
    right = grouped[metric].max()
    centers = [0 if l == 0 else np.sqrt(l * r) for l, r in zip(left, right)]

    ax.plot(
        centers,
        grouped["acc"].mean().values,
        linestyle="-",
        marker=marker,
        color=color,
        label=f"{label} (Acc)",
    )
    ax.plot(
        centers,
        grouped["acc_k"].mean().values,
        linestyle=":",
        marker=marker,
        linewidth=2,
        color=color,
        label=f"{label} (Acc@$\\pm${k})",
    )


matplotlib_update()
np.random.seed(123)
random.seed(123)

# ===== BASELINE =====
naive_results = []
for m in range(1, D + 1):
    for _ in range(MATRICES_PER_CLASS):
        if np.random.uniform(0, 1) < 0.1:
            eps = 0.0
        else:
            eps = np.exp(np.random.uniform(np.log(1e-8), np.log(0.1)))

        # No rho-normalisation, consistent with generate_dataset (the former
        # normalisation here was a no-op: rad /= rad; A /= rad).
        A, rad, *_ = generate_matrix(D, m, eps)
        naive_results.append(
            {
                "true_class": m,
                "pred_class": naive_classifier(A, eps),
                "rad": rad,
                "E_norm": eps,
            }
        )
naive_results = pd.DataFrame(naive_results)

# ===== MODEL =====
nn_results = pd.read_csv(os.path.join(RESULTS_DIR, f"results_{D}.csv"))
# The (unchanged) baseline is compared with the generator label m, which is
# the certified lower bound L; to be reworked together with the baseline (A2).
nn_results = nn_results.rename(columns={"lower_class": "true_class"})

nn_results = nn_results[nn_results["E_norm"] <= 0.1]
naive_results = naive_results[naive_results["E_norm"] <= 0.1]

# ===== PLOTS =====
for metric, bins, xlabel, filename in [
    ("E_norm", np.r_[0, np.logspace(-8, -1, 20)], "$\\varepsilon$", "j8_naive_a.pdf"),
    # rho(A) <= 1 + eps_max = 1.1 without rho-normalisation
    ("rad", np.linspace(0, 1.1, 23), "$\\rho(A)$", "j8_naive_b.pdf"),
]:
    fig, ax = plt.subplots(figsize=(5, 2.5))
    plot_acc_vs_metric(
        ax, naive_results, metric, bins, 2, "Baseline", "darkgoldenrod", "x"
    )
    plot_acc_vs_metric(ax, nn_results, metric, bins, 2, "NN", "navy", "o")
    if metric == "E_norm":
        ax.set_xscale("symlog", linthresh=1e-8)
    ax.legend()
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Accuracy")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.savefig(os.path.join(FIGURES_DIR, filename))
    plt.show()
