"""
Interval accuracy (Acc) and Acc@+-1 of the network and of the two
classical baselines (``baselines.py``: rank of the powers, staircase) for
d = 28, as a function of (a) eps and (b) rho(A). All methods are evaluated
on the same test matrices (plan 2026-10-24_baselines_and_final_experiments,
§3.4-§3.5); the network curves are averaged over the seeds of ``--runs``.

Reads ``results_{d}.csv`` (``--d``, default 28) from every directory of
``--runs`` and from ``--baselines`` and saves ``j8_naive_a.pdf`` and
``j8_naive_b.pdf`` to ``--figures`` (default ``FIGURES_DIR``).

This figure was in an earlier version of the paper; it is not in the NLAA
article, whose Fig. 3 is made by ``plot_block_size.py --paper --set fig``.

Run from the repository root:
    python -m jordan_transformer.plot_baseline --runs runs/seed0 runs/seed1 \\
        --baselines runs/baselines
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plt_dict import matplotlib_update
from jordan_transformer.jordan import FIGURES_DIR, RESULTS_DIR
from jordan_transformer.make_tables import results_dir

# (label, prediction column, color, marker); network first.
CURVES = [
    ("Network", None, "navy", "o"),  # column chosen by --network-pred
    ("Rank of powers", "pred_rank", "darkgoldenrod", "x"),
    ("Staircase", "pred_staircase", "seagreen", "s"),
]


def binned_accuracy(frames, pred, metric, bins):
    """
    Acc and Acc@+-1 of ``pred`` w.r.t. [lower_class, upper_class] in the
    right-closed bins of ``metric`` (the first includes its left edge),
    averaged over ``frames``. Returns (centers, acc, acc1) for the non-empty
    bins; a center is the geometric mean of the smallest and largest value in
    the bin (0 for the bin containing 0).
    """
    accs, acc1s = [], []
    for df in frames:
        dist = np.maximum(
            np.maximum(df["lower_class"] - df[pred], 0), df[pred] - df["upper_class"]
        )
        data = pd.DataFrame(
            {
                "x": df[metric],
                "bin": pd.cut(df[metric], bins=bins, include_lowest=True),
                "acc": dist == 0,
                "acc1": dist <= 1,
            }
        )
        grouped = data.groupby("bin", observed=True)
        accs.append(grouped["acc"].mean())
        acc1s.append(grouped["acc1"].mean())
        left, right = grouped["x"].min(), grouped["x"].max()
    centers = [0 if l == 0 else np.sqrt(l * r) for l, r in zip(left, right)]
    return (
        centers,
        pd.concat(accs, axis=1).mean(axis=1),
        pd.concat(acc1s, axis=1).mean(axis=1),
    )


def main():
    parser = argparse.ArgumentParser(description="Acc vs eps and rho(A).")
    parser.add_argument("--runs", nargs="+", default=[RESULTS_DIR])
    parser.add_argument("--baselines", default=os.path.join(RESULTS_DIR, "baselines"))
    parser.add_argument("--d", type=int, default=28)
    parser.add_argument("--figures", default=FIGURES_DIR)
    # Quantile rule of plan 2026-10-24 §8.2 (default) or the argmax.
    parser.add_argument(
        "--network-pred", default="pred_alpha", choices=["pred_alpha", "pred_class"]
    )
    args = parser.parse_args()

    matplotlib_update()
    name = f"results_{args.d}.csv"
    network = [pd.read_csv(os.path.join(results_dir(run), name)) for run in args.runs]
    baselines = pd.read_csv(os.path.join(args.baselines, name))

    for metric, bins, xlabel, filename in [
        (
            "E_norm",
            np.r_[0, np.logspace(-8, -1, 20)],
            "$\\varepsilon$",
            "j8_naive_a.pdf",
        ),
        # rho(A) <= 1 + eps_max = 1.1 without rho-normalisation
        ("rad", np.linspace(0, 1.1, 23), "$\\rho(A)$", "j8_naive_b.pdf"),
    ]:
        fig, ax = plt.subplots(figsize=(5, 2.5))
        for label, pred, color, marker in CURVES:
            frames = network if pred is None else [baselines]
            pred = pred or args.network_pred
            x, acc, acc1 = binned_accuracy(frames, pred, metric, bins)
            ax.plot(
                x, acc.values, "-", marker=marker, color=color, label=f"{label} (Acc)"
            )
            ax.plot(
                x,
                acc1.values,
                ":",
                marker=marker,
                linewidth=2,
                color=color,
                label=f"{label} (Acc@$\\pm$1)",
            )
        if metric == "E_norm":
            ax.set_xscale("symlog", linthresh=1e-8)
        ax.legend(fontsize="x-small")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Accuracy")
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.savefig(os.path.join(args.figures, filename))
        plt.close(fig)


if __name__ == "__main__":
    main()
