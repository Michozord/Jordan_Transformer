"""
Fig. 2: interval target q (Eq. (target)) vs. the predicted distribution
q_hat of the network for one test matrix, and the quantile decision rule
m_hat = min{k : F_hat_k >= alpha*} (plan 2026-10-24_baselines_and_final_
experiments, §8.2).

The matrix is row ``--row`` of the stored test set ``test_d{d}.npz``; the
default (d = 12, row 19653, eps = 3.2e-4, [m_L, m_U] = [5, 7]) was chosen
with seed 0 of the final run so that the interval lies in the middle of the
classes, m_U = m_L + 2, q_hat is spread over the interval with its argmax
inside it (6), and the quantile prediction equals m_L.

Top panel: q and q_hat; bottom panel: predicted CDF F_hat with the level
alpha* and the prediction m_hat. Saves ``FIGURES_DIR/j8_target_example.pdf``.

Run from the repository root with float64 powers:
    JORDAN_POWERS=double python -m jordan_transformer.plot_target \\
        --run runs/final2/final_548965/seed0 --data runs/final/final_data
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from plt_dict import matplotlib_update
from jordan_transformer.jordan import (
    FIGURES_DIR,
    interval_target,
    load_model,
    network_input,
    power_storage,
    predict_logits,
    quantile_prediction,
)

TARGET_COLOR = "#d9a520"
NETWORK_COLOR = "#1f2f7a"


def main():
    parser = argparse.ArgumentParser(description="Fig. 2: target vs. prediction.")
    parser.add_argument("--run", required=True, help="seed dir of the final run")
    parser.add_argument("--data", required=True, help="dir with test_d{d}.npz")
    parser.add_argument("--d", type=int, default=12)
    parser.add_argument("--row", type=int, default=19653)
    parser.add_argument("--figures", default=FIGURES_DIR)
    args = parser.parse_args()
    d = args.d

    with np.load(os.path.join(args.data, f"test_d{d}.npz")) as f:
        A, L, U, eps = (
            f["A"][args.row],
            int(f["m_gen"][args.row]),
            int(f["U"][args.row]),
            f["eps"][args.row],
        )
    alpha = float(
        pd.read_csv(os.path.join(args.run, "results", f"alpha_d{d}.csv"))["alpha"].iloc[
            0
        ]
    )

    model = load_model(
        os.path.join(args.run, "checkpoints", "model_jordan_modified.pth")
    )
    logits = predict_logits(
        model, d, power_storage(network_input(A)[None], "cpu"), "cpu"
    )
    q_hat = torch.softmax(logits.double(), dim=-1).numpy()[0]
    F_hat = np.cumsum(q_hat)
    m_hat = int(quantile_prediction(logits, alpha)[0])
    q = interval_target(L, U, d).numpy()
    print(
        f"eps = {eps:.2e}, [m_L, m_U] = [{L}, {U}], alpha* = {alpha}, m_hat = {m_hat}, "
        f"argmax = {q_hat.argmax() + 1}, q_hat = {np.round(q_hat, 3)}"
    )

    matplotlib_update()
    k = np.arange(1, d + 1)
    fig, (ax1, ax2) = plt.subplots(
        2, 1, sharex=True, figsize=(5, 3.6), gridspec_kw={"height_ratios": [2, 1.2]}
    )

    # Top: interval target and predicted distribution.
    ax1.axvspan(L - 0.5, U + 0.5, color=TARGET_COLOR, alpha=0.08, lw=0)
    ax1.bar(
        k,
        q,
        width=0.8,
        color=TARGET_COLOR,
        alpha=0.45,
        edgecolor=TARGET_COLOR,
        label=r"target $q$",
    )
    ax1.bar(k, q_hat, width=0.4, color=NETWORK_COLOR, label=r"prediction $\hat q$")
    ax1.set_ylabel("probability")
    ax1.set_ylim(0, max(q.max(), q_hat.max()) * 1.3)
    ax1.text(
        (L + U) / 2,
        ax1.get_ylim()[1] * 0.97,
        rf"$[m_L, m_U] = [{L}, {U}]$",
        ha="center",
        va="top",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0},
    )
    ax1.legend(loc="upper left", frameon=False)

    # Bottom: predicted CDF, level alpha*, quantile prediction.
    ax2.step(k, F_hat, where="mid", color=NETWORK_COLOR, lw=1.2)
    ax2.plot(k, F_hat, "o", color=NETWORK_COLOR, ms=3)
    ax2.axhline(alpha, color="0.4", ls="--", lw=0.9)
    ax2.text(
        d + 0.4,
        alpha,
        rf"$\alpha = {alpha:.2f}$",
        va="bottom",
        ha="right",
        color="0.3",
    )
    ax2.plot([m_hat], [F_hat[m_hat - 1]], "o", ms=7, mfc="none", mec="crimson", mew=1.3)
    ax2.annotate(
        rf"$\hat m = {m_hat}$: first $m$ with CDF $\geqslant \alpha$",
        xy=(m_hat, F_hat[m_hat - 1]),
        xytext=(m_hat + 1.3, 0.62),
        arrowprops={"arrowstyle": "->", "color": "crimson", "lw": 0.9},
        color="crimson",
    )
    ax2.set_ylabel("predicted CDF")
    ax2.set_ylim(-0.05, 1.08)
    ax2.set_xlabel(r"block size $m$")
    ax2.set_xticks(k)

    for ax in (ax1, ax2):
        ax.axvline(m_hat, color="crimson", ls=":", lw=0.9)
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)

    fig.align_ylabels((ax1, ax2))
    os.makedirs(args.figures, exist_ok=True)
    path = os.path.join(args.figures, "j8_target_example.pdf")
    fig.savefig(path)
    fig.savefig(path[:-4] + ".png", dpi=200)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
