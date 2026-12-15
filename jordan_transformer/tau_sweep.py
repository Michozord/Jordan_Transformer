"""
Sensitivity of the classical baselines to the tolerance tau
(plan ``plans/2026-12-09_tau_sensitivity.md``).

For each method (rank of powers, staircase; ``baselines.py``) and dimension
d, the baseline is evaluated on the test set at tau_k = tau* 10^k,
k in K_OFFSETS, where tau* is the tolerance tuned on the validation set
(``tau_d{d}.csv``). The figure shows the interval accuracy
1{m_L <= m_hat <= m_U} against the generator block size m = m_L, one curve
per tau, in three stacked eps panels; the network (mean over the seeds of
``--runs``) is drawn as a reference.

Predictions are cached in ``--out``/tau_sweep_d{d}.csv (0-based classes,
only rows with eps >= EPS_MIN, column ``row`` = index in the test file).
Figures: ``--out``/tau_sweep_{rank,staircase}_d{d}.pdf (+ .png preview).

Run from the repository root (test sets from ``make_data --kind test`` in
JORDAN_DATA_DIR):
    python -m jordan_transformer.tau_sweep --dims 28 50 \\
        --baselines runs/final/final_baselines \\
        --runs runs/final2/final_548965/seed{0..4} --out runs/tau_sweep
"""

import argparse
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plt_dict import matplotlib_update
from jordan_transformer.baselines import load_raw, predict
from jordan_transformer.jordan import WORKERS, data_path
from jordan_transformer.make_tables import results_dir

K_OFFSETS = [-1.0, -0.5, 0.0, 0.5, 1.0]  # tau_k = tau* 10^k (plan, Notation)
EPS_MIN = 1e-5  # lower end of the first panel
# (lo, hi, lo_closed, title): the panels of plot_block_size.py --eps-min 1e-5.
PANELS = [
    (EPS_MIN, 1e-3, True, "$\\varepsilon \\in [10^{-5}, 10^{-3}]$"),
    (1e-3, 1e-2, False, "$\\varepsilon \\in (10^{-3}, 10^{-2}]$"),
    (1e-2, 1e-1, False, "$\\varepsilon \\in (10^{-2}, 10^{-1}]$"),
]
METHODS = {"rank": "Rank of powers", "staircase": "Staircase"}


def column(method, k):
    """Name of the prediction column of ``method`` at tau* 10^k."""
    return f"{method}_k{k:+.1f}"


def compute(d, tau_star, workers):
    """
    Both baselines on the test matrices of dimension d with eps >= EPS_MIN,
    at tau* 10^k for k in K_OFFSETS.

    Parameters:
        d: dimension of the test set ``test_d{d}.npz``.
        tau_star: dict method -> tuned tau*.
    Returns:
        pd.DataFrame with ``row``, ``lower_class``, ``upper_class``,
        ``E_norm`` and one 0-based prediction column per (method, k).
    """
    test = load_raw(data_path("test", d))
    rows = np.flatnonzero(test["eps"] >= EPS_MIN)
    factors = 10.0 ** np.array(K_OFFSETS)
    rank, stair = predict(
        test["A"][rows],
        tau_star["rank"] * factors,
        tau_star["staircase"] * factors,
        workers,
    )
    out = pd.DataFrame(
        {
            "row": rows,
            "lower_class": test["m_gen"][rows] - 1,
            "upper_class": test["U"][rows] - 1,
            "E_norm": test["eps"][rows],
        }
    )
    for i, k in enumerate(K_OFFSETS):
        out[column("rank", k)] = rank[:, i] - 1  # 1-based -> 0-based classes
        out[column("staircase", k)] = stair[:, i] - 1
    return out


def accuracy_by_m(df, pred, mask, d):
    """Interval accuracy of column ``pred`` per m = 1..d over rows in mask."""
    hit = (df[pred] >= df["lower_class"]) & (df[pred] <= df["upper_class"])
    m = df["lower_class"] + 1
    s = hit[mask].astype(float).groupby(m[mask]).mean()
    return s.reindex(np.arange(1, d + 1)).to_numpy()


def panel_mask(eps, lo, hi, lo_closed):
    return ((eps >= lo) if lo_closed else (eps > lo)) & (eps <= hi)


def plot(sweep, nets, d, method, tau_star, out_dir):
    """
    One figure: 3 eps panels, interval accuracy vs m for every tau_k of
    ``method``; network mean (over ``nets``, rows aligned with the test
    file) as a dashed grey reference.
    """
    ms = np.arange(1, d + 1)
    # Sequential single-hue ramp, light (small tau) -> dark (large tau); the
    # tuned tau* is drawn thicker.
    colors = plt.cm.Blues(np.linspace(0.35, 1.0, len(K_OFFSETS)))
    fig, axes = plt.subplots(len(PANELS), 1, figsize=(5, 6.2), sharex=True, sharey=True)
    for ax, (lo, hi, lo_closed, title) in zip(axes, PANELS):
        mask = panel_mask(sweep["E_norm"], lo, hi, lo_closed)
        if nets:
            net = np.mean(
                [
                    accuracy_by_m(
                        n, "pred_alpha", panel_mask(n["E_norm"], lo, hi, lo_closed), d
                    )
                    for n in nets
                ],
                axis=0,
            )
            ax.plot(ms, net, "--", color="0.45", lw=1.2, label="Network", zorder=1)
        for k, c in zip(K_OFFSETS, colors):
            tau_exp = np.log10(tau_star) + k
            label = f"$\\tau = 10^{{{tau_exp:g}}}$" + (" ($\\tau^*$)" if k == 0 else "")
            ax.plot(
                ms,
                accuracy_by_m(sweep, column(method, k), mask, d),
                "-",
                marker="o",
                ms=2.5 if k else 3.5,
                lw=2.2 if k == 0 else 1.2,
                color=c,
                label=label,
                zorder=3 if k == 0 else 2,
            )
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Acc")
        ax.grid(True, linestyle=":", alpha=0.6)
    axes[0].set_ylim(0, 1.03)
    axes[-1].set_xlim(0.5, d + 0.5)
    axes[-1].set_xlabel("generator block size $m = m_L$")
    fig.suptitle(f"{METHODS[method]}, $d = {d}$", fontsize=11)
    # Legend below the panels, so that it covers no curve.
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        fontsize="x-small",
        frameon=False,
    )
    out = os.path.join(out_dir, f"tau_sweep_{method}_d{d}")
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=200)
    plt.close(fig)
    print(f"saved {out}.pdf/.png")


def main():
    parser = argparse.ArgumentParser(description="Baselines vs tau.")
    parser.add_argument("--dims", type=int, nargs="+", default=[28, 50])
    parser.add_argument("--baselines", required=True, help="dir with tau_d{d}.csv")
    parser.add_argument("--runs", nargs="*", default=[], help="network seeds")
    parser.add_argument("--out", default=os.path.join("runs", "tau_sweep"))
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()

    matplotlib_update()
    os.makedirs(args.out, exist_ok=True)
    for d in args.dims:
        row = pd.read_csv(os.path.join(args.baselines, f"tau_d{d}.csv")).iloc[0]
        tau_star = {"rank": row["tau_rank"], "staircase": row["tau_staircase"]}
        path = os.path.join(args.out, f"tau_sweep_d{d}.csv")
        if os.path.exists(path):
            sweep = pd.read_csv(path)
            print(f"{path}: cached")
        else:
            t0 = time.time()
            sweep = compute(d, tau_star, args.workers)
            sweep.to_csv(path, index=False)
            print(f"{path}: {len(sweep)} matrices, {time.time() - t0:.0f} s")

        # Network results: same test file, same row order (checked).
        name = f"results_{d}.csv"
        nets = []
        for run in args.runs:
            n = pd.read_csv(os.path.join(results_dir(run), name))
            n = n.iloc[sweep["row"].to_numpy()].reset_index(drop=True)
            assert (n["lower_class"].values == sweep["lower_class"].values).all()
            assert np.allclose(n["E_norm"].values, sweep["E_norm"].values)
            nets.append(n)
        for method in METHODS:
            plot(sweep, nets, d, method, tau_star[method], args.out)


if __name__ == "__main__":
    main()
