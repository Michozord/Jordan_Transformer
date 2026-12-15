"""
Interval accuracy (Acc, solid) and Acc@+-1 (dashed) of the network and of
the two classical baselines (``baselines.py``: rank of the powers,
staircase) as a function of the generator block size m = m_L, one panel per
range of the perturbation magnitude eps (stacked vertically, shared x axis).

Acc of a prediction m_hat is 1{m_L <= m_hat <= m_U} and Acc@+-1 is
1{m_L - 1 <= m_hat <= m_U + 1}, the metrics of the paper's tables. The
network curves are the mean over the seeds of ``--runs`` (quantile rule
``pred_alpha`` by default). The baselines are deterministic. All methods
are evaluated on the same test matrices (the row order of the CSV files is
checked).

Reads ``results_{d}.csv`` (``results_{set}_{d}.csv`` with ``--set``) from
every directory of ``--runs`` and from ``--baselines``; saves
``acc_pm1_vs_m_d{d}[suffix].pdf`` (and a .png preview) to ``--figures``.

Fig. 3 of the paper (Sec. 5.2) is ``--paper --set fig`` on the outputs of
``eval_figure_set.py``; the file ``acc_pm1_vs_m_d50_paper_fig.pdf`` is
copied to ``latex/images/acc_vs_m_d50.pdf``:
    python -m jordan_transformer.plot_block_size --paper --set fig \\
        --runs runs/figure_set/seed{0..4} --baselines runs/figure_set \\
        --figures runs/figure_set/figs

Run from the repository root:
    python -m jordan_transformer.plot_block_size \\
        --runs runs/final2/final_548965/seed{0..4} \\
        --baselines runs/final/final_baselines --figures runs/final2/figs
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plt_dict import matplotlib_update
from jordan_transformer.jordan import FIGURES_DIR, RESULTS_DIR
from jordan_transformer.make_tables import results_dir

# Right-closed eps ranges of the panels (the paper's table bins; eps = 0 is
# left out).
EPS_BINS = [(0.0, 1e-3), (1e-3, 1e-2), (1e-2, 1e-1)]
EPS_LABELS = [
    "$\\varepsilon \\in (0, 10^{-3}]$",
    "$\\varepsilon \\in (10^{-3}, 10^{-2}]$",
    "$\\varepsilon \\in (10^{-2}, 10^{-1}]$",
]
# (label, color, marker), same as plot_baseline.py.
STYLE = {
    "Network": ("navy", "o"),
    "Rank of powers": ("darkgoldenrod", "x"),
    "Staircase": ("seagreen", "s"),
}


def interval_hit(df, pred, tol=0):
    """
    1{lower_class - tol <= pred <= upper_class + tol} per row (0-based
    classes): Acc for tol = 0, Acc@+-1 for tol = 1 (distance of the
    prediction to the interval [m_L, m_U] at most tol, as in plot_baseline).
    """
    return (df[pred] >= df["lower_class"] - tol) & (df[pred] <= df["upper_class"] + tol)


def accuracy_by_m(hit, m, mask, d):
    """
    Mean of ``hit`` over the rows in ``mask`` for each m = 1..d.

    Returns np.ndarray (d,), NaN where no row has that m.
    """
    s = pd.Series(hit[mask].astype(float)).groupby(m[mask]).mean()
    return s.reindex(np.arange(1, d + 1)).to_numpy()


def main():
    parser = argparse.ArgumentParser(description="Acc vs block size m.")
    parser.add_argument("--runs", nargs="+", default=[RESULTS_DIR])
    parser.add_argument("--baselines", default=os.path.join(RESULTS_DIR, "baselines"))
    parser.add_argument("--d", type=int, default=50)
    parser.add_argument("--figures", default=FIGURES_DIR)
    parser.add_argument(
        "--network-pred", default="pred_alpha", choices=["pred_alpha", "pred_class"]
    )
    parser.add_argument(
        "--eps-min",
        type=float,
        default=None,
        help="if given, the first panel is the closed range [eps_min, 1e-3] "
        "instead of (0, 1e-3]",
    )
    parser.add_argument(
        "--paper",
        action="store_true",
        help="article layout: panels eps in (1e-3, 1e-2] and (1e-2, 1e-1] in one "
        "row, labelled (a), (b), no titles (they go to the caption)",
    )
    parser.add_argument(
        "--set",
        default="",
        help="read results_{set}_{d}.csv instead of results_{d}.csv, e.g. 'fig' "
        "for the set of eval_figure_set.py (plan 2026-12-09_figure_set_d50)",
    )
    args = parser.parse_args()

    # Panels as (lo, hi, lo_closed, title).
    panels = [(lo, hi, False, t) for (lo, hi), t in zip(EPS_BINS, EPS_LABELS)]
    suffix = ""
    if args.eps_min is not None:
        exp = np.log10(args.eps_min)
        lo_tex = f"10^{{{exp:g}}}" if exp == round(exp) else f"{args.eps_min:g}"
        panels[0] = (
            args.eps_min,
            1e-3,
            True,
            f"$\\varepsilon \\in [{lo_tex}, 10^{{-3}}]$",
        )
        suffix = f"_epsmin{args.eps_min:g}"
    if args.paper:
        # Article layout: only the two large-eps panels, side by side.
        panels = panels[1:]
        suffix = "_paper"

    matplotlib_update()
    d = args.d
    name = f"results_{args.set}_{d}.csv" if args.set else f"results_{d}.csv"
    if args.set:
        suffix += f"_{args.set}"
    nets = [pd.read_csv(os.path.join(results_dir(run), name)) for run in args.runs]
    base = pd.read_csv(os.path.join(args.baselines, name))
    for net in nets:
        # Same test matrices in the same order (labels and eps identical).
        assert (net["lower_class"].values == base["lower_class"].values).all()
        assert np.allclose(net["E_norm"].values, base["E_norm"].values)

    m = base["lower_class"].to_numpy() + 1  # generator block size m_L, 1-based
    eps = base["E_norm"].to_numpy()
    # Per method: list of frames (network: one per seed) and prediction column.
    methods = {
        "Network": (nets, args.network_pred),
        "Rank of powers": ([base], "pred_rank"),
        "Staircase": ([base], "pred_staircase"),
    }
    ms = np.arange(1, d + 1)

    if args.paper:
        # 6.3 in = text width of the article (A4, 2.5 cm margins), so that the
        # fonts keep their size at width=\linewidth.
        fig, axes = plt.subplots(1, len(panels), figsize=(6.3, 3.3), sharey=True)
    else:
        fig, axes = plt.subplots(
            len(panels), 1, figsize=(5, 6.6), sharex=True, sharey=True
        )
    for i, (ax, (lo, hi, lo_closed, title)) in enumerate(zip(axes, panels)):
        mask = ((eps >= lo) if lo_closed else (eps > lo)) & (eps <= hi)
        # Network last, so that it is drawn on top.
        for j, label in enumerate(["Rank of powers", "Staircase", "Network"]):
            frames, pred = methods[label]
            color, marker = STYLE[label]
            accs = [
                np.mean(
                    [
                        accuracy_by_m(interval_hit(f, pred, tol).to_numpy(), m, mask, d)
                        for f in frames
                    ],
                    axis=0,
                )
                for tol in (0, 1)
            ]
            # Acc: thick solid line, markers on every 5th point, staggered per
            # method so that they do not stack where the curves coincide.
            ax.plot(
                ms,
                accs[0],
                "-",
                lw=2.0,
                marker=marker,
                ms=5,
                markevery=(j + 1, 5),
                color=color,
                label=f"{label} (Acc)",
                zorder=3 + j,
            )
            # Acc@+-1: thinner dashed line without markers (secondary metric).
            ax.plot(
                ms,
                accs[1],
                "--",
                lw=1.2,
                color=color,
                label=f"{label} (Acc@$\\pm$1)",
                zorder=2,
            )
        n = np.bincount(m[mask], minlength=d + 1)[1:]
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.set_xlim(0.5, d + 0.5)
        if args.paper:
            # Panel letter as a second line of the x label, so that the layout
            # reserves space for it; the eps range is in the caption.
            ax.set_xlabel(f"$m$\n({'ab'[i]})")
        else:
            ax.set_title(title, fontsize=10)
            ax.set_ylabel("Accuracy")
        print(f"{title}: n per m in [{n.min()}, {n.max()}]")

    axes[0].set_ylim(0, 1.03)
    if args.paper:
        axes[0].set_ylabel("Accuracy")
        # Room for the panel letters and the shared legend below.
        fig.tight_layout(rect=(0, 0.13, 1, 1))
    else:
        axes[-1].set_xlabel("generator block size $m = m_L$")
        # Legend below the panels, so that it covers no curve.
        fig.tight_layout(rect=(0, 0.08, 1, 1))
    handles, labels = axes[-1].get_legend_handles_labels()
    # Legend order: Network, Rank of powers, Staircase (columns), Acc above
    # Acc@+-1 (rows); drawing order is Rank, Staircase, Network.
    order = [4, 5, 0, 1, 2, 3]
    fig.legend(
        [handles[k] for k in order],
        [labels[k] for k in order],
        loc="lower center",
        ncol=3,
        fontsize="small",
        frameon=False,
    )
    os.makedirs(args.figures, exist_ok=True)
    out = os.path.join(args.figures, f"acc_pm1_vs_m_d{d}{suffix}")
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=200)
    plt.close(fig)
    print(f"saved {out}.pdf/.png")


if __name__ == "__main__":
    main()
