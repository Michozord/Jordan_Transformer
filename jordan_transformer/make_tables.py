"""
Tables 2-5, 8 and 9 (Sec. 5.1, 5.2, Appendix A) from the CSV files of the tests (``test.py``,
``train_and_test_additional_dimensions.py``, ``test_oplus.py``; one result
directory per training seed) and of the baselines (``baselines.py``).
Plans: 2026-10-12_certified_interval_targets §7 (metrics) and
2026-10-24_baselines_and_final_experiments §3.5-§3.6, §5.

For every bin B of a quantity x (eps or rho) and the samples i in B, with
the certified interval [L_i, U_i] = [m_gen, U] and the prediction m_hat
(for the network the quantile rule, or the argmax of q_hat, see
``--network-pred``):
    Avg. EMD = mean_i L_EMD(q_hat_i, q_i)          (network only),
    Acc      = mean_i [L_i <= m_hat_i <= U_i],
    Acc@+-1  = mean_i [dist(m_hat_i, [L_i, U_i]) <= 1],
    Exact    = mean_i [L_i = U_i]   (describes the data, not the method),
with dist(m, [L, U]) = max(L - m, m - U, 0). Network metrics are averaged
over the seeds (std over seeds with ddof = 1 in separate tables); the
baselines are deterministic. Acc@+-1 is reported for the two largest bins
in the network tables and for all bins in the comparison tables.

Before merging, the label, eps and rho columns of every network and
baseline CSV of the same test set are checked to be identical row by row.

Writes complete LaTeX ``tabular`` environments (booktabs) to ``--out`` and
prints them:
    table2_eps.tex, table2_eps_std.tex       network vs eps (Table 2),
    table3_rho.tex, table3_rho_std.tex       network vs rho(A) (Table 3),
    table4_oplus.tex, table4_oplus_std.tex   network on A_0 (+) 0 (Table 4),
    (Table 5 is a subset of the columns of compare_eps_acc.tex;
    table{2,3}_*_appendix.tex are Tables 8 and 9)
    table{2,3,4}_*_main.tex                  Acc, Acc@+-1 (mean +- std over the
                                             seeds) and Exact in percent for the
                                             columns ``--main-dims`` (main text),
    table{2,3}_*_appendix.tex                all metrics (mean +- std) for all
                                             columns, two tabulars (appendix),
    compare_{eps,rho,oplus}_{acc,acc1}.tex   network vs baselines (best in bold),
    tau.tex                                  tuned tolerances (validation accuracy),
    alpha.tex                                tuned quantile levels of the network.
"--" marks an empty bin or a missing file. The network prediction is the
quantile rule of plan 2026-10-24 §8.2 (``--network-pred pred_alpha``, the
default) or the argmax (``pred_class``).

Run from the repository root, e.g.
    python -m jordan_transformer.make_tables --runs runs/seed0 runs/seed1 \\
        --baselines runs/baselines --out runs/tables
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd

from jordan_transformer.jordan import OPLUS_DIMENSIONS, PHASE1_DIMENSIONS, RESULTS_DIR

# Columns of Tables 2 and 3; dimensions marked with \dagger were used to train
# the Transformer.
TABLE_DIMENSIONS = [6, 9, 12, 15, 19, 25, 28, 33, 35, 50, 64]
# Columns of the mean +- std tables of the main text: three Phase 1 and three
# Phase 2 dimensions over the whole range (full tables go to the appendix).
MAIN_DIMENSIONS = [6, 19, 28, 35, 50, 64]

# Bins as (label, lower, upper): lower < x <= upper, or x == 0 if both are 0.
EPS_BINS = [
    ("$0$", 0.0, 0.0),
    ("$(0, 10^{-3}]$", 0.0, 1e-3),
    ("$(10^{-3}, 10^{-2}]$", 1e-3, 1e-2),
    ("$(10^{-2}, 10^{-1}]$", 1e-2, 1e-1),
]
# Without rho-normalisation rho(A) <= ||J|| + eps <= 1.1, so the last bin,
# open-ended in the code, is (0.75, 1.1].
RHO_BINS = [
    ("$[0, 10^{-8}]$", -np.inf, 1e-8),
    ("$(10^{-8}, 0.25]$", 1e-8, 0.25),
    ("$(0.25, 0.5]$", 0.25, 0.5),
    ("$(0.5, 0.75]$", 0.5, 0.75),
    ("$(0.75, 1.1]$", 0.75, np.inf),
]
QUANTITIES = {"eps": ("E_norm", "$\\varepsilon$"), "rho": ("rad", "$\\rho(A)$")}

ACC1 = "Acc@$\\pm$1"
NETWORK_METRICS = ["Avg. EMD", "Acc", ACC1, "Exact"]
# Method label -> prediction column of the baseline CSVs; the network column
# is chosen by --network-pred.
METHODS = {
    "Network": None,
    "Rank of powers": "pred_rank",
    "Staircase": "pred_staircase",
}
CHECKED_COLUMNS = ["lower_class", "upper_class", "E_norm", "rad"]


def in_bin(x, lower, upper):
    """Boolean mask of lower < x <= upper; x == 0 for the bin (0, 0)."""
    if lower == upper == 0.0:
        return x == 0.0
    return (x > lower) & (x <= upper)


def bin_metrics(df, column, bins, pred="pred_class"):
    """
    Metrics of ``df`` (columns lower_class, upper_class, ``pred``, optionally
    emd_loss, and ``column``) for every bin. Returns a dict metric -> list of
    values (NaN if the bin is empty or the metric is not available).
    """
    metrics = {key: [] for key in NETWORK_METRICS}
    for _, lower, upper in bins:
        b = df[in_bin(df[column], lower, upper)]
        # Distance of the prediction to the certified interval [L, U].
        dist = np.maximum(
            np.maximum(b["lower_class"] - b[pred], 0),
            b[pred] - b["upper_class"],
        )
        empty = len(b) == 0
        has_emd = "emd_loss" in b
        metrics["Avg. EMD"].append(
            np.nan if empty or not has_emd else b["emd_loss"].mean()
        )
        metrics["Acc"].append(np.nan if empty else np.mean(dist == 0))
        metrics[ACC1].append(np.nan if empty else np.mean(dist <= 1))
        metrics["Exact"].append(
            np.nan if empty else np.mean(b["lower_class"] == b["upper_class"])
        )
    return metrics


def seed_metrics(frames, column, bins, pred="pred_class"):
    """Mean and std (ddof = 1; NaN for one seed) over the seeds' frames.
    Returns two dicts metric -> np.ndarray (n_bins,)."""
    per_seed = [bin_metrics(df, column, bins, pred) for df in frames]
    mean, std = {}, {}
    for key in NETWORK_METRICS:
        values = np.array([m[key] for m in per_seed])  # (seeds, bins)
        mean[key] = values.mean(axis=0)
        std[key] = (
            values.std(axis=0, ddof=1)
            if len(frames) > 1
            else np.full(len(bins), np.nan)
        )
    return mean, std


def fmt(x, bold=False):
    if x is None or np.isnan(x):
        return "--"
    s = f"{x:.3f}"
    return f"\\textbf{{{s}}}" if bold else s


def tabular(header, body, n_label_columns=1):
    """Complete booktabs tabular: ``header`` (list of cells) and ``body``
    (list of lines without the trailing ``\\\\``; "\\midrule" passed as is)."""
    n_values = len(header) - n_label_columns
    lines = [
        "\\begin{tabular}{" + "l" * n_label_columns + "c" * n_values + "}",
        "\\toprule",
        " & ".join(header) + " \\\\",
        "\\midrule",
    ]
    for line in body:
        lines.append(line if line == "\\midrule" else line + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def fmt_pm(mean, std=None):
    """Main-text cell in percent with one decimal: 'mean +- std', the std in a
    smaller font via the paper's macro ``\\pmstd`` (narrow enough for six
    columns at a 372pt text width)."""
    if mean is None or np.isnan(mean):
        return "--"
    if std is None or np.isnan(std):
        return f"{100 * mean:.1f}"
    return f"{100 * mean:.1f}\\pmstd{{{100 * std:.1f}}}"


def fmt_pm_raw(mean, std):
    """'mean +- std' with three decimals, not in percent (Avg. EMD)."""
    if mean is None or np.isnan(mean):
        return "--"
    return f"{mean:.3f}\\pmstd{{{std:.3f}}}"


def network_table(
    results, bins, first_header, column_headers, metrics, stds=None, all_acc1=False
):
    """
    Table 2/3/4 layout: one block per metric, one row per bin, one column per
    entry of ``results`` (list of dicts metric -> values). Acc@+-1 is shown
    for the two largest bins only, or for all bins with ``all_acc1``. With
    ``stds`` (same structure as ``results``) the cells are 'mean +- std' in
    percent (``fmt_pm``; Avg. EMD unscaled, ``fmt_pm_raw``); Exact
    describes the test set, which is the same for all seeds, so it is shown
    without a std.
    """
    body = []
    for i_metric, metric in enumerate(metrics):
        if i_metric > 0:
            body.append("\\midrule")
        body.append(f"\\textbf{{{metric}}}" + " &" * len(column_headers))
        rows = (
            range(len(bins) - 2, len(bins))
            if metric == ACC1 and not all_acc1
            else range(len(bins))
        )
        for i in rows:
            if stds is None:
                cells = [fmt(r[metric][i]) for r in results]
            elif metric == "Exact":
                cells = [fmt_pm(r[metric][i]) for r in results]
            elif metric == "Avg. EMD":
                cells = [
                    fmt_pm_raw(r[metric][i], s[metric][i])
                    for r, s in zip(results, stds)
                ]
            else:
                cells = [
                    fmt_pm(r[metric][i], s[metric][i]) for r, s in zip(results, stds)
                ]
            body.append(" & ".join([bins[i][0], *cells]))
    return tabular([first_header, *column_headers], body)


def comparison_table(per_method, bins, first_header, column_headers, metric):
    """
    Network vs baselines: rows = bins x methods, columns = test sets; the best
    value of each (bin, column) is bold (ties: all of them).
    per_method: dict method -> list over columns of dicts metric -> values.
    """
    body = []
    for i, (label, _, _) in enumerate(bins):
        if i > 0:
            body.append("\\midrule")
        for j, method in enumerate(per_method):
            cells = [label if j == 0 else "", method]
            for c in range(len(column_headers)):
                values = [
                    (
                        np.round(per_method[m][c][metric][i], 3)
                        if per_method[m][c]
                        else np.nan
                    )
                    for m in per_method
                ]
                value = (
                    per_method[method][c][metric][i]
                    if per_method[method][c]
                    else np.nan
                )
                best = not np.isnan(value) and np.round(value, 3) == np.nanmax(values)
                cells.append(fmt(value, bold=best))
            body.append(" & ".join(cells))
    return tabular([first_header, "Method", *column_headers], body, n_label_columns=2)


def load_csv(path):
    if not os.path.exists(path):
        print(f"% Missing {path}, skipped.")
        return None
    return pd.read_csv(path)


def results_dir(run):
    """The result CSVs of a run: ``run/results`` if it exists (``run`` given
    as a JORDAN_OUTPUT_DIR), else ``run`` itself."""
    sub = os.path.join(run, "results")
    return sub if os.path.isdir(sub) else run


def check_same_rows(frames, name):
    """Assert that all frames describe the same test set row by row."""
    ref = frames[0]
    for df in frames[1:]:
        if len(df) != len(ref) or not all(
            np.allclose(df[c].to_numpy(), ref[c].to_numpy(), rtol=1e-12, atol=0)
            for c in CHECKED_COLUMNS
        ):
            raise RuntimeError(f"{name}: network and baseline rows differ.")


def dimension_header(d, phase1_dims):
    return f"$d={d}^{{\\dagger}}$" if d in phase1_dims else f"$d={d}$"


def main():
    parser = argparse.ArgumentParser(description="LaTeX tables of Sec. 5.")
    parser.add_argument("--runs", nargs="+", default=[RESULTS_DIR])
    parser.add_argument("--baselines", default=os.path.join(RESULTS_DIR, "baselines"))
    parser.add_argument("--dims", type=int, nargs="+", default=TABLE_DIMENSIONS)
    parser.add_argument(
        "--main-dims",
        type=int,
        nargs="+",
        default=MAIN_DIMENSIONS,
        help="columns of the mean +- std tables *_main.tex (main text)",
    )
    parser.add_argument("--pairs", nargs="+", default=None, help="d1:D, D = d1 + d2")
    parser.add_argument("--out", default=os.path.join(RESULTS_DIR, "tables"))
    parser.add_argument(
        "--network-pred", default="pred_alpha", choices=["pred_alpha", "pred_class"]
    )
    parser.add_argument(
        "--phase1-dims",
        type=int,
        nargs="+",
        default=PHASE1_DIMENSIONS,
        help="dimensions marked with a dagger (Phase 1 of the runs)",
    )
    args = parser.parse_args()
    pairs = (
        [tuple(int(x) for x in p.split(":")) for p in args.pairs]
        if args.pairs
        else OPLUS_DIMENSIONS
    )
    os.makedirs(args.out, exist_ok=True)

    def write(name, text):
        print(f"% ===== {name} =====\n{text}\n")
        with open(os.path.join(args.out, name), "w") as f:
            f.write(text + "\n")

    # Test sets: (name of the CSV, column header of the tables).
    sets = {
        "plain": [
            (f"results_{d}.csv", dimension_header(d, args.phase1_dims))
            for d in args.dims
        ],
        "oplus": [
            (f"results_oplus_{d1}_{D}.csv", f"$d_1={d1}$, $d_2={D - d1}$")
            for d1, D in pairs
        ],
    }
    loaded = {}  # CSV name -> (network frames over seeds, baseline frame)
    for name, _ in sets["plain"] + sets["oplus"]:
        nets = [load_csv(os.path.join(results_dir(run), name)) for run in args.runs]
        nets = [df for df in nets if df is not None]
        base = load_csv(os.path.join(args.baselines, name))
        frames = nets + ([base] if base is not None else [])
        if frames:
            check_same_rows(frames, name)
        loaded[name] = (nets, base)
    print(f"% Seeds per test set: { {k: len(v[0]) for k, v in loaded.items()} }\n")

    def network_results(kind, quantity, bins):
        column = QUANTITIES[quantity][0]
        means, stds, headers, names = [], [], [], []
        for name, header in sets[kind]:
            nets = loaded[name][0]
            if not nets:
                continue
            mean, std = seed_metrics(nets, column, bins, args.network_pred)
            means.append(mean)
            stds.append(std)
            headers.append(header)
            names.append(name)
        return means, stds, headers, names

    # ===== Tables 2-4: network =====
    for kind, quantity, bins, name in [
        ("plain", "eps", EPS_BINS, "table2_eps"),
        ("plain", "rho", RHO_BINS, "table3_rho"),
        ("oplus", "eps", EPS_BINS, "table4_oplus"),
    ]:
        means, stds, headers, names = network_results(kind, quantity, bins)
        first = QUANTITIES[quantity][1]
        write(
            f"{name}.tex", network_table(means, bins, first, headers, NETWORK_METRICS)
        )
        write(
            f"{name}_std.tex",
            network_table(stds, bins, first, headers, NETWORK_METRICS[:3]),
        )
        # Main-text version: mean +- std for a subset of the columns (all
        # columns of Table 4).
        main_names = {f"results_{d}.csv" for d in args.main_dims}
        keep = [i for i, n in enumerate(names) if kind == "oplus" or n in main_names]
        write(
            f"{name}_main.tex",
            network_table(
                [means[i] for i in keep],
                bins,
                first,
                [headers[i] for i in keep],
                # Avg. EMD (the training loss, not in percent) only in the
                # appendix tables.
                NETWORK_METRICS[1:],
                stds=[stds[i] for i in keep],
            ),
        )
        # Appendix version of Tables 2 and 3: all columns and metrics (Acc@+-1
        # for every bin), mean +- std, split into two tabulars of at most six
        # columns each so that they fit the text width.
        if kind == "plain":
            half = (len(headers) + 1) // 2
            parts = [
                network_table(
                    means[cols],
                    bins,
                    first,
                    headers[cols],
                    NETWORK_METRICS,
                    stds=stds[cols],
                    all_acc1=True,
                )
                for cols in (slice(0, half), slice(half, None))
            ]
            write(f"{name}_appendix.tex", "\n\n\\medskip\n\n".join(parts))

    # ===== Comparison with the baselines =====
    for kind, quantity, bins, name in [
        ("plain", "eps", EPS_BINS, "compare_eps"),
        ("plain", "rho", RHO_BINS, "compare_rho"),
        ("oplus", "eps", EPS_BINS, "compare_oplus"),
    ]:
        column = QUANTITIES[quantity][0]
        per_method = {method: [] for method in METHODS}
        headers = []
        for csv_name, header in sets[kind]:
            nets, base = loaded[csv_name]
            if not nets and base is None:
                continue
            headers.append(header)
            per_method["Network"].append(
                seed_metrics(nets, column, bins, args.network_pred)[0] if nets else None
            )
            for method, pred in list(METHODS.items())[1:]:
                per_method[method].append(
                    bin_metrics(base, column, bins, pred) if base is not None else None
                )
        first = QUANTITIES[quantity][1]
        for metric, suffix in [("Acc", "acc"), (ACC1, "acc1")]:
            write(
                f"{name}_{suffix}.tex",
                comparison_table(per_method, bins, first, headers, metric),
            )

    # ===== Tuned tolerances =====
    paths = glob.glob(os.path.join(args.baselines, "tau_d*.csv"))
    if paths:
        tau = pd.concat([pd.read_csv(p) for p in paths]).sort_values("d")
        # The grid values are powers 10^(-12 + 0.25 i); validation accuracy
        # in parentheses.
        body = [
            f"${int(r.d)}$ & $10^{{{np.log10(r.tau_rank):g}}}$ ({r.val_acc_rank:.3f}) & "
            f"$10^{{{np.log10(r.tau_staircase):g}}}$ ({r.val_acc_staircase:.3f})"
            for r in tau.itertuples()
        ]
        write(
            "tau.tex",
            tabular(["$d$", "$\\tau^*$ rank of powers", "$\\tau^*$ staircase"], body),
        )

    # ===== Tuned quantile levels of the network (plan 2026-10-24 §8.2) =====
    rows = []
    for d in sorted(set(args.dims) | {D for _, D in pairs}):
        frames = [
            load_csv(os.path.join(results_dir(run), f"alpha_d{d}.csv"))
            for run in args.runs
        ]
        frames = [f for f in frames if f is not None]
        if frames:
            a = pd.concat(frames)
            rows.append(
                f"${d}$ & {a.alpha.mean():.2f} ({a.alpha.min():.2f}--"
                f"{a.alpha.max():.2f}) & {a.val_acc.mean():.3f} & "
                f"{a.val_acc_argmax.mean():.3f}"
            )
    if rows:
        header = [
            "$d$",
            "$\\alpha^*$ mean (range)",
            "val. Acc, $\\hat m_{\\alpha^*}$",
            "val. Acc, argmax",
        ]
        write("alpha.tex", tabular(header, rows))


if __name__ == "__main__":
    main()
