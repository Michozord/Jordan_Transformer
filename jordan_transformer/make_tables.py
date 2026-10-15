"""
Tables 2-4 (Sec. 4.1) from the CSV files written by ``test.py``,
``train_and_test_additional_dimensions.py`` and ``test_oplus.py``.

For every bin B of a quantity x (eps or rho) and the samples i in B, with
the certified interval [L_i, U_i] (plan 2026-10-12_certified_interval_targets,
§7) and m_hat = argmax q_hat:
    Avg. EMD = mean_i L_EMD(q_hat_i, q_i),
    Acc      = mean_i [L_i <= m_hat_i <= U_i]   (exact accuracy if L_i = U_i),
    Acc@+-1  = mean_i [dist(m_hat_i, [L_i, U_i]) <= 1],
    Cert.    = mean_i [L_i = U_i]   (fraction of exactly certified labels),
with dist(m, [L, U]) = max(L - m, m - U, 0). Acc@+-1 is reported for the two
largest bins only.

Prints the body of each table in LaTeX format (``&``-separated, 3 decimals);
"--" marks an empty bin.

Run from the repository root:
    python -m jordan_transformer.make_tables
"""

import os

import numpy as np
import pandas as pd

from jordan_transformer.jordan import PHASE1_DIMENSIONS, RESULTS_DIR

# Columns of Tables 2 and 3; dimensions marked with \dagger were used to train
# the Transformer.
TABLE_DIMENSIONS = [6, 9, 12, 15, 19, 25, 28, 33, 35]
# Columns of Table 4: (d_2, d_1)
OPLUS_DIMENSIONS = [(16, 19), (27, 28), (29, 33)]

# Bins as (label, lower, upper): lower < x <= upper, or x == 0 if both are 0.
EPS_BINS = [
    ("0", 0.0, 0.0),
    ("(0, 10^{-3}]", 0.0, 1e-3),
    ("(10^{-3}, 10^{-2}]", 1e-3, 1e-2),
    ("(10^{-2}, 10^{-1}]", 1e-2, 1e-1),
]
# Without rho-normalisation rho(A) <= 1.1, so the last bin is open-ended.
RHO_BINS = [
    ("[0, 10^{-8}]", -np.inf, 1e-8),
    ("(10^{-8}, 0.25]", 1e-8, 0.25),
    ("(0.25, 0.5]", 0.25, 0.5),
    ("(0.5, 0.75]", 0.5, 0.75),
    ("(0.75, \\infty)", 0.75, np.inf),
]


METRICS = ["Avg. EMD", "Acc", "Acc@$\\pm$1", "Cert."]


def in_bin(x, lower, upper):
    """Boolean mask of lower < x <= upper; x == 0 for the bin (0, 0)."""
    if lower == upper == 0.0:
        return x == 0.0
    return (x > lower) & (x <= upper)


def bin_metrics(df, column, bins):
    """
    Metrics of ``df`` (columns lower_class, upper_class, pred_class,
    emd_loss, ``column``) for every bin. Returns a dict metric -> list of
    values (NaN if empty).
    """
    metrics = {key: [] for key in METRICS}
    for _, lower, upper in bins:
        b = df[in_bin(df[column], lower, upper)]
        # Distance of the prediction to the certified interval [L, U].
        dist = np.maximum(
            np.maximum(b["lower_class"] - b["pred_class"], 0),
            b["pred_class"] - b["upper_class"],
        )
        empty = len(b) == 0
        metrics["Avg. EMD"].append(np.nan if empty else b["emd_loss"].mean())
        metrics["Acc"].append(np.nan if empty else np.mean(dist == 0))
        metrics["Acc@$\\pm$1"].append(np.nan if empty else np.mean(dist <= 1))
        metrics["Cert."].append(
            np.nan if empty else np.mean(b["lower_class"] == b["upper_class"])
        )
    return metrics


def format_table(results, bins, header):
    """
    LaTeX body of a table: one block per metric, one row per bin and one
    column per entry of ``results`` (dict column name -> output of
    ``bin_metrics``). Acc@+-1 is shown for the two largest bins only.
    """
    lines = [" & ".join(["", *header]) + " \\\\", "\\midrule"]
    for metric in METRICS:
        lines.append(f"\\textbf{{{metric}}} \\\\")
        relaxed = metric == "Acc@$\\pm$1"
        rows = range(len(bins) - 2, len(bins)) if relaxed else range(len(bins))
        for i in rows:
            values = [
                "--" if np.isnan(r[metric][i]) else f"{r[metric][i]:.3f}"
                for r in results.values()
            ]
            lines.append(" & ".join([f"${bins[i][0]}$", *values]) + " \\\\")
    return "\n".join(lines)


def load(name):
    path = os.path.join(RESULTS_DIR, name)
    if not os.path.exists(path):
        print(f"Missing {path}, skipped.")
        return None
    return pd.read_csv(path)


def dimension_header(d):
    return f"$d={d}^\\dagger$" if d in PHASE1_DIMENSIONS else f"$d={d}$"


if __name__ == "__main__":
    frames = {d: load(f"results_{d}.csv") for d in TABLE_DIMENSIONS}
    frames = {d: df for d, df in frames.items() if df is not None}
    header = [dimension_header(d) for d in frames]

    print("% Table 2: metrics vs. eps")
    print(
        format_table(
            {d: bin_metrics(df, "E_norm", EPS_BINS) for d, df in frames.items()},
            EPS_BINS,
            header,
        )
    )
    print("\n% Table 3: metrics vs. rho(A)")
    print(
        format_table(
            {d: bin_metrics(df, "rad", RHO_BINS) for d, df in frames.items()},
            RHO_BINS,
            header,
        )
    )

    oplus = {
        (d2, d1): load(f"results_oplus_{d2}_{d1}.csv") for d2, d1 in OPLUS_DIMENSIONS
    }
    oplus = {k: df for k, df in oplus.items() if df is not None}
    print("\n% Table 4: A_0 (+) 0, metrics vs. eps")
    print(
        format_table(
            {k: bin_metrics(df, "E_norm", EPS_BINS) for k, df in oplus.items()},
            EPS_BINS,
            [f"$d_2={d2}, d_1={d1}$" for d2, d1 in oplus],
        )
    )
