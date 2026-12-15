"""
Out-of-distribution test (Sec. 5.3, Table 6): matrices with prescribed Segre
characteristics, constructed as T^[*] T and T T^[*] following Ran & Wojtylak
(paper ref. [29]); plan ``plans/2026-10-31_segre_ood_rework.md``.

| Matrix         | d  | Segre characteristic of A_0 |
|----------------|----|-----------------------------|
| T2* T2 (+) 0   | 9  | (3, 2, 2, 1, 1)             |
| T2 T2* (+) 0   | 9  | (2, 2, 2, 2, 1)             |
| T3* T3         | 13 | (3, 3, 3, 3, 1)             |
| T3 T3*         | 12 | (4, 3, 3, 2)                |

Each test matrix is A = A_0 + eps E with ||E||_2 = 1 and
log(eps) ~ U(log 1e-7, log 1e-3); the four matrices of one draw share eps.
No rescaling by rho(A) is applied.

Labels L <= m_*(A; eps_max, kappa_max) <= U of Problem 2.1 (plan §3.1-§3.2):
  U from Theorem 3.2(i) with singular-value bounds of the powers of A itself
    (``direct_upper_bound``);
  L = lambda_1 (largest Segre block) if the numerically computed Jordan basis
    of A_0 (``jordan_witness``, one scaling factor per Jordan chain chosen
    to reduce kappa(S)) passes the witness check for A
    (``witness_check``), otherwise undefined (NaN).

Predictions on the same matrices (plan §3.3): the network of every seed with
the quantile rule and its tuned alpha*_d, and the two baselines with their
tuned tau*_d.

Outputs in ``--out``:
    results_segre_samples.csv   one row per draw and matrix type,
    segre_metrics.csv           metrics per matrix type and eps decade,
    segre_table.tex             all metrics in two eps bins (appendix),
    segre_table_paper.tex       compact Table 6 (whole eps range, main text).

Run from the repository root with float64 powers, e.g.
    JORDAN_POWERS=double python -m jordan_transformer.test_segre \\
        --runs runs/final2/final_548965/seed0 ... runs/final2/final_548965/seed4 \\
        --baselines runs/final/final_baselines --out runs/final2/segre
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from jordanutils import get_device
from jordan_transformer.baselines import predict as baseline_predict
from jordan_transformer.baselines import svd
from jordan_transformer.jordan import (
    EPS_MAX,
    KAPPA_FACTOR,
    POWERS_PRECISION,
    ROUNDING_SAFETY,
    UNIT_ROUNDOFF,
    WORKERS,
    _map,
    exclusion_upper_bound,
    load_model,
    network_input,
    power_storage,
    predict_logits,
    quantile_prediction,
)

NUM_DRAWS = 10_000
EPS_RANGE = (1e-7, 1e-3)
BASE_SEED = 1234
DRAWS_PER_TASK = 100

# (label, dimension, Segre characteristic of A_0), in the order of
# ``segre_matrices``.
MATRIX_TYPES = [
    ("T2* T2 (+) 0", 9, (3, 2, 2, 1, 1)),
    ("T2 T2* (+) 0", 9, (2, 2, 2, 2, 1)),
    ("T3* T3", 13, (3, 3, 3, 3, 1)),
    ("T3 T3*", 12, (4, 3, 3, 2)),
]

# eps decades of the CSV and the two bins of the paper table (plan §3.4).
DECADES = [(10.0**k, 10.0 ** (k + 1)) for k in range(-7, -3)]
TABLE_BINS = [(1e-7, 1e-5), (1e-5, 1e-3)]


# ----------------------------------------------------------------------------
# Test matrices (unchanged construction of Ran & Wojtylak)
# ----------------------------------------------------------------------------
def swap_blocks(M, i, j):
    """Set the two off-diagonal 2x2 identity blocks M[i:i+2, j:j+2] and
    M[j:j+2, i:i+2] (in place)."""
    M[i : i + 2, j : j + 2] = np.eye(2)
    M[j : j + 2, i : i + 2] = np.eye(2)


def segre_matrices():
    """
    One random draw of the four nilpotent matrices A_0 of ``MATRIX_TYPES``
    (random Gaussian entries of T, global ``np.random`` state).

    Returns:
        list of four np.ndarray (d, d), float64.
    """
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

    # 8x8 products cast to d = 9 via Eq. (5.1), before the 9x9 perturbation
    TstarT = np.zeros((9, 9))
    TstarT[:8, :8] = T2_star @ T2
    TTstar = np.zeros((9, 9))
    TTstar[:8, :8] = T2 @ T2_star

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

    return [TstarT, TTstar, T3_star @ T3, T3 @ T3_star]


def segre_ranks(segre, k):
    """rank(A_0^k) = sum_i max(lambda_i - k, 0) for Segre characteristic lambda."""
    return sum(max(l - k, 0) for l in segre)


def structure_ok(A0, segre):
    """
    Verification 1 (plan §5): the numerical ranks of A_0^k, k = 1..lambda_1,
    match the Segre characteristic: sigma_r >= 1e-8 ||A_0||^k and
    sigma_{r+1} <= 1e-10 ||A_0||^k for r = rank(A_0^k).
    """
    scale = max(np.linalg.norm(A0, 2), 1.0)
    X = np.eye(A0.shape[0])
    for k in range(1, max(segre) + 1):
        X = X @ A0
        s = svd(X, compute_uv=False)
        r = segre_ranks(segre, k)
        if r > 0 and s[r - 1] < 1e-8 * scale**k:
            return False
        if r < len(s) and s[r] > 1e-10 * scale**k:
            return False
    return True


# ----------------------------------------------------------------------------
# Labels (plan §3.1-§3.2)
# ----------------------------------------------------------------------------
def kernel_basis(M, dim):
    """Orthonormal basis (n, dim) of the numerical kernel of M of known
    dimension: right singular vectors of the dim smallest singular values."""
    if dim == 0:
        return np.zeros((M.shape[0], 0))
    _, Vt = svd(M)
    return Vt[M.shape[0] - dim :].T


def jordan_witness(A0, segre):
    """
    Plan §3.2, steps 1-3: numerically computed Jordan basis S of the
    nilpotent A_0 with Segre characteristic ``segre``, so that A_0 S = S J
    up to rounding, with per-block scaling to reduce kappa(S).

    1. Orthonormal bases of ker A_0^k with dimensions d - rank(A_0^k).
    2. For k = lambda_1..1, the #{i : lambda_i = k} top vectors v are the
       leading left singular vectors of the part of ker A_0^k orthogonal to
       ker A_0^{k-1} + span(chain vectors already at level k); each gives
       the chain [A_0^{k-1} v, ..., A_0 v, v] (columns of S).
    3. S <- S diag(exp(t_b) I_{lambda_b}) (commutes with J), t minimising
       log kappa(S) by Nelder-Mead from t = 0 (heuristic).

    Returns:
        S (d, d), J (d, d): the Jordan matrix with blocks in the order of S.
    """
    n = A0.shape[0]
    top = max(segre)
    powers = [np.eye(n)]
    for _ in range(top):
        powers.append(powers[-1] @ A0)
    kernels = [kernel_basis(P, n - segre_ranks(segre, k)) for k, P in enumerate(powers)]

    chains = []
    level_vectors = {k: [] for k in range(top + 1)}  # chain vectors per level
    for k in range(top, 0, -1):
        count = sum(1 for l in segre if l == k)
        if count == 0:
            continue
        span = np.hstack([kernels[k - 1]] + [v[:, None] for v in level_vectors[k]])
        Q = np.linalg.qr(span)[0] if span.shape[1] else np.zeros((n, 0))
        R = kernels[k] - Q @ (Q.T @ kernels[k])
        U = np.linalg.svd(R, full_matrices=False)[0][:, :count]
        for v in U.T:
            chain = [v]
            for _ in range(k - 1):
                chain.append(A0 @ chain[-1])
            # chain[j] = A_0^j v lies at level k - j
            for j in range(1, k):
                level_vectors[k - j].append(chain[j])
            chains.append(chain[::-1])  # [A_0^{k-1} v, ..., v]

    S = np.hstack([np.stack(c, axis=1) for c in chains])
    sizes = [len(c) for c in chains]
    J = np.zeros((n, n))
    i = 0
    for m in sizes:
        J[i : i + m, i : i + m] = np.diag(np.ones(m - 1), k=1)
        i += m

    block = np.repeat(np.arange(len(sizes)), sizes)
    result = minimize(
        lambda t: np.log(np.linalg.cond(S * np.exp(t)[block])),
        np.zeros(len(sizes)),
        method="Nelder-Mead",
        options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-6},
    )
    return S * np.exp(result.x)[block], J


def witness_check(S, J, A, K):
    """
    Plan §3.2, step 4: certified kappa_hat >= kappa(S) and residual
    r >= ||S^{-1} A S - J||_2 (rounding allowances as in ``label_bounds``,
    the allowance of S^{-1} A S being the p = 1 case of ``tau_dir`` with
    ||A|| in place of ||N||).

    Returns:
        (kappa_hat, r, accepted) with accepted = kappa_hat <= K and r <= EPS_MAX.
    """
    n = S.shape[0]
    u = UNIT_ROUNDOFF
    svd_rel = ROUNDING_SAFETY * n * u

    sv_S = svd(S, compute_uv=False)
    delta = svd_rel * sv_S[0]
    if sv_S[-1] <= delta:
        return np.inf, np.inf, False
    kappa = (sv_S[0] + delta) / (sv_S[-1] - delta)

    nu = np.linalg.norm(A, 2) * (1 + svd_rel)
    M = np.linalg.inv(S) @ A @ S
    r = np.linalg.norm(M - J, 2) * (1 + svd_rel) + ROUNDING_SAFETY * u * nu * (
        n**2 * kappa**2 + 2 * n**2 * kappa + n * kappa
    )
    return kappa, r, bool(kappa <= K and r <= EPS_MAX)


def direct_upper_bound(A, K):
    """
    Plan §3.1: U of Theorem 3.2(i) from the powers of A itself, with upper bounds
        s_{p,j} = sigma_j(fl(A^p)) + c u nu^p ((p - 1) d^2 + d),
        nu = ||A||_2 (1 + c d u),
    (the "similarity" allowance of ``label_bounds`` with S = I, N = A),
    made nonincreasing in j, then ``exclusion_upper_bound``.

    Returns:
        int U in {1, ..., d}.
    """
    n = A.shape[0]
    u = UNIT_ROUNDOFF
    svd_rel = ROUNDING_SAFETY * n * u

    # P = largest p <= d - 1 with beta_p = (1 + eps_max)^p - 1 < 1.
    P = 0
    while P + 1 <= n - 1 and (1 + EPS_MAX) ** (P + 1) - 1 < 1:
        P += 1
    if P == 0:
        return n

    powers = [A]
    for _ in range(P - 1):
        powers.append(powers[-1] @ A)  # repeated multiplication
    sv = svd(np.stack(powers), compute_uv=False)  # (P, n)

    p = np.arange(1, P + 1)[:, None]
    nu_p = (np.linalg.norm(A, 2) * (1 + svd_rel)) ** p
    tau = ROUNDING_SAFETY * u * nu_p * ((p - 1) * n**2 + n)
    s = np.minimum.accumulate(sv + tau, axis=1)
    return exclusion_upper_bound(s, n, EPS_MAX, K)


def label_sample(A0, A, segre):
    """
    Labels of one test matrix: (structure_ok, kappa_hat, r, L, U), L = NaN
    without witness. Raises if a witness exists and U < L (Theorem 3.2(i)).
    """
    d = A.shape[0]
    K = KAPPA_FACTOR * d
    S, J = jordan_witness(A0, segre)
    kappa, r, accepted = witness_check(S, J, A, K)
    U = direct_upper_bound(A, K)
    L = max(segre) if accepted else np.nan
    if accepted and U < L:
        raise RuntimeError(f"Certified bounds contradict each other: L={L} > U={U}.")
    return structure_ok(A0, segre), kappa, r, L, U


# ----------------------------------------------------------------------------
# Data generation
# ----------------------------------------------------------------------------
def generate_chunk(task):
    """
    Worker: ``n_draws`` draws of chunk j, seeded from (BASE_SEED, j) as in
    ``make_data``. Returns (records, matrices) with matrices[t] the list of
    test matrices of type t.
    """
    j, n_draws = task
    np.random.seed(int(np.random.SeedSequence([BASE_SEED, j]).generate_state(1)[0]))
    records, matrices = [], [[] for _ in MATRIX_TYPES]
    for i in range(n_draws):
        eps = np.exp(np.random.uniform(np.log(EPS_RANGE[0]), np.log(EPS_RANGE[1])))
        for t, A0 in enumerate(segre_matrices()):
            label, d, segre = MATRIX_TYPES[t]
            E = np.random.randn(d, d)
            E /= np.linalg.norm(E, 2)  # spectral norm, ||eps E||_2 = eps
            A = A0 + eps * E
            ok, kappa, r, L, U = label_sample(A0, A, segre)
            records.append(
                {
                    "draw": j * DRAWS_PER_TASK + i,
                    "matrix": label,
                    "d": d,
                    "eps": eps,
                    "rho": np.max(np.abs(np.linalg.eigvals(A))),
                    "norm_A0": np.linalg.norm(A0, 2),
                    "structure_ok": ok,
                    "kappa_witness": kappa,
                    "residual": r,
                    "L": L,
                    "U": U,
                }
            )
            matrices[t].append(A)
    return records, matrices


def generate(num_draws, workers):
    """All draws: (DataFrame of labels, list of (N_t, d, d) arrays per type),
    rows of the frame of type t in the order of the arrays."""
    sizes = [
        min(DRAWS_PER_TASK, num_draws - s) for s in range(0, num_draws, DRAWS_PER_TASK)
    ]
    parts = _map(generate_chunk, list(enumerate(sizes)), workers)
    frame = pd.DataFrame([rec for recs, _ in parts for rec in recs])
    matrices = [
        np.stack([A for _, mats in parts for A in mats[t]])
        for t in range(len(MATRIX_TYPES))
    ]
    return frame, matrices


# ----------------------------------------------------------------------------
# Predictions (plan §3.3)
# ----------------------------------------------------------------------------
def read_alpha(run_dir, d):
    """alpha*_d tuned for the seed of ``run_dir`` (``tuned_alpha`` output)."""
    path = os.path.join(run_dir, "results", f"alpha_d{d}.csv")
    return float(pd.read_csv(path)["alpha"].iloc[0])


def network_predictions(run_dir, A, d, device):
    """Quantile-rule predictions (1-based) of the checkpoint of ``run_dir``
    for matrices A (N, d, d)."""
    model = load_model(
        os.path.join(run_dir, "checkpoints", "model_jordan_modified.pth"),
        device=device,
    )
    X = power_storage(np.stack([network_input(M) for M in A]), device)
    logits = predict_logits(model, d, X, device)
    return quantile_prediction(logits, read_alpha(run_dir, d))


def read_taus(baseline_dir, d):
    """(tau*_rank, tau*_staircase) for dimension d."""
    row = pd.read_csv(os.path.join(baseline_dir, f"tau_d{d}.csv")).iloc[0]
    return float(row["tau_rank"]), float(row["tau_staircase"])


# ----------------------------------------------------------------------------
# Metrics and table (plan §3.4)
# ----------------------------------------------------------------------------
def metrics(df, methods):
    """
    Metrics of one group of samples. Acc, Acc@+-1 and Exact on the samples
    with a witness (L defined); witness rate and [m_hat <= U] on all.
    Returns a dict; network columns are averaged over the seeds, with std.
    """
    w = df["L"].notna()
    L, U = df.loc[w, "L"].values, df.loc[w, "U"].values
    out = {
        "n": len(df),
        "witness": w.mean(),
        "cert": np.mean(L == U) if w.any() else np.nan,
    }
    for name, columns in methods.items():
        acc, acc1, cons = [], [], []
        for c in columns:
            m = df.loc[w, c].values
            acc.append(np.mean((m >= L) & (m <= U)) if w.any() else np.nan)
            dist = np.maximum(L - m, 0) + np.maximum(m - U, 0)
            acc1.append(np.mean(dist <= 1) if w.any() else np.nan)
            cons.append(np.mean(df[c].values <= df["U"].values))
        for key, vals in [("acc", acc), ("acc1", acc1), ("le_U", cons)]:
            out[f"{key}_{name}"] = np.mean(vals)
            out[f"{key}_{name}_std"] = np.std(vals) if len(vals) > 1 else np.nan
    return out


def segre_name(segre):
    return "(" + ",".join(str(l) for l in segre) + ")"


def pct(x, std=None):
    if x is None or np.isnan(x):
        return "--"
    if std is None or np.isnan(std):
        return f"{100 * x:.1f}"
    # \pmstd: macro of the paper for the std in a smaller font.
    return f"{100 * x:.1f}\\pmstd{{{100 * std:.1f}}}"


def bin_label(lo, hi):
    return f"$(10^{{{int(np.log10(lo))}}}, 10^{{{int(np.log10(hi))}}}]$"


def latex_table(df, methods):
    """Table 6: one column per matrix type, one block per eps bin."""
    header = " & ".join(
        ["$\\varepsilon$", ""]
        + [f"${segre_name(s)}$, $d={d}$" for _, d, s in MATRIX_TYPES]
    )
    lines = [
        "\\begin{tabular}{ll" + "c" * len(MATRIX_TYPES) + "}",
        "\\toprule",
        header + " \\\\",
    ]
    for b, (lo, hi) in enumerate(TABLE_BINS):
        group = df[(df["eps"] > lo) & (df["eps"] <= hi)]
        res = [
            metrics(group[group["matrix"] == label], methods)
            for label, _, _ in MATRIX_TYPES
        ]
        rows = [
            ("Witness", [pct(r["witness"]) for r in res]),
            ("Exact", [pct(r["cert"]) for r in res]),
            ("Acc: Network", [pct(r["acc_net"], r["acc_net_std"]) for r in res]),
            ("Acc: Rank of powers", [pct(r["acc_rank"]) for r in res]),
            ("Acc: Staircase", [pct(r["acc_stair"]) for r in res]),
            (
                "Acc@$\\pm$1: Network",
                [pct(r["acc1_net"], r["acc1_net_std"]) for r in res],
            ),
            (
                "$\\hat m\\leqslant m_U$: Network",
                [pct(r["le_U_net"], r["le_U_net_std"]) for r in res],
            ),
            (
                "$\\hat m\\leqslant m_U$: Rank of powers",
                [pct(r["le_U_rank"]) for r in res],
            ),
            ("$\\hat m\\leqslant m_U$: Staircase", [pct(r["le_U_stair"]) for r in res]),
        ]
        lines.append("\\midrule")
        for i, (name, cells) in enumerate(rows):
            first = bin_label(lo, hi) if i == 0 else ""
            lines.append(" & ".join([first, name, *cells]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def paper_table(summary):
    """
    Compact Table 6 for the main text, from the rows of ``summary``
    (``segre_metrics.csv``) over the whole eps range: one column per matrix
    type; witness rate and Exact, then Acc (samples with a witness) and
    [m_hat <= m_U] (all samples) per method. The largest Acc and
    [m_hat <= m_U] of every column are in bold.
    """
    full = summary[
        (summary["eps_lo"] == EPS_RANGE[0]) & (summary["eps_hi"] == EPS_RANGE[1])
    ].set_index("matrix")
    cols = [full.loc[label] for label, _, _ in MATRIX_TYPES]
    names = {"net": "Network", "rank": "Rank of powers", "stair": "Staircase"}

    def block(key, title):
        lines = []
        # Compare the rounded percentages, so ties at 100.0 are all bold.
        best = [max(round(100 * c[f"{key}_{m}"], 1) for m in names) for c in cols]
        for i, (m, name) in enumerate(names.items()):
            cells = []
            for c, b in zip(cols, best):
                std = c[f"{key}_{m}_std"] if m == "net" else None
                cell = pct(c[f"{key}_{m}"], std)
                if round(100 * c[f"{key}_{m}"], 1) == b:
                    cell = (
                        f"\\textbf{{{100 * c[f'{key}_{m}']:.1f}}}"
                        + cell[len(f"{100 * c[f'{key}_{m}']:.1f}") :]
                    )
                cells.append(cell)
            lines.append(" & ".join([title if i == 0 else "", name, *cells]) + " \\\\")
        return lines

    lines = [
        "\\begin{tabular}{ll" + "c" * len(cols) + "}",
        "\\toprule",
        " & & "
        + " & ".join(f"${segre_name(s)}$" for _, _, s in MATRIX_TYPES)
        + " \\\\",
        " & & " + " & ".join(f"$d={d}$" for _, d, _ in MATRIX_TYPES) + " \\\\",
        "\\midrule",
        "\\multicolumn{2}{l}{Witness for $\\lambda_1$} & "
        + " & ".join(pct(c["witness"]) for c in cols)
        + " \\\\",
        "\\multicolumn{2}{l}{Exact} & "
        + " & ".join(pct(c["cert"]) for c in cols)
        + " \\\\",
        "\\midrule",
        *block("acc", "Acc"),
        "\\midrule",
        *block("le_U", "$\\hat m \\leqslant m_U$"),
        "\\bottomrule",
        "\\end{tabular}",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Segre OOD test (Table 6).")
    parser.add_argument(
        "--runs", nargs="+", required=True, help="seed dirs of the final run"
    )
    parser.add_argument("--baselines", required=True, help="dir with tau_d*.csv")
    parser.add_argument("--out", required=True)
    parser.add_argument("--draws", type=int, default=NUM_DRAWS)
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()

    if POWERS_PRECISION != "double":
        print(
            "WARNING: JORDAN_POWERS is not 'double'; the final models used float64 powers."
        )
    os.makedirs(args.out, exist_ok=True)
    device = get_device()

    t0 = time.time()
    frame, matrices = generate(args.draws, args.workers)
    print(f"Generated and labelled {len(frame)} matrices in {time.time() - t0:.0f} s.")

    net_cols = [f"pred_net_s{s}" for s in range(len(args.runs))]
    parts = []
    for t, (label, d, segre) in enumerate(MATRIX_TYPES):
        part = frame[frame["matrix"] == label].reset_index(drop=True)
        part["segre"] = segre_name(segre)
        A = matrices[t]
        tau_rank, tau_stair = read_taus(args.baselines, d)
        rank, stair = baseline_predict(
            A, np.array([tau_rank]), np.array([tau_stair]), args.workers
        )
        part["pred_rank"], part["pred_staircase"] = rank[:, 0], stair[:, 0]
        for col, run in zip(net_cols, args.runs):
            part[col] = network_predictions(run, A, d, device)
        parts.append(part)
        print(f"{label}: predictions done ({time.time() - t0:.0f} s).")
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(os.path.join(args.out, "results_segre_samples.csv"), index=False)

    methods = {"net": net_cols, "rank": ["pred_rank"], "stair": ["pred_staircase"]}
    rows = []
    for label, d, segre in MATRIX_TYPES:
        for lo, hi in DECADES + [(EPS_RANGE[0], EPS_RANGE[1])]:
            group = df[(df["matrix"] == label) & (df["eps"] > lo) & (df["eps"] <= hi)]
            rows.append(
                {
                    "matrix": label,
                    "segre": segre_name(segre),
                    "d": d,
                    "eps_lo": lo,
                    "eps_hi": hi,
                    **metrics(group, methods),
                }
            )
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(args.out, "segre_metrics.csv"), index=False)

    table = latex_table(df, methods)
    with open(os.path.join(args.out, "segre_table.tex"), "w") as f:
        f.write(table + "\n")
    with open(os.path.join(args.out, "segre_table_paper.tex"), "w") as f:
        f.write(paper_table(summary) + "\n")

    print(
        f"Structure mismatches (verification 1): {int((~df['structure_ok']).sum())} of {len(df)}"
    )
    print(summary.to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
