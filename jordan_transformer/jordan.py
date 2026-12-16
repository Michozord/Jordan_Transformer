"""
Jordan Transformer: data generation, model, training and evaluation.

Implements the method of the paper "An Encoder-Transformer Architecture for
Recognition of the Jordan Structure of a Matrix" (``latex/nlaa_article.tex``).
Equation, section, table and figure numbers in the docstrings refer to that
paper.

All scripts of this package are run from the repository root, e.g.
``python -m jordan_transformer.train_from_scratch``, so the paths below are
relative to the repository root.
"""

import csv
import os
import random

import numpy as np
import scipy
import torch
from torch import nn

# ----------------------------------------------------------------------------
# Paths and experiment constants shared by all scripts
# ----------------------------------------------------------------------------
# JORDAN_OUTPUT_DIR redirects checkpoints and results, e.g. to a per-job
# directory on the cluster, so that parallel runs do not overwrite each other.
OUTPUT_DIR = os.environ.get("JORDAN_OUTPUT_DIR", "jordan_transformer")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
FIGURES_DIR = "latex/images"

# Phase 1: Encoders, Heads and Transformer trained together (Sec. 4.3).
BASE_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "model_jordan.pth")
# Phase 2: additional Encoders and Heads trained with a frozen Transformer.
EXTENDED_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "model_jordan_modified.pth")

# Data sets written by ``make_data.py`` (plan 2026-10-24_baselines_and_final_
# experiments, §5.1). JORDAN_DATA_DIR points them e.g. to /shared/results.
DATA_DIR = os.environ.get("JORDAN_DATA_DIR", os.path.join("jordan_transformer", "data"))

# 50 and 64: scalability beyond the paper's dimensions; 50 in Phase 1, 64 is
# the Phase 2 extension beyond all Phase 1 dimensions (plan 2026-10-24, §4, §8.1).
PHASE1_DIMENSIONS = [4, 6, 9, 12, 15, 28, 50]
PHASE2_DIMENSIONS = [35, 33, 25, 23, 19, 13, 7, 64]
# Padded test sets A = A_0 (+) 0_{d_2}, Eq. (5.1), Table 4: pairs (d_1, d_2), d_1 the
# dimension of A_0 and d_2 the number of zero rows/columns; the model sees the
# dimension D = d_1 + d_2. File names use (d_1, D), see ``data_path``.
OPLUS_DIMENSIONS = [(16, 3), (27, 1), (29, 4)]

KAPPA_FACTOR = 200  # kappa_max = 200 d of Eq. (2.3), bound on kappa(S) in (2.2)
EPS_MAX = 0.1  # eps_max of Eq. (2.3): fitting tolerance, also the largest noise

# Noise laws of ``sample_eps``: (eps_range, no_eps_rate). Training (Sec. 4.3)
# and test (Sec. 5.1) sets differ only in eps_min.
TRAIN_NOISE = ((1e-16, EPS_MAX), 0.1)
TEST_NOISE = ((1e-8, EPS_MAX), 0.1)

# Network input (plan 2026-10-17_certified_algorithm_and_hybrid, §7-§8.3):
# JORDAN_INPUT = "schur": powers of the real Schur form T of A (default);
#                "raw":   powers of A itself.
# JORDAN_POWERS = "double": powers computed in float64 (on the device if it is
#                 CUDA, otherwise on the CPU), then rounded to float32
#                 (default, Sec. 4.2 of the paper);
#                 "single": powers computed in float32 on the device.
# The Schur input was chosen by the small campaign of 2026-10-17 (clearly
# better than raw at d = 8). float32 powers lose the eps-level signal at the
# first vanishing power for eps <~ 1e-6 (relative error 5-30 % at d >= 35;
# plan 2026-10-24_results_final, §2), so all final runs use float64 powers.
NETWORK_INPUT = os.environ.get("JORDAN_INPUT", "schur")
POWERS_PRECISION = os.environ.get("JORDAN_POWERS", "double")
if NETWORK_INPUT not in ("schur", "raw"):
    raise ValueError(f"JORDAN_INPUT must be 'schur' or 'raw', not {NETWORK_INPUT!r}.")
if POWERS_PRECISION not in ("single", "double"):
    raise ValueError(
        f"JORDAN_POWERS must be 'single' or 'double', not {POWERS_PRECISION!r}."
    )

# Processes for the data generation (``make_data.py``) and the baselines
# (``baselines.py``) (JORDAN_WORKERS; default: all CPUs but two).
WORKERS = int(os.environ.get("JORDAN_WORKERS", max(1, (os.cpu_count() or 2) - 2)))

# Rounding model of the label bounds (plan 2026-10-12_certified_interval_targets, §4)
UNIT_ROUNDOFF = np.finfo(np.float64).eps / 2  # u = 2^-53
ROUNDING_SAFETY = 10  # safety factor on the first-order rounding bounds


# ----------------------------------------------------------------------------
# Data generation (Sec. 4.1)
# ----------------------------------------------------------------------------
def get_superdiagonal(max_block_size, d):
    """
    Sample the superdiagonal of a nilpotent Jordan matrix J of size d x d
    whose largest Jordan block has size exactly ``max_block_size``.

    A run of ``max_block_size - 1`` ones (the largest block) is placed at a
    uniformly random position and surrounded by zeros. The remaining entries
    are fair coin flips, with runs of ones capped at ``max_block_size - 1``
    so that no block exceeds the largest one.

    Uses Python's ``random`` module.

    Returns:
        np.ndarray of shape (d-1,) with entries in {0., 1.}.
    """
    longest_run = max_block_size - 1
    n = d - 1
    superdiag = np.zeros(n, dtype=float)
    run_start = random.randint(0, n - longest_run)
    superdiag[run_start : run_start + longest_run] = 1.0

    # Entries before the largest block; superdiag[run_start - 1] stays 0
    # as a separator.
    if run_start - 1 > 0:
        run = 0
        for i in range(run_start - 1):
            if run >= longest_run:
                superdiag[i] = 0.0
                continue
            superdiag[i] = random.choice([0.0, 1.0])
            if superdiag[i] == 1.0:
                run += 1
            else:
                run = 0

    # Entries after the largest block; superdiag[run_start + longest_run]
    # stays 0 as a separator.
    if run_start + longest_run + 1 < n:
        run = 0
        for i in range(run_start + longest_run + 1, n):
            if run >= longest_run:
                superdiag[i] = 0.0
                continue
            superdiag[i] = random.choice([0.0, 1.0])
            if superdiag[i] == 1.0:
                run += 1
            else:
                run = 0

    return superdiag


def sample_similarity(d):
    """
    Sample S with i.i.d. N(0, 1) entries, conditioned on
    kappa_2(S) < KAPPA_FACTOR * d (rejection sampling, Sec. 4.1).
    """
    while True:
        S = np.random.randn(d, d)
        if np.linalg.cond(S) < KAPPA_FACTOR * d:
            return S


def generate_matrix(d, max_block_size, eps):
    """
    Generate A = S (J + eps E) S^{-1}, Eq. (4.1).

    J is a nilpotent Jordan matrix with largest block ``max_block_size``
    (see ``get_superdiagonal``), E is a Ginibre matrix normalised to
    ||E||_2 = 1 and S is sampled by ``sample_similarity``.
    E is drawn also for eps = 0 to keep the random stream independent of eps.

    Returns:
        A (np.ndarray, (d, d), float64),
        rho: spectral radius of A, computed from J + eps E (similar to A,
            but better conditioned),
        cond_S: kappa_2(S),
        S, N, J (np.ndarray, (d, d), float64): the generating similarity,
            N = J + eps E and the Jordan matrix, i.e. the witness used by
            ``label_bounds``.
    """
    J = np.diag(get_superdiagonal(max_block_size, d), k=1)

    E = np.random.randn(d, d) / np.sqrt(d)
    E /= np.linalg.norm(E, ord=2)
    N = J + eps * E

    S = sample_similarity(d)
    A = S @ N @ np.linalg.inv(S)

    rho = np.max(np.abs(np.linalg.eigvals(N)))
    return A, rho, np.linalg.cond(S), S, N, J


def sample_eps(eps_range, no_eps_rate):
    """
    Spike-and-log-uniform perturbation magnitude (Sec. 4.3): eps = 0 with
    probability ``no_eps_rate``, otherwise log(eps) ~ U(log eps_min, log eps_max).
    """
    if np.random.uniform(0, 1) < no_eps_rate:
        return 0.0
    return np.exp(np.random.uniform(np.log(eps_range[0]), np.log(eps_range[1])))


def network_input(A, kind=None):
    """
    Base matrix X of the model input (whose powers X, ..., X^d the model sees).

    kind = "schur": the real Schur form T of A = Z T Z^T (Z orthogonal, T
    quasi-upper-triangular). T^k = Z^T A^k Z, so the Jordan structure, ranks
    and 2-norms are those of A^k; T is a more canonical input than A.
    kind = "raw": A itself. Default: ``NETWORK_INPUT``.

    Parameters:
        A: np.ndarray (d, d), float64.
    Returns:
        np.ndarray (d, d), float64.
    """
    kind = NETWORK_INPUT if kind is None else kind
    if kind == "schur":
        return scipy.linalg.schur(A)[0]
    if kind == "raw":
        return A
    raise ValueError(f"Unknown network input {kind!r}.")


def power_storage(inputs, device):
    """
    Put the base matrices where their powers are computed (``power_features``):
    "double" -> float64 on the device if it is CUDA, else on the CPU
    (DirectML has no float64); "single" -> float32 on the device.

    Parameters:
        inputs: np.ndarray (N, D, D), float64 (from ``network_input``).
    Returns:
        torch.Tensor (N, D, D).
    """
    X = torch.as_tensor(inputs, dtype=torch.float64)
    if POWERS_PRECISION == "single":
        return X.float().to(device)
    if torch.device(device).type == "cuda":
        return X.to(device)
    return X


def power_features(X):
    """
    Model input sequence (X, X^2, ..., X^D) by repeated right-multiplication,
    X^k = X^{k-1} X, computed in the dtype and on the device of X.

    Parameters:
        X: torch.Tensor (B, D, D).
    Returns:
        torch.Tensor (B, D, D*D), float32; row k-1 is vec(X^k).
    """
    powers = [X]
    for _ in range(X.shape[-1] - 1):
        powers.append(powers[-1] @ X)
    return torch.stack(powers, dim=1).flatten(2).float()


def predict_logits(model, D, X, device, batch_size=256):
    """
    Logits of ``model`` for base matrices X (already placed by
    ``power_storage``), in batches: powers, then the forward pass on
    ``device``.

    Returns:
        torch.Tensor (N, D) on the CPU.
    """
    out = []
    with torch.no_grad():
        for i in range(0, X.shape[0], batch_size):
            feats = power_features(X[i : i + batch_size]).to(device)
            out.append(model(D, feats).cpu())
    return torch.cat(out)


def exclusion_upper_bound(s, D, eps_tol, K):
    """
    Upper bound U on the largest attainable block from singular-value bounds:
    condition (3.1) of Theorem 3.2(i) (plan
    2026-10-12_certified_interval_targets, §2).

    A block >= k is excluded if for some p in 1..min(P, k-1)
        K * s[p-1, k-p-1] < 1 - beta_p,   beta_p = (1 + eps_tol)^p - 1,
    and U is the largest k in 1..D that is not excluded.

    Since s is nonincreasing in j, for each p the excluded j = k - p form a
    suffix starting at the first j_p with K s[p-1, j_p-1] < 1 - beta_p
    (1-based), so the smallest excluded k is min_p (j_p + p) and
    U = min(D, min_p (j_p + p) - 1).

    Parameters:
        s: np.ndarray (P, D), s[p-1, j-1] >= sigma_j(A^p), nonincreasing in j;
            P is the largest p <= D-1 with beta_p < 1.
        D: matrix dimension (number of classes).
        eps_tol: fitting tolerance eps_max of Eq. (2.2).
        K: conditioning bound kappa_max of Eq. (2.2).

    Returns:
        int U in {1, ..., D}.
    """
    P = s.shape[0]
    p = np.arange(1, P + 1)
    beta = (1 + eps_tol) ** p - 1
    below = K * s < (1 - beta)[:, None]  # (P, D)
    has_j = below.any(axis=1)
    if not has_j.any():
        return D
    j_first = np.argmax(below, axis=1) + 1  # 1-based first j per p
    k_first = np.min((j_first + p)[has_j])
    return int(min(D, k_first - 1))


def label_bounds(S, N, J, m_gen, D, eps_tol=EPS_MAX):
    """
    Certified bounds L <= m_*(A; eps_tol, K) <= U on the largest attainable
    Jordan block of Problem 2.1 for A = S N S^{-1} (padded to A (+) 0 of size D
    if D > d), with K = KAPPA_FACTOR * D
    (plan 2026-10-12_certified_interval_targets, §1-§4).

    L = m_L = m_gen is proved by the witness (S, J) of Theorem 3.1(i):
    S^{-1} A S - J = N - J; it is
    accepted if kappa(S) <= K and ||N - J||_2 <= eps_tol, both checked with
    rounding allowances. For D > d the witness is S (+) c I with
    c in [sigma_min(S), sigma_max(S)], which has the same condition number.

    U comes from the exclusion test (``exclusion_upper_bound``), i.e. from
    condition (3.1) of Theorem 3.2(i), evaluated with rigorous upper
    bounds s_{p,j} >= sigma_j(A^p) that account for rounding errors, the
    smaller of
      - direct:     SVD of S N^p S^{-1} plus the allowance tau_dir_p,
      - similarity: kappa(S) * (SVD of N^p plus the allowance tau_N_p).
    A^p is never formed from the observed A, whose powers have large rounding
    errors. Since s_{p,j} >= sigma_j(A^p), U >= m_U of Theorem 3.2(i); the
    two differ only where the allowances matter (about 1-2 % of the samples
    at d = 50, none at d <= 28). All computations are float64 (CPU).

    Parameters:
        S, N, J: np.ndarray (d, d) returned by ``generate_matrix``.
        m_gen: largest block of J (the generator label).
        D: dimension seen by the model, D >= d.
        eps_tol: fitting tolerance eps_max of Eq. (2.2).

    Returns:
        (L, U) with 1 <= L <= U <= D, or None if the witness check fails
        (then the sample has to be rejected).

    Raises:
        RuntimeError if U < L, which contradicts the Proposition of §2.
    """
    n = S.shape[0]
    K = KAPPA_FACTOR * D
    u = UNIT_ROUNDOFF
    svd_rel = ROUNDING_SAFETY * n * u  # relative accuracy of computed singular values

    # Certified upper bound on kappa(S).
    sv_S = np.linalg.svd(S, compute_uv=False)
    delta = svd_rel * sv_S[0]
    if sv_S[-1] <= delta:
        return None
    kappa = (sv_S[0] + delta) / (sv_S[-1] - delta)

    # Witness check (§1). N - J is exact in float64: entries of N on the ones
    # of J lie in [0.5, 2] (Sterbenz), the others are copied.
    residual = np.linalg.norm(N - J, 2) * (1 + svd_rel)
    if kappa > K or residual > eps_tol:
        return None

    # P = largest p <= D - 1 with beta_p = (1 + eps)^p - 1 < 1.
    P = 0
    while P + 1 <= D - 1 and (1 + eps_tol) ** (P + 1) - 1 < 1:
        P += 1
    if P == 0:
        return m_gen, D

    # Powers N^p, p = 1..P, by repeated multiplication: (P, n, n).
    powers = [N]
    for _ in range(P - 1):
        powers.append(powers[-1] @ N)
    N_pow = np.stack(powers)

    p = np.arange(1, P + 1)[:, None]  # (P, 1)
    nu_p = (np.linalg.norm(N, 2) * (1 + svd_rel)) ** p  # >= ||N||^p >= ||N^p||

    # Direct bound (§3, §4): powers, inverse, two products and the SVD.
    sv_direct = np.linalg.svd(S @ N_pow @ np.linalg.inv(S), compute_uv=False)
    tau_dir = (
        ROUNDING_SAFETY
        * u
        * nu_p
        * ((p - 1) * n**2 * kappa + n**2 * kappa**2 + 2 * n**2 * kappa + n * kappa)
    )
    # Similarity bound: sigma_j(S N^p S^{-1}) <= kappa(S) sigma_j(N^p).
    sv_N = np.linalg.svd(N_pow, compute_uv=False)
    tau_N = ROUNDING_SAFETY * u * nu_p * ((p - 1) * n**2 + n)

    s = np.minimum(sv_direct + tau_dir, kappa * (sv_N + tau_N))  # (P, n)
    # Padding: sigma_j((A (+) 0)^p) = 0 for j > n.
    s = np.concatenate([s, np.zeros((P, D - n))], axis=1)
    # sigma_j <= sigma_i for i <= j, so the running minimum is still a bound.
    s = np.minimum.accumulate(s, axis=1)

    U = exclusion_upper_bound(s, D, eps_tol, K)
    if U < m_gen:
        raise RuntimeError(
            f"Certified bounds contradict each other: L={m_gen} > U={U}."
        )
    return m_gen, U


def interval_target(L, U, D):
    """
    Uniform target (4.2) on the certified interval [L, U] (plan
    2026-10-12_certified_interval_targets, §5):
        q_i = 1{L <= i <= U} / (U - L + 1),   i = 1, ..., D.
    One-hot at L if L = U.

    Returns:
        torch.Tensor of shape (D,), float32, on CPU.
    """
    out = torch.zeros(D)
    out[L - 1 : U] = 1.0 / (U - L + 1)
    return out


def _map(fn, tasks, workers):
    """map(fn, tasks), in ``workers`` processes if workers > 1. Scripts that
    call it must be guarded by ``if __name__ == "__main__"`` (Windows starts
    workers by re-importing the main module)."""
    if workers <= 1:
        return [fn(t) for t in tasks]
    from multiprocessing import Pool

    with Pool(workers) as pool:
        return pool.map(fn, tasks, chunksize=4)


def generate_matrices(
    d,
    matrices_per_class,
    eps_range=TRAIN_NOISE[0],
    no_eps_rate=TRAIN_NOISE[1],
    pad_to=None,
    verbose=True,
):
    """
    Generate ``matrices_per_class`` matrices of the form (4.1) for every
    generator block size m = 1, ..., d, with their labels
    (plan 2026-10-24_baselines_and_final_experiments, §3.1).

    Each matrix:
      1. eps ~ ``sample_eps(eps_range, no_eps_rate)``, A from ``generate_matrix``;
      2. optionally A <- A (+) 0 of size ``pad_to`` x ``pad_to``, Eq. (5.1);
      3. labels L = m_gen <= m_* <= U (``label_bounds``); matrices whose
         witness check fails (possible only for eps within rounding of
         EPS_MAX) are rejected and resampled.
    No rescaling by rho is applied, hence rho(A) <= ||J|| + eps <= 1 + eps.
    Uses the global states of ``np.random`` and ``random``; all computations
    are float64 NumPy on the CPU.

    A fixed eps is obtained with ``eps_range=(eps, eps)``, ``no_eps_rate=0``.

    Parameters:
        d: dimension of the generated matrices (d_1 in Eq. (5.1)).
        eps_range: range of the noise magnitude; eps_range[1] <= EPS_MAX is
            required for the witness of the lower bound.
        pad_to: dimension d_1 + d_2 >= d seen by the model, or None (= d).

    Returns:
        dict of np.ndarray (N = d * matrices_per_class, D = pad_to or d),
        rows ordered by class m:
          "A":      (N, D, D), float64, the matrices,
          "m_gen":  (N,), generator block = lower label L,
          "U":      (N,), certified upper label,
          "eps":    (N,), perturbation magnitude ||eps E||_2,
          "rho":    (N,), spectral radius rho(A),
          "cond_S": (N,), kappa_2(S).
    """
    if eps_range[1] > EPS_MAX:
        raise ValueError(f"eps_range[1] = {eps_range[1]} exceeds EPS_MAX = {EPS_MAX}.")
    D = d if pad_to is None else pad_to
    m_gen, uppers, matrices, epss, rhos, conds = [], [], [], [], [], []

    for max_block_size in range(1, d + 1):
        if verbose:
            print(
                f"Generating class with d={d}, max_block_size={max_block_size}...",
                end="",
                flush=True,
            )
        accepted = 0
        while accepted < matrices_per_class:
            eps = sample_eps(eps_range, no_eps_rate)
            A, rho, cond_S, S, N, J = generate_matrix(d, max_block_size, eps)
            # rho-normalisation is disabled. Dividing by rho replaces J by
            # J / rho, which is not a Jordan matrix (superdiagonal 1 / rho);
            # writing J / rho = D J D^{-1}, D = diag(rho^i), the constraint
            # kappa(S) <= 200 d of Eq. (2.2) would only hold up to a factor
            # rho^(d-1). Without it, rho(A) <= ||J|| + eps <= 1 + eps_max.
            if D > d:
                M = np.zeros((D, D))
                M[:d, :d] = A
                A = M

            bounds = label_bounds(S, N, J, max_block_size, D)
            if bounds is None:
                continue
            m_gen.append(bounds[0])
            uppers.append(bounds[1])
            matrices.append(A)
            epss.append(eps)
            rhos.append(rho)
            conds.append(cond_S)
            accepted += 1
        if verbose:
            print("Done.")

    return {
        "A": np.stack(matrices),
        "m_gen": np.array(m_gen),
        "U": np.array(uppers),
        "eps": np.array(epss, dtype=float),
        "rho": np.array(rhos, dtype=float),
        "cond_S": np.array(conds, dtype=float),
    }


def prepare_dataset(raw):
    """
    Add the model's view to the output of ``generate_matrices`` (or a file
    loaded by ``load_dataset``): labels, the base matrices of the network
    input and the interval targets on [m_gen, U] (plan
    2026-10-24_baselines_and_final_experiments, §3.1).

    The model input is not precomputed: only the base matrix X
    (``network_input``) is stored; its powers are computed per batch
    (``power_features``).

    Returns:
        the dict ``raw`` (np.ndarray values) extended by
          "labels":  torch.long (N,), class index L - 1 = m_gen - 1,
          "upper":   torch.long (N,), class index U - 1,
          "inputs":  np.ndarray (N, D, D), float64, ``network_input(A)``,
          "targets": torch.float32 (N, D), interval targets on [L, U].
    """
    data = dict(raw)
    D = data["A"].shape[-1]
    data["labels"] = torch.tensor(data["m_gen"] - 1, dtype=torch.long)
    data["upper"] = torch.tensor(data["U"] - 1, dtype=torch.long)
    data["inputs"] = np.stack([network_input(A) for A in data["A"]])
    data["targets"] = torch.stack(
        [interval_target(int(l), int(u), D) for l, u in zip(data["m_gen"], data["U"])]
    )
    return data


def generate_dataset(
    d,
    matrices_per_class,
    eps_range=TRAIN_NOISE[0],
    no_eps_rate=TRAIN_NOISE[1],
    pad_to=None,
):
    """``prepare_dataset(generate_matrices(...))``: a data set generated in
    memory, with the same keys as ``load_dataset``."""
    return prepare_dataset(
        generate_matrices(d, matrices_per_class, eps_range, no_eps_rate, pad_to)
    )


def padded_pairs(strings=None):
    """
    Padded test sets of Eq. (5.1) as pairs (d_1, d_2): parsed from
    command-line strings "d1:d2", or ``OPLUS_DIMENSIONS`` if ``strings`` is
    None.

    Returns:
        list of (int d_1, int d_2); the model dimension is d_1 + d_2.
    """
    if strings is None:
        return list(OPLUS_DIMENSIONS)
    pairs = [tuple(int(x) for x in s.split(":")) for s in strings]
    if any(len(p) != 2 or p[0] < 1 or p[1] < 1 for p in pairs):
        raise ValueError(
            f"Padded sets must be given as d1:d2 with d1, d2 >= 1: {strings}"
        )
    return pairs


def data_path(kind, d, seed=None, pad_to=None):
    """
    File of a data set written by ``make_data.py`` (plan
    2026-10-24_baselines_and_final_experiments, §5.1):
    ``DATA_DIR/{kind}[_s{seed}]_d{d}[_pad{pad_to}].npz``, kind in
    {"train", "val", "test"}; training sets depend on the seed.
    """
    name = kind
    if seed is not None:
        name += f"_s{seed}"
    name += f"_d{d}"
    if pad_to is not None and pad_to != d:
        name += f"_pad{pad_to}"
    return os.path.join(DATA_DIR, name + ".npz")


def load_dataset(path):
    """Load a set written by ``make_data.py`` and add the model's view
    (``prepare_dataset``)."""
    with np.load(path) as f:
        raw = {key: f[key] for key in f.files}
    return prepare_dataset(raw)


# ----------------------------------------------------------------------------
# Model (Sec. 4.2, Fig. 1, Table 1)
# ----------------------------------------------------------------------------
class MatrixEncoder(nn.Module):
    """Dimension-specific encoder E_d: R^{d^2 + 1} -> R^{d_latent}; MLP with
    three hidden layers of width 128 and ReLU activations. The input of token
    k is [vec(T^k); k/d], i.e. the power together with its normalised index
    (plan 2026-10-11_small_campaign_positional_encoding)."""

    def __init__(self, d, out_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d * d + 1, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, out_dim),
        )

    def forward(self, F_k):
        return self.net(F_k)


class JordanClassifier(nn.Module):
    """Dimension-specific classification head C_d: R^{d_latent} -> R^d; MLP
    with one hidden layer of width 128. Outputs logits."""

    def __init__(self, num_classes, in_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(), nn.Linear(128, num_classes)
        )

    def forward(self, h):
        return self.net(h)


class JordanTransformer(nn.Module):
    """Dimension-independent Transformer encoder (2 layers, 4 heads,
    feed-forward width 4 * dim). It has no positional encoding of its own; the
    power index k is given to the encoders E_d (see ``JordanNet.forward``)."""

    def __init__(self, dim, num_layers=2, num_heads=4):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=4 * dim,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers, enable_nested_tensor=False
        )

    def forward(self, Z, return_attention=False):
        """
        Parameters:
            Z: (B, L, dim) input sequence.
            return_attention: if True, also return the list of per-layer
                attention matrices (B, L, L), averaged over heads.
        """
        if not return_attention:
            return self.encoder(Z)

        # Manual pass: the attention weights are recomputed from each layer's
        # input (the layers are post-LN, so self_attn sees the raw input),
        # then the layer itself is applied unchanged.
        all_attentions = []
        x = Z
        for layer in self.encoder.layers:
            _, attn_weights = layer.self_attn(x, x, x, need_weights=True)
            all_attentions.append(attn_weights)
            x = layer(x)

        return x, all_attentions


class JordanNet(nn.Module):
    """
    Full model (Fig. 1): per-dimension encoders E_d, a shared LayerNorm,
    the shared Transformer, mean pooling and per-dimension heads C_d.

    Note: ``train_jordan_net`` never optimises ``self.norm``, so its affine
    parameters stay at gamma = 1, beta = 0 (parameter-free LayerNorm).
    """

    def __init__(self, encode_dim=32, num_heads=4):
        super().__init__()
        self.encode_dim = encode_dim

        self.supported_dimensions = set()

        self.encoders = nn.ModuleDict()
        self.norm = nn.LayerNorm(encode_dim)
        self.classifiers = nn.ModuleDict()
        self.transformer = JordanTransformer(
            encode_dim, num_layers=2, num_heads=num_heads
        )

    def add_dimension(self, d):
        """Add a new encoder E_d and head C_d for matrices of dimension d."""
        if d in self.supported_dimensions:
            raise ValueError(f"Dimension {d} is already supported.")
        self.supported_dimensions.add(d)
        self.encoders[str(d)] = MatrixEncoder(d, out_dim=self.encode_dim)
        self.classifiers[str(d)] = JordanClassifier(
            num_classes=d, in_dim=self.encode_dim
        )

    def forward(self, d, features, return_attention=False):
        """
        Parameters:
            d: matrix dimension (selects E_d and C_d).
            features: (B, d, d*d), flattened powers T^1, ..., T^d.

        Returns:
            logits (B, d); with ``return_attention`` also the per-layer
            attention matrices and the encoder outputs y_k (B, d, d_latent)
            before the LayerNorm.
        """
        # Append k/d, k = 1..d, as an extra input column: (B, d, d*d + 1).
        # Without it the model is a permutation-invariant function of the
        # set {T^1, ..., T^d} (encoders act per token, no PE, mean pooling).
        k = torch.arange(1, d + 1, dtype=features.dtype, device=features.device)
        k_col = (k / d).view(1, d, 1).expand(features.shape[0], d, 1)
        features = torch.cat([features, k_col], dim=-1)

        Z_e = self.encoders[str(d)](features)  # (B, d, d_latent)
        Z = self.norm(Z_e)

        if return_attention:
            Z, attn_weights = self.transformer(Z, return_attention=True)
        else:
            Z = self.transformer(Z)

        h = Z.mean(dim=1)  # mean pooling over the d tokens
        logits = self.classifiers[str(d)](h)

        if return_attention:
            return logits, attn_weights, Z_e
        return logits


def load_checkpoint(path):
    """
    Load a state dict onto the CPU.

    ``weights_only=False`` is required by the existing checkpoints, which were
    saved from DirectML tensors; only load trusted files.
    """
    return torch.load(path, map_location="cpu", weights_only=False)


def save_checkpoint(model, path):
    """Save the state dict of ``model`` with all tensors moved to the CPU, so
    the checkpoint does not depend on the training device."""
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)


def load_model(path, dimensions=None, device="cpu"):
    """Build a JordanNet supporting ``dimensions``, load the state dict from
    ``path`` and move it to ``device`` in eval mode. If ``dimensions`` is
    None, they are read from the encoder keys of the checkpoint."""
    state = load_checkpoint(path)
    if dimensions is None:
        dimensions = sorted(
            {int(key.split(".")[1]) for key in state if key.startswith("encoders.")}
        )
    model = JordanNet(encode_dim=32)
    for d in dimensions:
        model.add_dimension(d)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


# ----------------------------------------------------------------------------
# Training (Sec. 4.3)
# ----------------------------------------------------------------------------
def emd_loss(logits, target_dist, reduction="mean"):
    """
    Squared Earth Mover's Distance (Sec. 4.3) between q_hat =
    softmax(logits) and the target q over the ordered classes (plan
    2026-10-12_certified_interval_targets, §6):
        L_EMD = sum_k (F_hat_k - F_k)^2,
    with the CDFs F_hat_k = sum_{i<=k} q_hat_i and F_k = sum_{i<=k} q_i.
    Summed (not averaged) over k, so that for one-hot q_hat = e_a, q = e_b
    it equals the class error |a - b|.

    Parameters:
        logits: (B, C); target_dist: (B, C), rows sum to 1.
        reduction: "mean" (average over the batch) or "none" (per sample, (B,)).
    """
    # CDF as a product with the upper-triangular ones matrix T, T[i, k] =
    # 1{i <= k}: F = q T. Equivalent to torch.cumsum, whose backward crashes
    # on DirectML.
    C = logits.shape[-1]
    T = torch.ones(C, C, dtype=logits.dtype, device=logits.device).triu()
    diff = (torch.softmax(logits, dim=-1) - target_dist.to(logits.dtype)) @ T
    per_sample = (diff**2).sum(dim=-1)
    if reduction == "none":
        return per_sample
    return per_sample.mean()


def train_jordan_net(
    model,
    datasets,
    checkpoint_path,
    device,
    num_epochs=50,
    batch_size=64,
    lr=1e-3,
    patience=3,
    train_transformer=True,
    history_path=None,
):
    """
    Train ``model`` with Adam, cosine annealing (no restarts), an 80/20
    train/validation split and early stopping on the validation EMD loss
    (``emd_loss``).

    Only the encoders and heads of the dimensions in ``datasets`` (and the
    Transformer if ``train_transformer``) are optimised. Within an epoch the
    dimensions are processed one after another.

    The base matrices of all samples are placed once by ``power_storage``
    (on the device where possible); the powers are computed per batch.

    Parameters:
        datasets: dict d -> dataset with the keys "inputs" (np.ndarray
            (N, d, d), base matrices) and "targets" (torch (N, d)), e.g. from
            ``generate_dataset``.
        checkpoint_path: the best model (lowest validation loss) is saved here
            and loaded back at the end of training; the returned model is
            this best model.
        history_path: optional CSV with per-epoch losses and learning rate.
    """
    training_dimensions = list(datasets.keys())
    if not set(training_dimensions).issubset(model.supported_dimensions):
        raise ValueError(
            f"Model does not support all training dimensions. "
            f"Model supports: {model.supported_dimensions}, "
            f"Training dimensions: {training_dimensions}"
        )
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    if history_path is not None:
        os.makedirs(os.path.dirname(history_path), exist_ok=True)
        with open(history_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "lr"])

    data, split = {}, {}
    for d in training_dimensions:
        X = power_storage(datasets[d]["inputs"], device)
        data[d] = (X, datasets[d]["targets"].to(X.device))
        # Split train/validation (80/20)
        n_samples = X.shape[0]
        idx = torch.randperm(n_samples)
        split[d] = (idx[: int(0.8 * n_samples)], idx[int(0.8 * n_samples) :])

    def batches(d, which, shuffle):
        """(features on device, targets on device) for one pass over a split."""
        X, targets = data[d]
        idx = split[d][which]
        if shuffle:
            idx = idx[torch.randperm(len(idx))]
        for i in range(0, len(idx), batch_size):
            b = idx[i : i + batch_size].to(X.device)
            yield power_features(X[b]).to(device), targets[b].to(device)

    model.to(device)

    parameters = []
    if train_transformer:
        parameters.extend(model.transformer.parameters())
    for d in training_dimensions:
        parameters.extend(model.encoders[str(d)].parameters())
        parameters.extend(model.classifiers[str(d)].parameters())

    optimizer = torch.optim.Adam(parameters, lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    n_train = sum(len(split[d][0]) for d in training_dimensions)
    n_val = sum(len(split[d][1]) for d in training_dimensions)
    best_val_loss = float("inf")
    epochs_no_improve = 0

    for epoch in range(num_epochs):
        # ===== TRAIN =====
        model.train()
        train_loss = 0.0
        for d in training_dimensions:
            for batch_features, batch_dist in batches(d, 0, shuffle=True):
                optimizer.zero_grad()
                loss = emd_loss(model(d, batch_features), batch_dist)

                if loss.isnan():
                    print("NaN loss encountered, stopping training.")
                    return model

                loss.backward()
                optimizer.step()

                train_loss += loss.item() * batch_features.size(0)
        train_loss /= n_train

        # ===== VALIDATION =====
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for d in training_dimensions:
                for batch_features, batch_dist in batches(d, 1, shuffle=False):
                    loss = emd_loss(model(d, batch_features), batch_dist)
                    val_loss += loss.item() * batch_features.size(0)
        val_loss /= n_val

        scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch [{epoch+1}/{num_epochs}] | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f} | "
            f"LR: {current_lr:.2e}"
        )
        if history_path is not None:
            with open(history_path, "a", newline="") as f:
                csv.writer(f).writerow([epoch, train_loss, val_loss, current_lr])

        # ===== EARLY STOPPING =====
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            epochs_no_improve = 0
            save_checkpoint(model, checkpoint_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(
                    f"Early stopping triggered at epoch {epoch+1}. "
                    f"Best Val Loss: {best_val_loss:.6f}"
                )
                break

    model.load_state_dict(load_checkpoint(checkpoint_path))
    return model


# ----------------------------------------------------------------------------
# Evaluation (Sec. 5)
# ----------------------------------------------------------------------------
RESULT_COLUMNS = [
    "lower_class",
    "upper_class",
    "pred_class",
    "pred_alpha",
    "emd_loss",
    "E_norm",
    "S_cond",
    "rad",
]

# Grid of the quantile level alpha (plan 2026-10-24_baselines_and_final_
# experiments, §8.2): 0.02, 0.04, ..., 0.98.
ALPHA_GRID = np.round(0.02 * np.arange(1, 50), 2)


def quantile_prediction(logits, alpha):
    """
    Quantile decision rule (plan 2026-10-24_baselines_and_final_experiments,
    §8.2): m_alpha = min{k : F_hat_k >= alpha}, with the predicted CDF
    F_hat_k = sum_{i<=k} softmax(logits)_i; D if no such k (rounding).

    Parameters:
        logits: torch.Tensor (N, D) on the CPU.
        alpha: float or np.ndarray (G,) of levels in (0, 1).
    Returns:
        np.ndarray (N,) or (N, G) of int, 1-based block sizes.
    """
    F = torch.softmax(logits.double(), dim=-1).cumsum(dim=-1).numpy()  # (N, D)
    a = np.asarray(alpha, dtype=float)
    reached = F[:, :, None] >= a.reshape(1, 1, -1)  # (N, D, G)
    # argmax gives the first k with F_hat_k >= alpha (0 if there is none).
    m = np.where(reached.any(axis=1), reached.argmax(axis=1) + 1, F.shape[1])
    return m[:, 0] if a.ndim == 0 else m


def tuned_alpha(model, D, device):
    """
    alpha* of plan §8.2 for the model dimension D: the smallest alpha of
    ``ALPHA_GRID`` with the largest interval accuracy on the validation set
    ``val_d{D}.npz``. Read from ``RESULTS_DIR/alpha_d{D}.csv`` if it exists
    (so padded tests reuse the alpha of the model dimension d_1 + d_2),
    otherwise tuned and written there together with the validation curve
    and the argmax accuracy.

    Returns:
        float alpha*.
    """
    path = os.path.join(RESULTS_DIR, f"alpha_d{D}.csv")
    if os.path.exists(path):
        with open(path, newline="") as f:
            return float(next(csv.DictReader(f))["alpha"])
    val = load_dataset(data_path("val", D))
    model.eval()
    logits = predict_logits(model, D, power_storage(val["inputs"], device), device)
    L, U = val["m_gen"], val["U"]
    m = quantile_prediction(logits, ALPHA_GRID)  # (N, G)
    curve = np.mean((m >= L[:, None]) & (m <= U[:, None]), axis=0)
    i = int(np.argmax(curve))  # first, i.e. smallest, maximiser
    m_argmax = torch.argmax(logits, dim=-1).numpy() + 1
    acc_argmax = np.mean((m_argmax >= L) & (m_argmax <= U))
    if i in (0, len(ALPHA_GRID) - 1):
        print(f"WARNING: alpha = {ALPHA_GRID[i]} is at the edge of the grid.")
    print(
        f"d={D}: alpha*={ALPHA_GRID[i]:.2f} (val acc {curve[i]:.4f}; "
        f"argmax {acc_argmax:.4f})"
    )
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["d", "alpha", "val_acc", "val_acc_argmax"])
        writer.writerow([D, ALPHA_GRID[i], curve[i], acc_argmax])
    with open(os.path.join(RESULTS_DIR, f"alpha_curve_d{D}.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["alpha", "val_acc"])
        writer.writerows(zip(ALPHA_GRID, curve))
    return float(ALPHA_GRID[i])


def evaluate(model, data, device, alpha=None, chunk_size=20_000):
    """
    Evaluate ``model`` on a data set (``load_dataset`` / ``generate_dataset``)
    whose matrices have the model dimension D = data["inputs"].shape[-1]
    (padded sets included). The base matrices are moved to the device in
    chunks of ``chunk_size`` rows to bound memory.

    Returns:
        dict with lists keyed by ``RESULT_COLUMNS``, in the row order of
        ``data``: class indices L - 1 = m_gen - 1 and U - 1 of the labels,
        predicted class indices (argmax of q_hat; and the quantile rule
        ``quantile_prediction`` with ``alpha`` as "pred_alpha" if alpha is
        given), per-sample EMD loss, eps, kappa(S) and rho(A).
    """
    model.eval()
    D = data["inputs"].shape[-1]
    results = {
        "lower_class": data["labels"].tolist(),
        "upper_class": data["upper"].tolist(),
        "pred_class": [],
        "emd_loss": [],
        "E_norm": data["eps"].tolist(),
        "S_cond": data["cond_S"].tolist(),
        "rad": data["rho"].tolist(),
    }
    if alpha is not None:
        results["pred_alpha"] = []
    for start in range(0, len(data["inputs"]), chunk_size):
        X = power_storage(data["inputs"][start : start + chunk_size], device)
        logits = predict_logits(model, D, X, device)
        loss = emd_loss(
            logits, data["targets"][start : start + chunk_size], reduction="none"
        )
        results["pred_class"].extend(torch.argmax(logits, dim=-1).tolist())
        if alpha is not None:
            results["pred_alpha"].extend(
                (quantile_prediction(logits, alpha) - 1).tolist()
            )
        results["emd_loss"].extend(loss.tolist())
    return results


def save_results(results, path):
    """Write the output of ``evaluate`` to a CSV file at ``path``."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    columns = [key for key in RESULT_COLUMNS if key in results]
    with open(path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(zip(*(results[key] for key in columns)))
    return path
