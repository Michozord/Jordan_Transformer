"""
Certified numerical algorithm for the largest attainable Jordan block.

For a matrix A (float64, d x d) it computes two integers

    L_A <= m_*(A; eps, K) <= U_A,

where m_* is the answer to Eq. (1) of the paper (eps = EPS_MAX, K = 200 d).
Both bounds are proved: U_A by the exclusion test, L_A by an explicit
certificate (S, J_mu) with kappa(S) <= K and ||S^{-1} A S - J_mu||_2 <= eps.
Rounding errors are covered by the "first-order bounds x 10" model used in
``jordan.label_bounds``.

The search for L_A can start from a hint (the network's guess of the largest
block), which changes only the order of the tries, never the checks.

Plan: ``plans/2026-10-17_certified_algorithm_and_hybrid.md`` (sections in the
docstrings refer to it). Proofs: ``latex/numerical_algorithm.tex``.
Everything here is float64 NumPy on the CPU.
"""

import time
from collections import namedtuple

import numpy as np
import scipy.optimize

from jordan_transformer.jordan import (
    EPS_MAX,
    KAPPA_FACTOR,
    ROUNDING_SAFETY,
    UNIT_ROUNDOFF,
    exclusion_upper_bound,
)

# Thresholds tau of the candidate structures (§4.2): N_TOLERANCES values,
# geometrically spaced in [1e-4 / K, 1].
N_TOLERANCES = 17
# Iteration limits of one try (§4.3): starting vectors, then the whole S.
TOP_ITERATIONS = 500
REFINE_ITERATIONS = 300
# Weight of the residual in the starting-vector objective Phi (§4.3 step 2).
RESIDUAL_WEIGHT = 100.0
# kappa target and penalty weight of the whole-S refinement (§4.3 step 3).
# The check itself uses K; the target only keeps the optimiser below it.
KAPPA_TARGET = 0.995
PENALTY_WEIGHT = 1e4
# Margin of a certificate used as a training label (§4.1): covers the
# difference between the stored A and the exact S_0 N S_0^{-1}.
LABEL_MARGIN = 1e-4

LowerBoundResult = namedtuple("LowerBoundResult", ["L", "U", "mu", "S", "log"])
LowerBoundResult.__doc__ = """
Result of ``lower_bound``.

    L:   L_A (0 if no certificate was found),
    U:   U_A,
    mu:  block sizes of the best certificate (list, largest first) or None,
    S:   its change of basis (d x d) or None,
    log: list of dicts, one per try: {"mu": list, "kind": str, "success":
         bool, "seconds": float}; kind is "greedy", "built" or "directed".
"""


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def default_K(d):
    """Allowed condition number K = 200 d of Eq. (1)."""
    return KAPPA_FACTOR * d


def conjugate_partition(p):
    """Conjugate partition: numbers of parts >= j, j = 1, 2, ...
    Maps block sizes mu to level sizes w and back."""
    p = [x for x in p if x > 0]
    if not p:
        return []
    return [sum(1 for x in p if x >= j) for j in range(1, max(p) + 1)]


def jordan_matrix(mu):
    """Nilpotent Jordan matrix J_mu (blocks in the order of mu), J e_{i+1} = e_i
    inside each block. Returns np.ndarray (d, d), d = sum(mu)."""
    d = sum(mu)
    J = np.zeros((d, d))
    offset = 0
    for size in mu:
        for i in range(size - 1):
            J[offset + i, offset + i + 1] = 1.0
        offset += size
    return J


def with_largest_block(mu, k):
    """
    Block structure close to ``mu`` whose largest block is exactly k (§6.1):
    if mu_1 < k, vectors are moved from the smallest blocks into the largest;
    if mu_1 > k, the largest block is cut into pieces of size <= k.
    Returns a list (largest first) or None if k > d.
    """
    mu = sorted(mu, reverse=True)
    d = sum(mu)
    if k > d:
        return None
    first, rest = mu[0], mu[1:]
    if first < k:
        need = k - first
        rest = sorted(rest)  # smallest first
        while need > 0:
            take = min(need, rest[0])
            rest[0] -= take
            need -= take
            if rest[0] == 0:
                rest.pop(0)
        out = [k] + rest
    else:
        out = [k]
        left = first - k
        while left > 0:
            out.append(min(k, left))
            left -= min(k, left)
        out += rest
    return sorted(out, reverse=True)


# ----------------------------------------------------------------------------
# Upper bound U_A (§3)
# ----------------------------------------------------------------------------
def max_power(d, eps=EPS_MAX):
    """P: the largest p <= d - 1 with beta_p = (1 + eps)^p - 1 < 1 (7 for eps = 0.1)."""
    P = 0
    while P + 1 <= d - 1 and (1 + eps) ** (P + 1) - 1 < 1:
        P += 1
    return P


def upper_bound_from_A(A, eps=EPS_MAX, K=None):
    """
    U_A from the exclusion test (§3.1) with the singular values of A^p
    replaced by upper bounds that cover rounding errors (§3.2):

        s_{p,j} = sigma_j(X_p) + c_svd sigma_1(X_p) + e_p,

    X_1 = A, X_{q+1} = fl(X_q A), and e_p >= ||X_p - A^p||_2 from
        e_0 = e_1 = 0,
        e_p = sum_{q=1}^{p-1} c_prod ||X_q|| ||A|| (||X_{p-1-q}|| + e_{p-1-q}),
    which follows from X_p - A^p = sum_q F_q A^{p-1-q} with the local errors
    ||F_q|| <= c_prod ||X_q|| ||A||. c_prod = 10 n^2 u, c_svd = 10 n u (the
    model of ``label_bounds``).

    Parameters:
        A: np.ndarray (d, d), float64.
        eps, K: tolerances of Eq. (1); K defaults to 200 d.

    Returns:
        int U_A in {1, ..., d}.
    """
    d = A.shape[0]
    K = default_K(d) if K is None else K
    P = max_power(d, eps)
    if P == 0:
        return d
    c_prod = ROUNDING_SAFETY * d * d * UNIT_ROUNDOFF
    c_svd = ROUNDING_SAFETY * d * UNIT_ROUNDOFF

    X = [np.eye(d), A]
    for _ in range(P - 1):
        X.append(X[-1] @ A)
    svals = [None] + [np.linalg.svd(X[p], compute_uv=False) for p in range(1, P + 1)]
    norms = [1.0] + [svals[p][0] * (1 + c_svd) for p in range(1, P + 1)]

    err = [0.0, 0.0]  # e_0, e_1
    for p in range(2, P + 1):
        err.append(
            sum(
                c_prod * norms[q] * norms[1] * (norms[p - 1 - q] + err[p - 1 - q])
                for q in range(1, p)
            )
        )

    s = np.stack([svals[p] + c_svd * svals[p][0] + err[p] for p in range(1, P + 1)])
    # sigma_j <= sigma_i for i <= j, so the running minimum is still an upper bound.
    s = np.minimum.accumulate(s, axis=1)
    return exclusion_upper_bound(s, d, eps, K)


# ----------------------------------------------------------------------------
# Checking a certificate (§4.1)
# ----------------------------------------------------------------------------
def check_certificate(A, S, mu, eps=EPS_MAX, K=None, margin=0.0):
    """
    Check kappa(S) <= K and ||S^{-1} A S - J_mu||_2 + tau + margin <= eps.

    S^{-1} A S is computed by solving S B = A S (no explicit inverse). The
    rounding allowance is tau = 10 n u kappa (||A|| + ||B||), and kappa is
    enlarged by (1 + 20 n u) / (1 - 20 n u kappa).

    Returns:
        (ok, residual, kappa): bool and the two enlarged values.
    """
    d = A.shape[0]
    K = default_K(d) if K is None else K
    B = np.linalg.solve(S, A @ S)
    residual = np.linalg.norm(B - jordan_matrix(mu), 2)
    sv = np.linalg.svd(S, compute_uv=False)
    if sv[-1] <= 0 or not np.all(np.isfinite(sv)):
        return False, np.inf, np.inf
    kappa = sv[0] / sv[-1]
    rel = 20 * d * UNIT_ROUNDOFF
    if rel * kappa >= 1:
        return False, np.inf, np.inf
    tau = 10 * UNIT_ROUNDOFF * d * kappa * (np.linalg.norm(A, 2) + np.linalg.norm(B, 2))
    residual = residual + tau
    kappa = kappa * (1 + rel) / (1 - rel * kappa)
    return bool(residual + margin <= eps and kappa <= K), residual, kappa


# ----------------------------------------------------------------------------
# Candidate structures: levels (§4.2)
# ----------------------------------------------------------------------------
def levels(A, tol=None, sizes=None):
    """
    Split R^d into levels by repeated SVD rank decisions.

    At step i, M is the not yet split part of Q^T A Q; its right singular
    vectors for the k_i smallest singular values become level i, with
        k_i = max(1, #{sigma <= tol})   (tol given), or
        k_i = sizes[i]                  (sizes given: prescribed level sizes).
    Level 1 holds directions that A (almost) sends to zero, level 2 those that
    A (almost) sends into level 1, and so on.

    Returns:
        Q: np.ndarray (d, d), orthogonal, levels in its columns in order 1..r;
        level_sizes: list [k_1, ..., k_r].
    """
    d = A.shape[0]
    Q = np.eye(d)
    B = A.copy()
    start, level_sizes = 0, []
    while start < d:
        M = B[start:, start:]
        _, s, Vt = np.linalg.svd(M)
        i = len(level_sizes)
        if sizes is not None:
            k = sizes[i] if i < len(sizes) else d - start
        else:
            k = max(1, int(np.sum(s <= tol)))
        k = min(k, d - start)
        V = Vt.T
        n = M.shape[0]
        Z = np.concatenate([V[:, n - k :], V[:, : n - k]], axis=1)
        B[:, start:] = B[:, start:] @ Z
        B[start:, :] = Z.T @ B[start:, :]
        Q[:, start:] = Q[:, start:] @ Z
        level_sizes.append(k)
        start += k
    return Q, level_sizes


def is_nonincreasing(sizes):
    return all(sizes[i] >= sizes[i + 1] for i in range(len(sizes) - 1))


def candidate_structures(A, K=None):
    """
    Candidate block structures from ``levels`` for N_TOLERANCES thresholds tau
    in geomspace(1e-4 / K, 1). Level sizes w that are not non-increasing are
    dropped; otherwise mu = conjugate(w) and the largest block is len(w).

    Returns:
        list of (mu, Q, w) without duplicates, largest block first (ties:
        smaller threshold first).
    """
    d = A.shape[0]
    K = default_K(d) if K is None else K
    found = {}
    for tol in np.geomspace(1e-4 / K, 1.0, N_TOLERANCES):
        Q, w = levels(A, tol=tol)
        if is_nonincreasing(w) and tuple(w) not in found:
            found[tuple(w)] = (conjugate_partition(w), Q, w)
    return sorted(found.values(), key=lambda c: -c[0][0])


# ----------------------------------------------------------------------------
# One try (§4.3)
# ----------------------------------------------------------------------------
def chain_tops(A, Q, w):
    """
    Starting vectors ("tops") of the chains for levels Q with sizes w, chosen
    top-down: the tops of the length-j chains span the part of level j that is
    orthogonal to the images of the longer chains' tops.

    Returns:
        list of (length, x, P): chain length, starting vector x (d,), and P,
        an orthonormal basis (d, w_1 + ... + w_length) of levels 1..length, in
        which x is later optimised (x = P y).
    """
    offsets = np.concatenate([[0], np.cumsum(w)])
    level = [Q[:, offsets[i] : offsets[i + 1]] for i in range(len(w))]
    tops = {}  # level index (0-based) -> matrix of starting vectors
    for j in range(len(w) - 1, -1, -1):
        images = []
        for l, X in tops.items():
            Y = X
            for _ in range(l - j):
                Y = A @ Y
            images.append(Y)
        if images:
            proj = level[j].T @ np.concatenate(images, axis=1)
            U, _, _ = np.linalg.svd(proj, full_matrices=True)
            complement = U[:, min(proj.shape) :]
        else:
            complement = np.eye(level[j].shape[1])
        if complement.shape[1] > 0:
            tops[j] = level[j] @ complement
    out = []
    for l in sorted(tops, reverse=True):
        for c in range(tops[l].shape[1]):
            out.append((l + 1, tops[l][:, c], Q[:, : offsets[l + 1]]))
    return out


def chain_basis(powers, chains, ys):
    """S(x) = [A^{l-1} x, ..., A x, x] for each chain (bottom first), x = P y."""
    cols = []
    for (l, _, P), y in zip(chains, ys):
        x = P @ y
        cols.extend(powers[l - 1 - i] @ x for i in range(l))
    return np.stack(cols, axis=1)


def optimize_tops(A, chains, eps=EPS_MAX, maxiter=TOP_ITERATIONS):
    """
    §4.3 step 2: minimise over the starting vectors x_i = P_i y_i
        Phi(y) = log kappa(S(y)) + lambda ||S^{-1} Y||_F^2 / eps^2,
    Y = [A^{l_1} x_1, ..., A^{l_q} x_q]. S^{-1} Y is exactly the nonzero part
    of S^{-1} A S - J_mu (one column per chain, Lemma in
    numerical_algorithm.tex §1.2), so Phi trades conditioning against error.
    Analytic gradient, L-BFGS.

    Returns:
        (S, mu): the basis (d, d) and the chain lengths in its column order.
    """
    d = A.shape[0]
    longest = max(l for l, _, _ in chains)
    powers = [np.eye(d)]
    for _ in range(longest):
        powers.append(powers[-1] @ A)
    splits = np.cumsum([P.shape[1] for _, _, P in chains])[:-1]
    y0 = np.concatenate([P.T @ x for _, x, P in chains])
    # column of S that holds A^j x_i
    columns, offset = [], 0
    for l, _, _ in chains:
        columns.append([offset + (l - 1 - j) for j in range(l)])
        offset += l
    weight = RESIDUAL_WEIGHT / eps**2

    def value_and_grad(yv):
        ys = np.split(yv, splits)
        S = chain_basis(powers, chains, ys)
        U, s, Vt = np.linalg.svd(S)
        if s[-1] <= 0 or not np.all(np.isfinite(s)):
            return 1e30, np.zeros_like(yv)
        f = np.log(s[0] / s[-1])
        # d log kappa / dS
        dS = np.outer(U[:, 0], Vt[0]) / s[0] - np.outer(U[:, -1], Vt[-1]) / s[-1]
        Y = np.stack([powers[l] @ (P @ y) for (l, _, P), y in zip(chains, ys)], axis=1)
        R = np.linalg.solve(S, Y)
        f += weight * np.sum(R * R)
        G = np.linalg.solve(S.T, R)  # S^{-T} R
        dS = dS - 2 * weight * (G @ R.T)
        grads = []
        for i, ((l, _, P), _) in enumerate(zip(chains, ys)):
            g = sum(powers[j].T @ dS[:, columns[i][j]] for j in range(l))
            g = g + 2 * weight * powers[l].T @ G[:, i]
            grads.append(P.T @ g)
        return f, np.concatenate(grads)

    res = scipy.optimize.minimize(
        value_and_grad, y0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter}
    )
    S = chain_basis(powers, chains, np.split(res.x, splits))
    return S, [l for l, _, _ in chains]


def refine_basis(A, S_c, J, K, q=2, maxiter=REFINE_ITERATIONS):
    """
    §4.3 step 3: with S = S_c X and B_c = S_c^{-1} A S_c minimise over X
        sum_i sigma_i(X^{-1} B_c X - J)^q
          + w max(0, log(kappa(S_c X) / (KAPPA_TARGET K)))^2,
    starting from X = I (q = 2 is the squared Frobenius norm, q = 8 is close
    to the spectral norm). Unlike chain bases, this allows chain links
    slightly different from 1, which is needed near the border of
    attainability.

    Returns:
        S (d, d).
    """
    d = A.shape[0]
    B_c = np.linalg.solve(S_c, A @ S_c)
    log_target = np.log(KAPPA_TARGET * K)

    def value_and_grad(xv):
        X = xv.reshape(d, d)
        try:
            Xi = np.linalg.inv(X)
        except np.linalg.LinAlgError:
            return 1e30, np.zeros_like(xv)
        B = Xi @ B_c @ X
        M = B - J
        if q == 2:
            f = np.sum(M * M)
            dM = 2 * M
        else:
            U, s, Vt = np.linalg.svd(M)
            f = np.sum(s**q)
            dM = q * (U * s ** (q - 1)) @ Vt
        G = Xi.T @ dM
        g = B_c.T @ G - G @ B.T
        U, s, Vt = np.linalg.svd(S_c @ X)
        log_kappa = np.log(s[0] / s[-1])
        if log_kappa > log_target:
            excess = log_kappa - log_target
            f += PENALTY_WEIGHT * excess**2
            dlk = S_c.T @ (
                np.outer(U[:, 0], Vt[0]) / s[0] - np.outer(U[:, -1], Vt[-1]) / s[-1]
            )
            g = g + 2 * PENALTY_WEIGHT * excess * dlk
        return f, g.ravel()

    res = scipy.optimize.minimize(
        value_and_grad,
        np.eye(d).ravel(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": maxiter},
    )
    return S_c @ res.x.reshape(d, d)


def try_structure(A, Q, w, eps=EPS_MAX, K=None, margin=0.0):
    """
    One try (§4.3) for the structure given by levels Q with sizes w:
    chain tops -> optimise the starting vectors -> check -> refine the whole
    S (q = 2, then q = 8) -> check.

    Returns:
        (ok, mu, S): success, chain lengths (column order of S), and the
        certificate S (or the best attempt).
    """
    d = A.shape[0]
    K = default_K(d) if K is None else K
    if not is_nonincreasing(w):
        return False, None, None
    try:
        S, mu = optimize_tops(A, chain_tops(A, Q, w), eps)
        ok, _, kappa = check_certificate(A, S, mu, eps, K, margin)
    except (np.linalg.LinAlgError, ValueError):
        return False, None, None
    if ok:
        return True, mu, S
    if not np.isfinite(kappa) or kappa > 1e12:
        return False, mu, S
    J = jordan_matrix(mu)
    for q in (2, 8):
        try:
            S = refine_basis(A, S, J, K, q=q)
            ok, _, _ = check_certificate(A, S, mu, eps, K, margin)
        except (np.linalg.LinAlgError, ValueError):
            return False, mu, S
        if ok:
            return True, mu, S
    return False, mu, S


# ----------------------------------------------------------------------------
# The search (§4.4) and the search with a hint (§6.1)
# ----------------------------------------------------------------------------
def bigger_structures(mu, k_max):
    """
    Structures with a larger first block derived from mu (§4.4): move one
    vector from the smallest block into the largest, or join the largest
    block with another block. Only first blocks <= k_max.
    """
    mu = sorted(mu, reverse=True)
    out = []
    if len(mu) > 1 and mu[0] + 1 <= k_max:
        nu = mu.copy()
        nu[0] += 1
        nu[-1] -= 1
        out.append(sorted([x for x in nu if x > 0], reverse=True))
    for j in range(1, len(mu)):
        if mu[0] + mu[j] <= k_max:
            nu = mu[:j] + mu[j + 1 :]
            nu[0] += mu[j]
            out.append(sorted(nu, reverse=True))
    return out


class _Search:
    """State of one search: the best certificate so far and the log of tries."""

    def __init__(self, A, eps, K, U_A, margin):
        self.A, self.eps, self.K, self.U, self.margin = A, eps, K, U_A, margin
        self.L, self.mu, self.S = 0, None, None
        self.log = []
        self.tried = set()

    def run(self, mu, kind, Q=None, w=None):
        """Try structure mu (levels Q, w if given, else prescribed sizes)."""
        if w is None:
            w = conjugate_partition(mu)
        if tuple(w) in self.tried:
            return False
        self.tried.add(tuple(w))
        if Q is None:
            Q, w = levels(self.A, sizes=w)
        start = time.perf_counter()
        ok, mu_found, S = try_structure(self.A, Q, w, self.eps, self.K, self.margin)
        self.log.append(
            {
                "mu": sorted(mu, reverse=True),
                "kind": kind,
                "success": ok,
                "seconds": time.perf_counter() - start,
            }
        )
        if ok and max(mu_found) > self.L:
            self.L, self.mu, self.S = max(mu_found), sorted(mu_found, reverse=True), S
        return ok

    def grow(self):
        """Bigger structures from the best one found, while this succeeds (§4.4)."""
        while self.mu is not None and self.L < self.U:
            for nu in bigger_structures(self.mu, self.U):
                if nu[0] > self.L and self.run(nu, "directed"):
                    break
            else:
                return

    def result(self):
        return LowerBoundResult(self.L, self.U, self.mu, self.S, self.log)


def lower_bound(A, U_A=None, hint=None, eps=EPS_MAX, K=None, margin=0.0):
    """
    Search for the largest certified block L_A.

    Without a hint (§4.4): candidate structures from the largest block down,
    skipping blocks <= the current L_A and stopping when L_A = U_A; then
    bigger structures built from the best certificate.

    With a hint m_hat (§6.1, clipped to [1, U_A]): target sizes are tried in
    the order m_hat, m_hat - 1, ..., 1, then m_hat + 1, ..., U_A. For each
    size, the candidate structures with that largest block are tried; if
    there is none, one structure is built from the candidate with the closest
    largest block (``with_largest_block``). At the first success (size k), the
    candidates with largest block k + 1 are tried once, then the bigger
    structures as without a hint. The hint changes only the order of the
    tries, never the checks: every result is certified.

    Structures with a largest block > U_A are never tried (§3.1: they cannot
    succeed).

    Parameters:
        A: np.ndarray (d, d), float64.
        U_A: upper bound, computed with ``upper_bound_from_A`` if None.
        hint: int or None.
        margin: extra margin of the check (LABEL_MARGIN for training labels).

    Returns:
        LowerBoundResult.
    """
    d = A.shape[0]
    K = default_K(d) if K is None else K
    U_A = upper_bound_from_A(A, eps, K) if U_A is None else U_A
    search = _Search(A, eps, K, U_A, margin)
    candidates = [c for c in candidate_structures(A, K) if c[0][0] <= U_A]

    if hint is None:
        for mu, Q, w in candidates:
            if mu[0] <= search.L:
                continue
            search.run(mu, "greedy", Q, w)
            if search.L == U_A:
                return search.result()
        search.grow()
        return search.result()

    hint = int(min(max(hint, 1), U_A))
    targets = list(range(hint, 0, -1)) + list(range(hint + 1, U_A + 1))
    for k in targets:
        if _try_size(search, candidates, k):
            break
    if 0 < search.L < U_A:
        _try_size(search, candidates, search.L + 1, build=False)
    search.grow()
    return search.result()


def search_record(args):
    """
    Certified bounds of one generated matrix, as used for the labels
    (``jordan.generate_dataset``). Top-level function so that it can run in
    worker processes.

    Parameters:
        args: (A, m_gen, U, search): the matrix, the generator's block and
            upper bound, and whether to run the search. Without the search
            (used where m_gen = U, i.e. the answer is already known) L_A is
            set to m_gen, which the generator's own certificate proves.

    Returns:
        dict with L_A, U_A, mu (block sizes of the best certificate, list),
        n_tries, tries_to_final (tries until the first success at the final
        L_A), seconds (U_A and the search), searched (bool).
    """
    A, m_gen, U, search = args
    start = time.perf_counter()
    U_A = upper_bound_from_A(A)
    if not search:
        return {
            "L_A": int(m_gen),
            "U_A": U_A,
            "mu": [],
            "n_tries": 0,
            "tries_to_final": 0,
            "seconds": time.perf_counter() - start,
            "searched": False,
        }
    res = lower_bound(A, U_A=U_A, margin=LABEL_MARGIN)
    to_final = next(
        (i + 1 for i, t in enumerate(res.log) if t["success"] and t["mu"][0] == res.L),
        len(res.log),
    )
    return {
        "L_A": res.L,
        "U_A": U_A,
        "mu": res.mu or [],
        "n_tries": len(res.log),
        "tries_to_final": to_final,
        "seconds": time.perf_counter() - start,
        "searched": True,
    }


def _try_size(search, candidates, k, build=True):
    """Try the candidates whose largest block is k; if there is none and
    ``build``, one structure built from the closest candidate. Returns True on
    success."""
    if k <= search.L:
        return False
    same = [c for c in candidates if c[0][0] == k]
    for mu, Q, w in same:
        if search.run(mu, "greedy", Q, w):
            return True
    if same or not build or not candidates:
        return False
    closest = min(candidates, key=lambda c: (abs(c[0][0] - k), -c[0][0]))[0]
    mu = with_largest_block(closest, k)
    return mu is not None and search.run(mu, "built")
