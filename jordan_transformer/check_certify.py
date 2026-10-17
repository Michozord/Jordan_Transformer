"""
Sanity checks of the certified algorithm (``certify.py``), checks 2-4 of
``plans/2026-10-17_certified_algorithm_and_hybrid.md`` §12:

2. matrices with a known exact answer m_*:
   - weak link: A = Q (J_m (+) 0 + t e_m e_{m+1}^T) Q^T, Q random orthogonal,
     m_* = m + 1 if K t >= 1 - eps, else m;
   - no noise: A = S_0 J S_0^{-1}; L_A = m_gen and
     U_A = min(d, min_{p <= P} (p + rank J^p));
3. no contradictions on generated matrices: L_A <= U and m_gen <= U_A;
4. certificates recomputed in 50-digit arithmetic (mpmath).

Prints a summary and raises AssertionError on a failed check.

Run from the repository root:
    python -m jordan_transformer.check_certify
"""

import random

import mpmath
import numpy as np

from jordan_transformer.certify import (
    default_K,
    jordan_matrix,
    lower_bound,
    max_power,
    upper_bound_from_A,
)
from jordan_transformer.jordan import (
    EPS_MAX,
    generate_matrix,
    label_bounds,
    sample_eps,
)

DIMENSIONS = [4, 8]
MATRICES_PER_CLASS = 8  # check 3
MP_DIGITS = 50  # check 4
MP_CERTIFICATES = 50  # per dimension, check 4


def check_weak_link(rng):
    """Check 2a: weak-link family with known m_*."""
    cases = 0
    for d, m in [(8, 3), (15, 4), (15, 9)]:
        K = default_K(d)
        t_star = (1 - EPS_MAX) / K
        for ratio in [0.5, 0.9, 0.99, 1.01, 1.1, 2.0, 10.0, 100.0]:
            B = np.diag(np.r_[np.ones(m - 1), 0.0, np.zeros(d - m - 1)], k=1)
            B[m - 1, m] = ratio * t_star
            Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
            A = Q @ B @ Q.T
            truth = m + 1 if ratio >= 1 else m
            res = lower_bound(A)
            assert res.L == res.U == truth, (d, m, ratio, res.L, res.U, truth)
            cases += 1
    print(f"check 2a (weak link): {cases}/{cases} cases exact")


def check_no_noise():
    """Check 2b: noise-free matrices, L_A = m_gen and U_A by the rank formula."""
    n = 0
    for d in DIMENSIONS:
        for m in range(1, d + 1):
            A, _, _, _, _, J = generate_matrix(d, m, 0.0)
            P = max_power(d)
            ranks = [
                np.linalg.matrix_rank(np.linalg.matrix_power(J, p))
                for p in range(1, P + 1)
            ]
            u_formula = min(d, min(p + r for p, r in zip(range(1, P + 1), ranks)))
            U_A = upper_bound_from_A(A)
            res = lower_bound(A, U_A=U_A)
            assert U_A == u_formula, (d, m, U_A, u_formula)
            assert res.L == m, (d, m, res.L)
            n += 1
    print(
        f"check 2b (no noise): {n}/{n} matrices with L_A = m_gen and U_A as predicted"
    )


def check_generated():
    """Check 3: no contradictions on generated matrices. Returns certificates."""
    certificates = []
    for d in DIMENSIONS:
        rows = []
        for m in range(1, d + 1):
            for _ in range(MATRICES_PER_CLASS):
                eps = sample_eps((1e-8, EPS_MAX), 0.1)
                A, _, _, S, N, J = generate_matrix(d, m, eps)
                L, U = label_bounds(S, N, J, m, d)
                res = lower_bound(A)
                assert res.L <= U, (d, m, eps, res.L, U)
                assert m <= res.U, (d, m, eps, res.U)
                rows.append((L, U, res.L, res.U))
                if res.S is not None:
                    certificates.append((A, res.S, res.mu))
        L, U, LA, UA = np.array(rows).T
        print(
            f"check 3 (d={d}, {len(rows)} matrices): no contradictions; "
            f"U_A = U {np.mean(UA == U):.3f}, L_A >= m_gen {np.mean(LA >= L):.3f}, "
            f"L_A > m_gen {np.mean(LA > L):.3f}, decided L_A = U_A {np.mean(LA == UA):.3f}"
        )
    return certificates


def check_high_precision(certificates):
    """Check 4: recompute kappa(S) and ||S^{-1} A S - J|| with MP_DIGITS digits."""
    mpmath.mp.dps = MP_DIGITS
    by_dim = {}
    for A, S, mu in certificates:
        by_dim.setdefault(A.shape[0], []).append((A, S, mu))
    for d, items in by_dim.items():
        K = default_K(d)
        worst_r, worst_k = 0.0, 0.0
        for A, S, mu in items[:MP_CERTIFICATES]:
            Sm = mpmath.matrix(S.tolist())
            M = mpmath.inverse(Sm) * mpmath.matrix(A.tolist()) * Sm - mpmath.matrix(
                jordan_matrix(mu).tolist()
            )
            r = float(max(mpmath.svd_r(M, compute_uv=False)))
            sv = mpmath.svd_r(Sm, compute_uv=False)
            k = float(max(sv) / min(sv))
            assert r <= EPS_MAX and k <= K, (d, mu, r, k)
            worst_r, worst_k = max(worst_r, r), max(worst_k, k / K)
        n = min(len(items), MP_CERTIFICATES)
        print(
            f"check 4 (d={d}): {n}/{n} certificates valid in {MP_DIGITS} digits; "
            f"max residual {worst_r:.3g} (eps={EPS_MAX}), max kappa/K {worst_k:.3f}"
        )


if __name__ == "__main__":
    np.random.seed(0)
    random.seed(0)
    check_weak_link(np.random.default_rng(0))
    check_no_noise()
    check_high_precision(check_generated())
    print("All checks passed.")
