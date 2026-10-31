"""
Correctness checks of ``baselines.py`` and of the labels of
``jordan.generate_dataset`` (plan
``plans/2026-10-24_baselines_and_final_experiments.md``, §6, items 1-6):

1. rank baseline on exact nilpotent matrices Q J_lambda Q^T (Q orthogonal) and
   S_0 J_lambda S_0^{-1} (generator similarity): m_R = lambda_1;
2. staircase on the same matrices: m_S = lambda_1 and the level sizes are the
   Weyr characteristic (conjugate partition of lambda);
3. m_R is non-increasing in tau on generated noisy matrices;
4. agreement with the prototypes of the baseline research (only if
   ``plans/2026-10-14_numerical_baseline_prototypes`` exists locally);
5. invariance of both baselines under zero padding A -> A (+) 0;
6. labels: lower label = m_gen, L <= U, targets sum to 1 on [L, U], and
   ``certify`` is not imported by the data generation;
7. quantile decision rule of the network (plan §8.4): a hand-computed
   example, monotonicity in alpha and a NumPy reference.

Run from the repository root (about a minute):
    python -m jordan_transformer.check_baselines
"""

import os
import random
import sys

import numpy as np
import scipy.stats

from jordan_transformer.baselines import (
    TAU_GRID,
    power_norms,
    rank_baseline,
    staircase_levels,
    staircase_sizes,
)
from jordan_transformer.jordan import (
    ALPHA_GRID,
    TRAIN_NOISE,
    quantile_prediction,
    generate_dataset,
    generate_matrices,
    sample_similarity,
)

PROTOTYPES = os.path.join("plans", "2026-10-14_numerical_baseline_prototypes")
TAU_EXACT = 1e-6  # between rounding level and the unit singular values of J^p


def partitions(n, largest=None):
    """All partitions of n as non-increasing tuples."""
    largest = n if largest is None else largest
    if n == 0:
        yield ()
        return
    for first in range(min(n, largest), 0, -1):
        for rest in partitions(n - first, first):
            yield (first, *rest)


def jordan_matrix(blocks):
    """Nilpotent Jordan matrix with the given block sizes (ones above the
    diagonal inside each block)."""
    d = sum(blocks)
    superdiag = np.concatenate([[1.0] * (b - 1) + [0.0] for b in blocks])[: d - 1]
    return np.diag(superdiag, k=1)


def conjugate(blocks):
    """Conjugate partition: w_i = #{blocks >= i} (Weyr characteristic)."""
    return [sum(b >= i for b in blocks) for i in range(1, max(blocks) + 1)]


def exact_cases(rng):
    """(lambda, A) pairs: all partitions of 6 and 20 random partitions each of
    15 and 35, with an orthogonal and a generator similarity."""
    cases = [tuple(p) for p in partitions(6)]
    for d in (15, 35):
        for _ in range(20):
            sizes = []
            while sum(sizes) < d:
                sizes.append(int(rng.integers(1, d - sum(sizes) + 1)))
            cases.append(tuple(sorted(sizes, reverse=True)))
    out = []
    for blocks in cases:
        d = sum(blocks)
        J = jordan_matrix(blocks)
        Q = scipy.stats.ortho_group.rvs(d, random_state=rng) if d > 1 else np.eye(1)
        S = sample_similarity(d)
        out.append((blocks, Q @ J @ Q.T))
        out.append((blocks, S @ J @ np.linalg.inv(S)))
    return out


def check_exact(cases):
    """Checks 1 and 2."""
    A = [a for _, a in cases]
    bad_rank = bad_stair = bad_weyr = 0
    for blocks, a in cases:
        m_r = rank_baseline(power_norms(a[None]), TAU_EXACT)[0]
        sizes = staircase_sizes(a, TAU_EXACT)
        bad_rank += m_r != blocks[0]
        bad_stair += len(sizes) != blocks[0]
        bad_weyr += sizes != conjugate(blocks)
    n = len(A)
    print(f"check 1 (rank, exact): {n - bad_rank}/{n} with m_R = lambda_1")
    print(
        f"check 2 (staircase, exact): {n - bad_stair}/{n} with m_S = lambda_1, "
        f"{n - bad_weyr}/{n} with levels = Weyr characteristic"
    )
    return bad_rank == 0 and bad_stair == 0 and bad_weyr == 0


def noisy_matrices(d, per_class):
    return generate_matrices(d, per_class, *TRAIN_NOISE, verbose=False)


def check_monotone():
    """Check 3."""
    ok = True
    for d in (6, 15):
        data = noisy_matrices(d, 1000 // d + 1)
        m = rank_baseline(power_norms(data["A"]), TAU_GRID)  # (N, G)
        bad = np.sum(np.any(np.diff(m, axis=1) > 0, axis=1))
        print(f"check 3 (rank monotone in tau), d={d}: {len(m) - bad}/{len(m)} rows")
        ok &= bad == 0
    return ok


def check_prototypes():
    """Check 4 (skipped if the prototypes are not available)."""
    if not os.path.isdir(PROTOTYPES):
        print("check 4 skipped: prototypes not found")
        return True
    sys.path.insert(0, PROTOTYPES)
    from heuristics import power_svals, rank_index_abs, staircase_levels as proto_stair

    data = noisy_matrices(8, 63)  # 504 matrices
    taus = [1e-8, 1e-3, 1e-1]
    norms = power_norms(data["A"])
    same_rank = same_stair = n = 0
    for i, A in enumerate(data["A"]):
        svals = power_svals(A)
        for tau in taus:
            same_rank += rank_baseline(norms[i : i + 1], tau)[0] == rank_index_abs(
                svals, tau
            )
            same_stair += staircase_levels(A, tau) == proto_stair(A, tau)
            n += 1
    print(
        f"check 4 (prototypes): rank {same_rank}/{n}, staircase {same_stair}/{n} equal"
    )
    return same_rank == n and same_stair >= 0.999 * n


def check_padding():
    """Check 5 (plan §3.2-§3.3): the rank rule is padding-invariant where it
    finds some p <= d with sigma_1(A^p) <= tau (the others are counted); the
    staircase gains exactly one level iff sigma_d(A) > tau."""
    data = noisy_matrices(10, 20)  # 200 matrices
    tau = 1e-3
    bad_rank = bad_stair = not_found = forced = 0
    for A in data["A"]:
        P = np.zeros((13, 13))
        P[:10, :10] = A
        norms = power_norms(A[None])
        if np.any(norms <= tau):
            bad_rank += (
                rank_baseline(norms, tau)[0]
                != rank_baseline(power_norms(P[None]), tau)[0]
            )
        else:
            not_found += 1
        first_forced = np.linalg.svd(A, compute_uv=False)[-1] > tau
        forced += first_forced
        bad_stair += staircase_levels(P, tau) != staircase_levels(A, tau) + first_forced
    n = len(data["A"])
    print(
        f"check 5 (padding): staircase {bad_stair}/{n} violate the rule "
        f"({forced} with a forced first level); rank {bad_rank}/{n - not_found} "
        f"differ ({not_found} without p <= d, not compared)"
    )
    return bad_rank == 0 and bad_stair == 0


def check_labels():
    """Check 6."""
    data = generate_dataset(9, 30)
    L, U = data["labels"].numpy() + 1, data["upper"].numpy() + 1
    q = data["targets"].numpy()
    i = np.arange(1, 10)[None, :]
    ok = (
        np.array_equal(L, data["m_gen"])
        and np.all(L <= U)
        and np.allclose(q.sum(axis=1), 1)
        and np.all((q > 0) == ((i >= L[:, None]) & (i <= U[:, None])))
        and "jordan_transformer.certify" not in sys.modules
    )
    print(f"check 6 (labels [m_gen, U], certify not imported): {ok}")
    return ok


def check_quantile(rng):
    """Check 7 (plan §8.4): m_alpha = min{k : F_hat_k >= alpha}."""
    import torch

    # q_hat = (0.1, 0.3, 0.6): F_hat = (0.1, 0.4, 1.0). Levels away from the
    # values of F_hat, which softmax reproduces only up to rounding.
    logits = torch.log(torch.tensor([[0.1, 0.3, 0.6]]))
    alphas = (0.05, 0.15, 0.39, 0.41, 0.99)
    hand = [int(quantile_prediction(logits, a)[0]) for a in alphas]
    ok_hand = hand == [1, 2, 2, 3, 3]
    logits = torch.tensor(rng.standard_normal((500, 12)) * 3)
    m = quantile_prediction(logits, ALPHA_GRID)  # (500, G)
    ok_mono = np.all(np.diff(m, axis=1) >= 0)
    F = np.cumsum(torch.softmax(logits.double(), dim=-1).numpy(), axis=1)
    ref = np.stack([np.argmax(F >= a, axis=1) + 1 for a in ALPHA_GRID], axis=1)
    ok_ref = np.array_equal(m, ref)
    print(
        f"check 7 (quantile rule): hand example {hand} {ok_hand}, "
        f"monotone {ok_mono}, NumPy reference {ok_ref}"
    )
    return ok_hand and ok_mono and ok_ref


if __name__ == "__main__":
    np.random.seed(0)
    random.seed(0)
    rng = np.random.default_rng(0)
    results = [
        check_exact(exact_cases(rng)),
        check_monotone(),
        check_labels(),
        check_prototypes(),
        check_padding(),
        check_quantile(rng),
    ]
    print("ALL CHECKS PASSED" if all(results) else "SOME CHECKS FAILED")
