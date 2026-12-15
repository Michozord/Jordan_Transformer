"""
Four 19 x 19 matrices near a nilpotent matrix, shown in asinh grayscale
(plan 2026-12-08_figure1_random_matrices). This was Fig. 1 of earlier
versions of the paper; it is not in the current version of the NLAA
article (PDF of 2026-12-15), whose Fig. 1 is the model scheme.

Each panel is A = W (J + eps E) W^{-1} with a nilpotent Jordan matrix J whose
largest block has size 4, 8, 4, 1 for (a)-(d), ||E||_2 = 1, eps = 1e-5 and a
Gaussian Jordan basis W (the same W for (a), (b) and another one for (c), (d)).
For every panel the script prints eps, kappa(W) and the bounds
m_L <= m_* <= m_U of Theorems 3.1(i) and 3.2(i) (``jordan.label_bounds``), and,
with ``--runs``, the quantile prediction m_hat of every given training seed.

The random matrices are drawn as in the original notebook
(``sandbox/matrices_as_images.ipynb``), so the panels look as in earlier
versions of the paper; only the perturbation is smaller and normalised.

Saves ``FIGURES_DIR/random_matrices.pdf``. Run from the repository root:
    JORDAN_POWERS=double python -m jordan_transformer.plot_random_matrices \\
        --runs runs/final2/final_548965/seed0 ... runs/final2/final_548965/seed4
"""

import argparse
import os

import matplotlib.colors as colors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from jordanutils import get_device
from plt_dict import matplotlib_update
from jordan_transformer.jordan import (
    FIGURES_DIR,
    KAPPA_FACTOR,
    label_bounds,
    load_model,
    network_input,
    power_storage,
    predict_logits,
    quantile_prediction,
)

D = 19
SEED = 4567
EPS = 1e-5
# Superdiagonals of J for the panels (a)-(d) and whether they use the first
# (0) or the second (1) random basis; largest blocks 4, 8, 4, 1.
PANELS = [
    ([0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1], 0),
    ([0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1], 0),
    ([0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0], 1),
    ([0] * (D - 1), 1),
]


def largest_block(superdiag):
    """Size of the largest Jordan block: longest run of ones plus one."""
    best = run = 0
    for x in superdiag:
        run = run + 1 if x else 0
        best = max(best, run)
    return best + 1


def build_matrices(eps=EPS):
    """
    The four matrices of Fig. 1.

    Draws S, E0, S2 (i.i.d. N(0, 1), D x D) in this order after seeding
    ``np.random`` with ``SEED``, sets E = E0 / ||E0||_2 and, for each panel,
    A = S_x^{-1} (J + eps E) S_x, i.e. A = W N W^{-1} with W = S_x^{-1} and
    N = J + eps E, so that (W, J) is the witness of Theorem 3.1(i).

    Returns:
        list of dicts with "A", "W", "N", "J" (np.ndarray (D, D), float64)
        and "m_gen" (largest block of J).
    """
    np.random.seed(SEED)
    bases = [np.random.randn(D, D)]
    E = np.random.randn(D, D)
    bases.append(np.random.randn(D, D))
    E /= np.linalg.norm(E, 2)

    panels = []
    for superdiag, b in PANELS:
        S = bases[b]
        J = np.diag(np.array(superdiag, dtype=float), k=1)
        N = J + eps * E
        W = np.linalg.inv(S)
        panels.append(
            {"A": W @ N @ S, "W": W, "N": N, "J": J, "m_gen": largest_block(superdiag)}
        )
    return panels


def predictions(panels, runs, device):
    """Quantile predictions m_hat (1-based) of each seed directory in ``runs``,
    with the alpha* of dimension D of that seed. Returns np.ndarray (seeds, 4)."""
    X = power_storage(np.stack([network_input(p["A"]) for p in panels]), device)
    out = []
    for run in runs:
        model = load_model(
            os.path.join(run, "checkpoints", "model_jordan_modified.pth"),
            device=device,
        )
        alpha = float(
            pd.read_csv(os.path.join(run, "results", f"alpha_d{D}.csv"))["alpha"].iloc[
                0
            ]
        )
        out.append(quantile_prediction(predict_logits(model, D, X, device), alpha))
    return np.array(out)


def plot(panels, path):
    """Asinh grayscale images with a shared, symmetric colour scale."""
    matrices = [p["A"] for p in panels]
    vmax = max(np.max(np.abs(m)) for m in matrices)
    norm = colors.AsinhNorm(linear_width=1.0, vmin=-vmax, vmax=vmax)

    matplotlib_update()
    fig, axes = plt.subplots(2, 2)
    axes = axes.flatten()
    for ax, mat, letter in zip(axes, matrices, "abcd"):
        im = ax.matshow(mat, cmap="binary", norm=norm)
        ax.set_title(f"({letter})")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("black")
    fig.colorbar(
        im,
        ax=axes,
        orientation="vertical",
        extend="both",
        aspect=30,
        ticks=[10, 1, 0, -1, -10],
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description="Matrices as images.")
    parser.add_argument("--runs", nargs="*", default=[], help="seed dirs")
    parser.add_argument("--figures", default=FIGURES_DIR)
    args = parser.parse_args()

    panels = build_matrices()
    preds = predictions(panels, args.runs, get_device()) if args.runs else None
    for i, (p, letter) in enumerate(zip(panels, "abcd")):
        # m_L = m_gen by the witness (W, J); m_U by Theorem 3.2(i) with
        # kappa_max = 200 D. label_bounds returns None if the witness fails.
        bounds = label_bounds(p["W"], p["N"], p["J"], p["m_gen"], D)
        if bounds is None:
            raise RuntimeError(f"({letter}): (W, J) is not a witness.")
        line = (
            f"({letter}) eps = {np.linalg.norm(p['N'] - p['J'], 2):.2e}, "
            f"kappa(W) = {np.linalg.cond(p['W']):.1f} (max {KAPPA_FACTOR * D}), "
            f"[m_L, m_U] = [{bounds[0]}, {bounds[1]}]"
        )
        if preds is not None:
            line += f", m_hat per seed = {preds[:, i].tolist()}"
        print(line)
    plot(panels, os.path.join(args.figures, "random_matrices.pdf"))


if __name__ == "__main__":
    main()
