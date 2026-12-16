"""
Fig. 4 (Sec. 6): inspection of the model for d = 15.

For every generator block size m_gen and two perturbation magnitudes eps,
averages over ``NUM_SAMPLES`` matrices of the form (4.1) (generated as the
test sets, with fixed eps)
  (a)-(b) the norms ||y_k|| of the encoder outputs (before the LayerNorm),
  (c)-(d) the importance of every token y_k: the average attention weight it
          receives (see ``token_importance``).

Loads ``--checkpoint`` (default ``EXTENDED_CHECKPOINT``) and saves
``j8_attention.pdf`` to ``--figures`` (default ``FIGURES_DIR``). The powers
are always computed in float64 and rounded to float32, as in the final runs
(``JORDAN_POWERS`` is not used here).

Run from the repository root:
    python -m jordan_transformer.plot_inspection --checkpoint path/to/model.pth
"""

import argparse
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import AsinhNorm

from plt_dict import matplotlib_update
from jordan_transformer.jordan import (
    EPS_MAX,
    EXTENDED_CHECKPOINT,
    FIGURES_DIR,
    generate_dataset,
    load_model,
    power_features,
)

D = 15
NUM_SAMPLES = 100
# eps = 0.1 = EPS_MAX itself fails the witness check of ``label_bounds`` for
# every matrix (||N - J|| is 0.1 only up to rounding, plus the allowance), so
# the largest value is taken a relative 1e-6 below it.
EPS_TOP = EPS_MAX * (1 - 1e-6)
EPSILONS = [1e-3, EPS_TOP]
EPSILON_LABELS = {1e-3: r"$\varepsilon = 10^{-3}$", EPS_TOP: r"$\varepsilon = 0.1$"}


def token_importance(all_attentions):
    """
    Importance of every token k: the average attention weight it receives,
        I_k = 1 / (n_layers L) * sum_l sum_q W_l[q, k],
    where W_l (B, L, L) are the head-averaged attention matrices of layer l
    (rows = queries q, columns = keys k; every row sums to 1, so the I_k
    of a sample sum to 1). Returns (B, L).
    """
    return torch.stack(all_attentions).mean(dim=(0, 2))


def main():
    parser = argparse.ArgumentParser(description="Fig. 4: model inspection.")
    parser.add_argument("--checkpoint", default=EXTENDED_CHECKPOINT)
    parser.add_argument("--figures", default=FIGURES_DIR)
    args = parser.parse_args()

    matplotlib_update()
    torch.manual_seed(123)
    np.random.seed(123)
    random.seed(123)

    model = load_model(args.checkpoint)

    plot_data = {}
    for eps in EPSILONS:
        # Same distribution as the test sets with a fixed eps: A = S (J + eps E) S^-1
        # with kappa(S) < 200 d (Sec. 4.1).
        data = generate_dataset(D, NUM_SAMPLES, eps_range=(eps, eps), no_eps_rate=0)
        inputs = torch.as_tensor(data["inputs"], dtype=torch.float64)
        enc_rows = []
        att_rows = []

        for max_block_size in range(1, D + 1):
            # Grouped by the generator block m_L = m_gen (the lower label).
            features = power_features(inputs[data["m_gen"] == max_block_size])
            with torch.no_grad():
                _, att_weights, enc_outputs = model(D, features, return_attention=True)

            # Norms ||y_k||, averaged over samples: (D,)
            enc_rows.append(torch.norm(enc_outputs, p=2, dim=2).mean(dim=0).numpy())

            # Token importance, averaged over samples: (D,)
            att_rows.append(token_importance(att_weights).mean(dim=0).numpy())

        plot_data[eps] = {
            "encoder": np.stack(enc_rows),
            "attention": np.stack(att_rows),
        }

    # ===== PLOT =====
    fig, axes = plt.subplots(2, 2, constrained_layout=True)

    enc_all = [plot_data[eps]["encoder"] for eps in EPSILONS]
    att_all = [plot_data[eps]["attention"] for eps in EPSILONS]
    norm_enc = AsinhNorm(
        linear_width=0.1,
        vmin=min(x.min() for x in enc_all),
        vmax=max(x.max() for x in enc_all),
    )
    v_att_min = min(x.min() for x in att_all)
    v_att_max = max(x.max() for x in att_all)

    # Row 0 = embeddings, row 1 = attention; one column per eps
    for col, eps in enumerate(EPSILONS):
        im_enc = axes[0, col].imshow(
            plot_data[eps]["encoder"], aspect="equal", norm=norm_enc, cmap="viridis"
        )
        im_att = axes[1, col].imshow(
            plot_data[eps]["attention"],
            aspect="equal",
            vmin=v_att_min,
            vmax=v_att_max,
            cmap="viridis",
        )
        axes[0, col].annotate(
            EPSILON_LABELS[eps],
            xy=(0.5, 1.2),
            xycoords="axes fraction",
            ha="center",
            va="baseline",
            fontsize="large",
            fontweight="bold",
        )

    for ax, title in zip(axes.flat, ["(a)", "(b)", "(c)", "(d)"]):
        ax.set_title(title)
        ax.set_xlabel(r"$k$")
        # m_L = m_gen, the lower bound of Sec. 4.1 (notation of the paper).
        ax.set_ylabel(r"$m_L$")
        ax.set_xticks([])
        ax.set_yticks([])

    for row, label in enumerate(["Embeddings", "Attention weights"]):
        axes[row, 0].annotate(
            label,
            xy=(-0.6, 0.5),
            xycoords="axes fraction",
            rotation=90,
            ha="center",
            va="center",
            fontsize="large",
            fontweight="bold",
        )

    fig.colorbar(im_enc, ax=[axes[0, 0], axes[0, 1]], shrink=1)
    fig.colorbar(im_att, ax=[axes[1, 0], axes[1, 1]], shrink=1)

    os.makedirs(args.figures, exist_ok=True)
    plt.savefig(os.path.join(args.figures, "j8_attention.pdf"))


if __name__ == "__main__":
    main()
