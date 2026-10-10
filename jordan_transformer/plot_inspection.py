"""
Fig. 5: inspection of the model for d = 15.

For every largest block size m_true and two perturbation magnitudes, averages
over ``NUM_SAMPLES`` matrices
  (a)-(b) the norms ||y_k|| of the encoder outputs (before the LayerNorm),
  (c)-(d) the importance of every token, computed from the attention weights
          by attention rollout (see ``attention_rollout``).

Loads ``EXTENDED_CHECKPOINT`` and saves ``FIGURES_DIR/j8_attention.pdf``.

Run from the repository root:
    python -m jordan_transformer.plot_inspection
"""

import os
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import AsinhNorm

from plt_dict import matplotlib_update
from jordan_transformer.jordan import (
    EXTENDED_CHECKPOINT,
    FIGURES_DIR,
    PHASE1_DIMENSIONS,
    PHASE2_DIMENSIONS,
    get_superdiagonal,
    load_model,
    per_power_features,
)

D = 15
NUM_SAMPLES = 100
EPSILONS = [1e-4, 1e-2]


def attention_rollout(all_attentions):
    """
    Attention rollout over the two Transformer layers:
        R = (W_2 + I)/2 @ (W_1 + I)/2,
    where W_l (B, L, L) are the head-averaged attention matrices of layer l
    and I accounts for the residual connections.
    """
    eye = torch.eye(all_attentions[0].shape[-1])
    A1 = (all_attentions[0] + eye) / 2
    A2 = (all_attentions[1] + eye) / 2
    return torch.bmm(A2, A1)


matplotlib_update()
torch.manual_seed(123)
np.random.seed(123)
random.seed(123)

model = load_model(EXTENDED_CHECKPOINT, PHASE1_DIMENSIONS + PHASE2_DIMENSIONS)

plot_data = {}
for eps in EPSILONS:
    enc_rows = []
    att_rows = []

    for max_block_size in range(1, D + 1):
        batch_features = []
        for _ in range(NUM_SAMPLES):
            J = np.diag(get_superdiagonal(max_block_size, D), k=1)
            S = np.random.randn(D, D)
            E = np.random.randn(D, D) / np.sqrt(D)
            E /= np.linalg.norm(E, ord=2)
            J = J + eps * E
            rad = np.max(np.abs(np.linalg.eigvals(J)))
            if rad > 1:
                J /= rad
            A = np.linalg.inv(S) @ (J + eps * E) @ S
            batch_features.append(per_power_features(A).reshape(D, D * D))

        features = torch.tensor(np.array(batch_features), dtype=torch.float32)
        with torch.no_grad():
            _, att_weights, enc_outputs = model(D, features, return_attention=True)

        # Norms ||y_k||, averaged over samples: (D,)
        enc_rows.append(torch.norm(enc_outputs, p=2, dim=2).mean(dim=0).numpy())

        # Token importance: mean over query positions of the rollout,
        # averaged over samples: (D,)
        importance = attention_rollout(att_weights).mean(dim=1)
        att_rows.append(importance.mean(dim=0).numpy())

    plot_data[eps] = {"encoder": np.stack(enc_rows), "attention": np.stack(att_rows)}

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
        f"$\epsilon = {eps:g}$",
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
    ax.set_ylabel(r"$m_{\mathrm{true}}$")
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

plt.savefig(os.path.join(FIGURES_DIR, "j8_attention.pdf"))
plt.show()
