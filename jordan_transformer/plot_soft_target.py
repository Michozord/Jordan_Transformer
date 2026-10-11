"""
Fig. 2: predicted distributions q_hat vs. soft targets q_{m_true, eps}
for d = 15, m_true = 6 and several eps.

Loads ``EXTENDED_CHECKPOINT`` and saves ``FIGURES_DIR/j8_target_eample.pdf``.

Run from the repository root:
    python -m jordan_transformer.plot_soft_target
"""

import os
import random

import matplotlib.pyplot as plt
import numpy as np
import torch

from plt_dict import matplotlib_update
from jordan_transformer.jordan import (
    EXTENDED_CHECKPOINT,
    FIGURES_DIR,
    PHASE1_DIMENSIONS,
    PHASE2_DIMENSIONS,
    generate_matrix,
    load_model,
    per_power_features,
    soft_target,
)

D = 15
MAX_BLOCK_SIZE = 6
EPSILONS = [0, 1e-4, 1e-2, 1e-1]

matplotlib_update()
torch.manual_seed(0)
np.random.seed(0)
random.seed(0)

model = load_model(EXTENDED_CHECKPOINT, PHASE1_DIMENSIONS + PHASE2_DIMENSIONS)

Xs = [generate_matrix(D, MAX_BLOCK_SIZE, eps)[0] for eps in EPSILONS]
# (B, D, D*D): flattened powers T^1, ..., T^D, as expected by the model
features = torch.tensor(
    np.array([per_power_features(X).reshape(D, D * D) for X in Xs]),
    dtype=torch.float32,
)

with torch.no_grad():
    probs = torch.softmax(model(D, features), dim=-1).numpy()

colors = plt.cm.viridis(np.linspace(0, 1, len(EPSILONS)))
for prob, eps, c in zip(probs, EPSILONS, colors):
    plt.plot(
        soft_target(MAX_BLOCK_SIZE, eps, D).numpy(),
        marker="x",
        linestyle="-",
        color=c,
        label=f"$\varepsilon$={eps}",
    )
    plt.plot(prob, marker="o", linestyle="--", color=c)

plt.legend()
plt.xticks(ticks=range(D), labels=range(1, D + 1))
plt.ylabel("Distribution")
plt.grid(True, linestyle=":", alpha=0.6)
plt.savefig(os.path.join(FIGURES_DIR, "j8_target_eample.pdf"))
plt.show()
