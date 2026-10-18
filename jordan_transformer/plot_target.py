"""
Fig. 2: predicted distributions q_hat vs. interval targets q on the certified
interval [L, U] (plan 2026-10-12_certified_interval_targets, §5) for d = 15,
generator label m = 6 and several eps.

Loads ``EXTENDED_CHECKPOINT`` and saves ``FIGURES_DIR/j8_target_eample.pdf``.

Run from the repository root:
    python -m jordan_transformer.plot_target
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
    interval_target,
    label_bounds,
    lower_label,
    load_model,
    network_input,
    power_features,
)

D = 15
MAX_BLOCK_SIZE = 6
EPSILONS = [0, 1e-4, 1e-2, 1e-1]

matplotlib_update()
torch.manual_seed(0)
np.random.seed(0)
random.seed(0)

model = load_model(EXTENDED_CHECKPOINT, PHASE1_DIMENSIONS + PHASE2_DIMENSIONS)

Xs, targets = [], []
for eps in EPSILONS:
    # Resample until the witness check of label_bounds passes (it can only
    # fail for eps within rounding of EPS_MAX).
    bounds = None
    while bounds is None:
        A, _, _, S, N, J = generate_matrix(D, MAX_BLOCK_SIZE, eps)
        bounds = label_bounds(S, N, J, MAX_BLOCK_SIZE, D)
    Xs.append(A)
    L, U = lower_label(A, bounds[0]), bounds[1]
    targets.append(interval_target(L, U, D).numpy())

# (B, D, D*D): flattened powers X^1, ..., X^D of the base matrices, as
# expected by the model
features = power_features(
    torch.as_tensor(np.array([network_input(X) for X in Xs]), dtype=torch.float64)
)

with torch.no_grad():
    probs = torch.softmax(model(D, features), dim=-1).numpy()

colors = plt.cm.viridis(np.linspace(0, 1, len(EPSILONS)))
for prob, target, eps, c in zip(probs, targets, EPSILONS, colors):
    plt.plot(
        target,
        marker="x",
        linestyle="-",
        color=c,
        label=f"$\\varepsilon$={eps}",
    )
    plt.plot(prob, marker="o", linestyle="--", color=c)

plt.legend()
plt.xticks(ticks=range(D), labels=range(1, D + 1))
plt.ylabel("Distribution")
plt.grid(True, linestyle=":", alpha=0.6)
plt.savefig(os.path.join(FIGURES_DIR, "j8_target_eample.pdf"))
plt.show()
