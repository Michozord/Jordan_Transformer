import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
import scipy
from jordanutils import setup_device
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from jordan_transformer.jordan import *

import json
import csv
import os
from plt_dict import matplotlib_update

matplotlib_update()
device = setup_device()

torch.manual_seed(0)
np.random.seed(0)
random.seed(0)


def _load_state(path):
    sd = torch.load(path, map_location="cpu")
    # handle common checkpoint wrappers
    if isinstance(sd, dict) and ("state_dict" in sd or "model_state_dict" in sd):
        sd = sd.get("state_dict", sd.get("model_state_dict"))
    return sd


def _is_transformer_key(k):
    kl = k.lower()
    tokens = (
        "transformer",
        "transf",
        "encoder",
        "attn",
        "self_attn",
        "multihead",
        "mha",
        "ffn",
        "feed_forward",
    )
    return any(t in kl for t in tokens)


p1 = "jordan_transformer/model_jordan.pth"
p2 = "jordan_transformer/model_jordan_modified.pth"

sd1 = _load_state(p1)
sd2 = _load_state(p2)

keys1 = set(sd1.keys())
keys2 = set(sd2.keys())

# collect transformer-related keys present in either checkpoint
t_keys = sorted(k for k in (keys1 | keys2) if _is_transformer_key(k))

if not t_keys:
    print("No transformer-related parameter names found in checkpoints.")
else:
    all_identical = True
    for k in t_keys:
        in1 = k in sd1
        in2 = k in sd2
        if not (in1 and in2):
            print(f"Mismatch presence: '{k}' only in", p1 if in1 else p2)
            all_identical = False
            continue

        a = sd1[k]
        b = sd2[k]
        if a.shape != b.shape:
            print(f"Shape differs for '{k}': {a.shape} vs {b.shape}")
            all_identical = False
            continue

        equal = torch.equal(a, b)
        max_abs = (a - b).abs().max().item() if a.numel() > 0 else 0.0
        mean_abs = (a - b).abs().mean().item() if a.numel() > 0 else 0.0
        status = "IDENTICAL" if equal else "DIFFER"
        print(f"{status}: {k} | max_abs={max_abs:.6e}, mean_abs={mean_abs:.6e}")
        if not equal:
            all_identical = False

max_block_size = 6
dtype = np.float32
d = 15

model = JordanNet(encode_dim=32).cpu()
pretrained_dimensions = [4, 6, 9, 12, 15, 28] + [35, 33, 25, 23, 19, 13, 7]
for dim in pretrained_dimensions:
    model.add_dimension(dim)

model.load_state_dict(
    torch.load(f"jordan_transformer/model_jordan_modified.pth", map_location="cpu")
)
model.cpu()
model.eval()

epsilons = [0, 1e-4, 1e-2, 1e-1]

Xs = [generate_matrix(d, max_block_size, mode="random", eps=eps)[0] for eps in epsilons]
X_batch = torch.tensor(Xs, dtype=torch.float32)
features = [per_power_features(X) for X in Xs]
X_features = torch.tensor(features, dtype=torch.float32)

logits = model(d, X_features)
probs = torch.softmax(logits, dim=-1)
probs = probs.detach().cpu().numpy()

cmap = plt.cm.viridis
colors = cmap(np.linspace(0, 1, len(epsilons)))


for i, (prob, eps) in enumerate(zip(probs, epsilons)):
    c = colors[i]
    plt.plot(
        soft_target(torch.tensor([max_block_size]), eps=torch.tensor(eps), d=d)
        .cpu()
        .numpy(),
        marker="x",
        linestyle="-",
        color=c,
        label=f"$\\varepsilon$={eps}",
    )
    plt.plot(
        prob,
        # label=f"$\\varepsilon$={eps}",
        marker="o",
        linestyle="--",
        color=c,
    )

plt.legend()
plt.xticks(ticks=range(d), labels=range(1, d + 1))
# plt.xlim(6,16)
plt.ylabel("Distribution")
plt.grid(True, linestyle=":", alpha=0.6)
plt.savefig("latex/images/j8_target_eample.pdf")
plt.show()
