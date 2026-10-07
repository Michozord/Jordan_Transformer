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


def run_test_oplus(
    model,
    d2,
    d1,
    matrices_per_class=10_000,
    mode="random",
    eps_range=(1e-8, 0.1),
    no_eps_rate=0.1,
):
    model.eval()

    chunk_size = 1000

    predicted_classes = []
    true_classes = []
    kl_losses = []
    E_norms_all = []
    rads_all = []
    S_conds_all = []

    # iterate over chunks
    for start in range(0, matrices_per_class, chunk_size):
        print(f"Testing: {d2=}, {start=}")
        current_size = min(chunk_size, matrices_per_class - start)

        labels, features, dists, E_norms, S_conds, rads = generate_test_datasets(
            matrices_per_class=current_size,
            d=(d2, d1),
            mode=mode,
            eps_range=eps_range,
            no_eps_rate=no_eps_rate,
            device="cpu",
            normalize=True,
        )

        loader = DataLoader(
            TensorDataset(features, labels, dists), batch_size=64, shuffle=False
        )

        true_classes.extend(labels.cpu().tolist())
        E_norms_all.extend([float(x.item()) for x in E_norms])
        rads_all.extend([float(x.item()) for x in rads])
        S_conds_all.extend([float(x.item()) for x in S_conds])

        for batch_features, batch_labels, batch_dists in loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)
            batch_dists = batch_dists.to(device)

            logits = model(d1, batch_features)
            loss = kl_loss(logits, batch_dists, reduction="none").sum(dim=-1)

            preds = torch.argmax(logits, dim=-1)
            predicted_classes.extend(preds.cpu().tolist())
            kl_losses.extend(loss.detach().cpu().tolist())

    return (
        true_classes,
        predicted_classes,
        kl_losses,
        E_norms_all,
        S_conds_all,
        rads_all,
    )


def test_jordan_net_oplus(model, d2, d1, matrices_per_class=10_000, filename=None):
    if filename is None:
        filename = f"jordan_transformer/jordan_results/results_{d2}.csv"

    # ensure directory exists
    os.makedirs(os.path.dirname(filename), exist_ok=True)

    true_classes, predicted_classes, kl_losses, E_norms, S_conds, rads = run_test_oplus(
        model=model, d2=d2, d1=d1, matrices_per_class=matrices_per_class
    )

    # basic sanity check (optional but helpful)
    n = len(true_classes)
    assert all(
        len(lst) == n for lst in [predicted_classes, kl_losses, E_norms, S_conds, rads]
    ), "All result lists must have the same length"

    with open(filename, mode="w", newline="") as f:
        writer = csv.writer(f)

        # header
        writer.writerow(
            ["true_class", "pred_class", "kl_loss", "E_norm", "S_cond", "rad"]
        )

        # rows
        for row in zip(
            true_classes, predicted_classes, kl_losses, E_norms, S_conds, rads
        ):
            writer.writerow(row)

    return filename


model = JordanNet(encode_dim=32).cpu()
pretrained_dimensions = [4, 6, 9, 12, 15, 28]
for d in pretrained_dimensions:
    model.add_dimension(d)

new_dimensions = [35, 33, 25, 23, 19, 13, 7]

for d in new_dimensions:
    model.add_dimension(d)


model.load_state_dict(
    torch.load(f"jordan_transformer/model_jordan_modified.pth", map_location="cpu")
)
model.to(device)
np.random.seed(123)
random.seed(123)
torch.manual_seed(123)
tested_dimensions = [(29, 33), (27, 28), (16, 19)]
for d2, d1 in tested_dimensions:
    test_jordan_net_oplus(model, d2, d1, matrices_per_class=10_000)
