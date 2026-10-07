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
np.random.seed(345)
random.seed(345)
torch.manual_seed(345)
model = JordanNet(encode_dim=32).cpu()
pretrained_dimensions = [4, 6, 9, 12, 15, 28]
for d in pretrained_dimensions:
    model.add_dimension(d)

model.load_state_dict(torch.load(f"sandbox/model_jordan.pth", map_location="cpu"))
model.to(device)

new_dimensions = [35, 33, 25, 23, 19, 13, 7]

for d in new_dimensions:
    model.add_dimension(d)
    training_dataset = generate_training_datasets(
        matrices_per_class=1200, dimensions=[d], normalize=True
    )
    model = train_jordan_net(
        model,
        training_dataset,
        num_epochs=40,
        batch_size=64,
        patience=8,
        lr=4e-4,
        device=device,
        train_transformer=False,
        history_filename=f"jordan_transformer/history_jordan_{d}.csv",
    )
model = JordanNet(encode_dim=32).cpu()
pretrained_dimensions = [4, 6, 9, 12, 15, 28]
for d in pretrained_dimensions:
    model.add_dimension(d)

new_dimensions = [35, 33, 25, 23, 19, 13, 7]

for d in new_dimensions:
    model.add_dimension(d)


model.load_state_dict(
    torch.load(f"sandbox/model_jordan_modified.pth", map_location="cpu")
)
model.to(device)
np.random.seed(123)
random.seed(123)
torch.manual_seed(123)
for d in new_dimensions:
    test_jordan_net(model, d, matrices_per_class=10_000)
