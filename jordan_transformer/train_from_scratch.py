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
model = JordanNet(encode_dim=32)

training_dimensions = [4, 6, 9, 12, 15, 28]
for d in training_dimensions:
    model.add_dimension(d)

training_dataset = generate_training_datasets(
    matrices_per_class=2000, dimensions=training_dimensions, normalize=True
)

model = train_jordan_net(
    model,
    training_dataset,
    num_epochs=40,
    batch_size=64,
    lr=5e-4,
    device=device,
    train_transformer=True,
    patience=8,
)
