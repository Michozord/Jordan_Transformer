"""
Hint networks (plan ``plans/2026-10-17_certified_algorithm_and_hybrid.md``
§8.2): the model of ``jordan.py`` trained on the certified labels of
``make_certified_labels.py``, with one of the two lower labels
    --labels gen:  L = m_gen                 (label set G),
    --labels rep:  L = max(m_gen, L_A)       (label set R),
and the generator's U as the upper label (uniform target on [L, U], EMD loss).

After training, the hint m_hat = argmax of the predicted distribution is
computed for every test matrix and saved to
``RESULTS_DIR/hint/{labels}/hints_d{d}.npy`` (used by ``evaluate_hybrid.py``),
and a table of the hint quality is printed and written to
``RESULTS_DIR/hint/{labels}/hint_quality.md``.

Run from the repository root (after make_certified_labels for the
dimensions in --dims, default DIMENSIONS), e.g.
    python -m jordan_transformer.train_hint --labels rep
"""

import argparse
import os
import random

import numpy as np
import torch

from jordanutils import get_device
from jordan_transformer.jordan import (
    RESULTS_DIR,
    JordanNet,
    interval_target,
    network_input,
    power_storage,
    predict_logits,
    train_jordan_net,
)

DIMENSIONS = [4, 8]  # default of --dims
SEED = 0
EPS_BINS = [
    ("0", 0.0, 0.0),
    ("(0, 1e-3]", 0.0, 1e-3),
    ("(1e-3, 1e-2]", 1e-3, 1e-2),
    ("(1e-2, 1e-1]", 1e-2, 1.0),
    ("all", -1.0, 1.0),
]


def load_split(split, d):
    """Arrays saved by ``make_certified_labels`` for one split and d."""
    return dict(np.load(os.path.join(RESULTS_DIR, "certified", f"{split}_d{d}.npz")))


def lower_label(data, labels):
    """L of the chosen label set: m_gen (gen) or max(m_gen, L_A) (rep)."""
    if labels == "gen":
        return data["m_gen"]
    return np.maximum(data["m_gen"], data["L_A"])


def bin_mask(eps, lo, hi):
    if lo == hi == 0.0:
        return eps == 0
    return (eps > lo) & (eps <= hi)


def hint_table(d, m_hat, test):
    """
    Markdown table of the hint quality on the test set, per noise bin.
    Truth for "exact": L_rep = U (the repaired labels decide the sample).
    """
    L_rep = np.maximum(test["m_gen"], test["L_A"])
    U = test["U"]
    rows = [
        f"| d = {d}, noise bin | matrices | decided (L_rep = U) | hint exact on decided "
        "| hint < L_rep (too low) | hint in [L_rep, U] | hint > U (too high) |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, lo, hi in EPS_BINS:
        s = bin_mask(test["eps"], lo, hi)
        dec = s & (L_rep == U)
        rows.append(
            f"| {name} | {s.sum()} | {np.mean(dec[s]):.3f} | "
            f"{np.mean(m_hat[dec] == U[dec]) if dec.any() else float('nan'):.3f} | "
            f"{np.mean(m_hat[s] < L_rep[s]):.3f} | "
            f"{np.mean((m_hat[s] >= L_rep[s]) & (m_hat[s] <= U[s])):.3f} | "
            f"{np.mean(m_hat[s] > U[s]):.3f} |"
        )
    return "\n".join(rows)


def main(labels, dims):
    device = get_device()
    np.random.seed(SEED)
    random.seed(SEED)
    torch.manual_seed(SEED)
    out_dir = os.path.join(RESULTS_DIR, "hint", labels)
    os.makedirs(out_dir, exist_ok=True)

    datasets = {}
    for d in dims:
        train = load_split("train", d)
        L = lower_label(train, labels)
        datasets[d] = {
            "inputs": np.stack([network_input(A) for A in train["A"]]),
            "targets": torch.stack(
                [interval_target(int(l), int(u), d) for l, u in zip(L, train["U"])]
            ),
        }

    model = JordanNet(encode_dim=32)
    for d in dims:
        model.add_dimension(d)
    model = train_jordan_net(
        model,
        datasets,
        checkpoint_path=os.path.join(out_dir, "model.pth"),
        device=device,
        num_epochs=40,
        batch_size=64,
        lr=5e-4,
        patience=8,
        train_transformer=True,
        history_path=os.path.join(out_dir, "history.csv"),
    )
    model.eval()

    tables = []
    for d in dims:
        test = load_split("test", d)
        X = power_storage(np.stack([network_input(A) for A in test["A"]]), device)
        m_hat = predict_logits(model, d, X, device).argmax(dim=-1).numpy() + 1
        np.save(os.path.join(out_dir, f"hints_d{d}.npy"), m_hat)
        tables.append(hint_table(d, m_hat, test))
    text = f"Hint quality, label set {labels!r}\n\n" + "\n\n".join(tables) + "\n"
    with open(os.path.join(out_dir, "hint_quality.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a hint network.")
    parser.add_argument("--labels", choices=["gen", "rep"], required=True)
    parser.add_argument("--dims", type=int, nargs="+", default=DIMENSIONS)
    args = parser.parse_args()
    main(args.labels, args.dims)
