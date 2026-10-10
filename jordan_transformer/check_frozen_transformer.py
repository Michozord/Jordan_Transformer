"""
Sanity check for Phase 2 (Sec. 3.3): the Transformer weights of
``BASE_CHECKPOINT`` and ``EXTENDED_CHECKPOINT`` must be identical.

Run from the repository root:
    python -m jordan_transformer.check_frozen_transformer
"""

import torch

from jordan_transformer.jordan import (
    BASE_CHECKPOINT,
    EXTENDED_CHECKPOINT,
    load_checkpoint,
)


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


sd1 = load_checkpoint(BASE_CHECKPOINT)
sd2 = load_checkpoint(EXTENDED_CHECKPOINT)

t_keys = sorted(k for k in (sd1.keys() | sd2.keys()) if _is_transformer_key(k))

all_identical = True
for k in t_keys:
    if not (k in sd1 and k in sd2):
        print(
            f"Mismatch presence: '{k}' only in",
            BASE_CHECKPOINT if k in sd1 else EXTENDED_CHECKPOINT,
        )
        all_identical = False
        continue

    a, b = sd1[k], sd2[k]
    if a.shape != b.shape:
        print(f"Shape differs for '{k}': {a.shape} vs {b.shape}")
        all_identical = False
        continue

    equal = torch.equal(a, b)
    max_abs = (a - b).abs().max().item() if a.numel() > 0 else 0.0
    mean_abs = (a - b).abs().mean().item() if a.numel() > 0 else 0.0
    status = "IDENTICAL" if equal else "DIFFER"
    print(f"{status}: {k} | max_abs={max_abs:.6e}, mean_abs={mean_abs:.6e}")
    all_identical = all_identical and equal

print("All identical:", all_identical)
