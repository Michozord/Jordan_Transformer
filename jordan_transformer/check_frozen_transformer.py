"""
Sanity check for Phase 2 (Sec. 3.3): Phase 2 only trains the encoders and
heads of the new dimensions, so every parameter of the Phase 1 model (the
Transformer, the LayerNorm and the Phase 1 encoders and heads) must be
bitwise identical in ``BASE_CHECKPOINT`` and ``EXTENDED_CHECKPOINT``.

Run from the repository root:
    python -m jordan_transformer.check_frozen_transformer
"""

import torch

from jordan_transformer.jordan import (
    BASE_CHECKPOINT,
    EXTENDED_CHECKPOINT,
    load_checkpoint,
)

base = load_checkpoint(BASE_CHECKPOINT)
extended = load_checkpoint(EXTENDED_CHECKPOINT)

all_identical = True
for key in sorted(base):
    if key not in extended:
        print(f"MISSING in {EXTENDED_CHECKPOINT}: {key}")
        all_identical = False
    elif not torch.equal(base[key], extended[key]):
        max_abs = (base[key] - extended[key]).abs().max().item()
        print(f"DIFFER: {key} | max_abs={max_abs:.6e}")
        all_identical = False

transformer_keys = [k for k in base if k.startswith("transformer.")]
print(f"Compared {len(base)} tensors ({len(transformer_keys)} of the Transformer).")
print("All identical:", all_identical)
