"""
Check the parameter counts of Table 1 against the model implementation.

Table 1 (d_hidden = 128, d_latent = 32):
    Encoder:     d_hidden (d^2 + 2 d_hidden + d_latent + 4) + d_latent
                 (input [vec(T^k); k/d] of size d^2 + 1)
    Transformer: 24 d_latent^2 + 26 d_latent
    Classifier:  d_hidden (d_latent + d + 1) + d

Run from the repository root:
    python -m jordan_transformer.check_parameter_counts
"""

from jordan_transformer.jordan import (
    JordanClassifier,
    JordanTransformer,
    MatrixEncoder,
)

D_HIDDEN = 128
D_LATENT = 32


def count_parameters(module):
    return sum(p.numel() for p in module.parameters())


transformer = count_parameters(JordanTransformer(dim=D_LATENT))
assert transformer == 24 * D_LATENT**2 + 26 * D_LATENT == 25_408, transformer
print(f"Transformer: {transformer}")

for d in [4, 5, 15, 28, 35]:
    encoder = count_parameters(MatrixEncoder(d, out_dim=D_LATENT))
    classifier = count_parameters(JordanClassifier(num_classes=d, in_dim=D_LATENT))
    assert encoder == D_HIDDEN * (d**2 + 2 * D_HIDDEN + D_LATENT + 4) + D_LATENT
    assert encoder == 128 * d**2 + 37_408
    assert classifier == D_HIDDEN * (D_LATENT + d + 1) + d
    assert classifier == 129 * d + 4_224
    print(f"d={d}: Encoder {encoder}, Classifier {classifier}")

print("All parameter counts match Table 1.")
