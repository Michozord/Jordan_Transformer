"""
Test on zero-padded matrices A = A_0 (+) 0_{d_2}, A_0 of dimension d_1,
Eq. (5.1) (Sec. 5.1, Table 4). The model sees the dimension D = d_1 + d_2.

Loads ``EXTENDED_CHECKPOINT``, reads the padded test sets
``test_d{d1}_pad{D}.npz`` of ``make_data.py`` and writes
``RESULTS_DIR/results_oplus_{d1}_{D}.csv``.

Run from the repository root:
    python -m jordan_transformer.test_oplus
    python -m jordan_transformer.test_oplus --pairs 5:7
"""

import argparse
import os

from jordanutils import get_device
from jordan_transformer.jordan import (
    EXTENDED_CHECKPOINT,
    OPLUS_DIMENSIONS,
    RESULTS_DIR,
    data_path,
    evaluate,
    load_dataset,
    load_model,
    save_results,
    tuned_alpha,
)


def main():
    parser = argparse.ArgumentParser(description="Tests on padded matrices.")
    parser.add_argument("--pairs", nargs="+", default=None, help="d1:D, D = d1 + d2")
    args = parser.parse_args()
    pairs = (
        [tuple(int(x) for x in p.split(":")) for p in args.pairs]
        if args.pairs
        else OPLUS_DIMENSIONS
    )

    device = get_device()
    model = load_model(EXTENDED_CHECKPOINT, device=device)
    for d1, D in pairs:
        print(f"Testing d1={d1}, d2={D - d1}")
        # The model sees dimension D, so the alpha* of D is used (plan §8.2).
        alpha = tuned_alpha(model, D, device)
        data = load_dataset(data_path("test", d1, pad_to=D))
        results = evaluate(model, data, device, alpha)
        save_results(results, os.path.join(RESULTS_DIR, f"results_oplus_{d1}_{D}.csv"))


if __name__ == "__main__":
    main()
