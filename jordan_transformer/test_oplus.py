"""
Test on zero-padded matrices A_0 (+) 0 of dimension d_1 > d_2, Eq. (14)
(Table 4).

Loads ``EXTENDED_CHECKPOINT``, reads the padded test sets
``test_d{d2}_pad{d1}.npz`` of ``make_data.py`` and writes
``RESULTS_DIR/results_oplus_{d2}_{d1}.csv``.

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
    parser.add_argument("--pairs", nargs="+", default=None, help="d2:d1")
    args = parser.parse_args()
    pairs = (
        [tuple(int(x) for x in p.split(":")) for p in args.pairs]
        if args.pairs
        else OPLUS_DIMENSIONS
    )

    device = get_device()
    model = load_model(EXTENDED_CHECKPOINT, device=device)
    for d2, d1 in pairs:
        print(f"Testing d2={d2}, d1={d1}")
        # The model sees dimension d1, so the alpha* of d1 is used (plan §8.2).
        alpha = tuned_alpha(model, d1, device)
        data = load_dataset(data_path("test", d2, pad_to=d1))
        results = evaluate(model, data, device, alpha)
        save_results(results, os.path.join(RESULTS_DIR, f"results_oplus_{d2}_{d1}.csv"))


if __name__ == "__main__":
    main()
