from __future__ import annotations

import argparse
from pathlib import Path

from .data import list_classes, load_feature_vectors
from .softmax_regression import SoftmaxRegression


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Softmax Regression on course .pt features.")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--num-classes", type=int, default=10)
    parser.add_argument("--c", type=float, default=0.1)
    parser.add_argument("--max-iter", type=int, default=200)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    selected = list_classes(data_root / "train", limit=args.num_classes)
    x_train, y_train = load_feature_vectors(data_root / "train", selected)
    x_val, y_val = load_feature_vectors(data_root / "val", selected)

    model = SoftmaxRegression(c=args.c, max_iter=args.max_iter)
    model.fit(x_train, y_train)
    print(f"Selected classes: {selected}")
    print(f"Validation accuracy: {model.score(x_val, y_val):.4f}")


if __name__ == "__main__":
    main()

