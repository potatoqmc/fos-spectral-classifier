"""Generate a small synthetic dataset for the demo (3 classes, 20 features)."""
import argparse
import os
import numpy as np
import pandas as pd


def make_class(mean, n, n_features, rng, noise=0.3):
    return rng.normal(loc=mean, scale=noise, size=(n, n_features)).astype("float32")


def main(args):
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    for c in range(args.n_classes):
        mean = np.zeros(args.n_features, dtype=np.float32)
        mean[c % args.n_features] = 2.0
        X = make_class(mean, args.n_samples, args.n_features, rng)
        folder = os.path.join(args.out, f"class_{c}")
        os.makedirs(folder, exist_ok=True)
        pd.DataFrame(X).to_csv(os.path.join(folder, "samples.csv"),
                               index=False, header=False)

    print(f"[INFO] demo data written to {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="./data/demo")
    p.add_argument("--n-classes", type=int, default=3)
    p.add_argument("--n-features", type=int, default=20)
    p.add_argument("--n-samples", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
