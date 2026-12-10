"""Load CSV data organised as one sub-folder per class."""
import os
import glob
import numpy as np
import pandas as pd


class DataLoader:
    def __init__(self):
        self.class_mapping = {}
        self.true_values = []

    def load(self, root_path: str, extensions=None):
        if extensions is None:
            extensions = [".csv"]
        if not os.path.isdir(root_path):
            raise FileNotFoundError(f"Data root not found: {root_path}")

        subdirs = sorted(
            d for d in os.listdir(root_path)
            if os.path.isdir(os.path.join(root_path, d))
        )
        if not subdirs:
            raise ValueError(f"No class sub-folders found in {root_path}")

        self.true_values = subdirs
        self.class_mapping = {i: name for i, name in enumerate(subdirs)}

        X_list, y_list = [], []
        for idx, cls in enumerate(subdirs):
            folder = os.path.join(root_path, cls)
            files = []
            for ext in extensions:
                files.extend(glob.glob(os.path.join(folder, f"*{ext}")))
            if not files:
                print(f"[WARN] no files for class '{cls}'")
                continue
            for f in files:
                try:
                    df = pd.read_csv(f, dtype=np.float32)
                    X_list.append(df.values)
                    y = np.zeros((len(df), len(subdirs)), dtype=np.float32)
                    y[:, idx] = 1.0
                    y_list.append(y)
                except Exception as e:
                    print(f"[WARN] failed to read {f}: {e}")

        if not X_list:
            raise ValueError(f"No data loaded from {root_path}")

        X = np.vstack(X_list).astype(np.float32)
        y = np.vstack(y_list).astype(np.float32)
        print(f"[INFO] Loaded {X.shape[0]} samples, {X.shape[1]} features, "
              f"{len(subdirs)} classes.")
        return X, y

    @staticmethod
    def split(X, y, train_ratio, val_ratio, test_ratio, seed=42):
        rng = np.random.default_rng(seed)
        n = len(X)
        idx = rng.permutation(n)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        return (
            X[idx[:n_train]], X[idx[n_train:n_train + n_val]], X[idx[n_train + n_val:]],
            y[idx[:n_train]], y[idx[n_train:n_train + n_val]], y[idx[n_train + n_val:]],
        )
