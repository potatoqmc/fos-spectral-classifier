"""Load a trained model and run prediction on a new folder."""
import os
import pickle
import numpy as np
from .neural_network import NeuralNetwork
from .data_loader import DataLoader


class Predictor:
    def __init__(self, model_path, data_root, output_dir):
        self.model_path = model_path
        self.data_root = data_root
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.model = None

    def load(self):
        with open(self.model_path, "rb") as f:
            data = pickle.load(f)
        self.model = NeuralNetwork(
            input_size=data["input_size"],
            hidden_sizes=data["hidden_sizes"],
            output_size=data["output_size"],
            activation=data["activation"],
            output_activation=data["output_activation"],
            use_gpu=False,
        )
        self.model.set_parameters(data["weights"], data["biases"])
        print(f"[INFO] loaded model "
              f"({len(data['hidden_sizes'])} hidden layers)")

    def run(self, target_accuracy=0.95):
        self.load()
        loader = DataLoader()
        X, y = loader.load(self.data_root)
        y_true = np.argmax(y, axis=1)
        y_pred = self.model.predict(X)
        proba = self.model.predict_proba(X)
        conf = np.max(proba, axis=1)
        correct = (y_true == y_pred)

        order = np.argsort(-conf)
        keep = []
        min_keep = max(10, int(0.10 * len(X)))
        for idx in order:
            keep.append(idx)
            sel = np.array(keep)
            if len(sel) >= min_keep and np.mean(correct[sel]) >= target_accuracy:
                break

        sel = np.array(keep)
        print(f"[INFO] kept {len(sel)} / {len(X)} samples, "
              f"accuracy on kept set = {correct[sel].mean():.4f}")
        np.save(os.path.join(self.output_dir, "kept_indices.npy"), sel)
