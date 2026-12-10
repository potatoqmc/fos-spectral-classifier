"""Training / evaluation loop."""
import os
import time
import pickle
import numpy as np
from sklearn.metrics import precision_recall_fscore_support
from .gpu_utils import to_gpu
from .visualisation import Visualiser


class Trainer:
    def __init__(self, model, config):
        self.model = model
        self.cfg = config
        self.viz = Visualiser(config.BASE_OUTPUT_DIR)
        self.best_val = 0.0
        self.best_params = None
        self.history = None

    def train(self, X_train, y_train, X_val, y_val):
        if self.model.use_gpu:
            X_train_g, y_train_g = to_gpu(X_train), to_gpu(y_train)
            X_val_g, y_val_g = to_gpu(X_val), to_gpu(y_val)
            xp = self.model.xp
        else:
            X_train_g, y_train_g = X_train, y_train
            X_val_g, y_val_g = X_val, y_val
            xp = np

        n = len(X_train_g)
        hist = {"train_loss": [], "val_loss": [],
                "train_acc": [], "val_acc": []}

        print("Epoch  TrainLoss  ValLoss  TrainAcc  ValAcc  Time")
        for epoch in range(self.cfg.EPOCHS):
            t0 = time.time()
            idx = xp.random.choice(n, self.cfg.BATCH_SIZE, replace=False)
            Xb, yb = X_train_g[idx], y_train_g[idx]

            y_pred = self.model.forward(Xb)
            loss = self.model.compute_loss(yb, y_pred)
            acc = self.model.accuracy(yb, y_pred)
            self.model.backward(Xb, yb, y_pred)

            y_val_pred = self.model.forward(X_val_g)
            val_loss = self.model.compute_loss(y_val_g, y_val_pred)
            val_acc = self.model.accuracy(y_val_g, y_val_pred)

            hist["train_loss"].append(loss); hist["val_loss"].append(val_loss)
            hist["train_acc"].append(acc); hist["val_acc"].append(val_acc)

            if val_acc > self.best_val:
                self.best_val = val_acc
                self.best_params = ([w.copy() for w in self.model.weights],
                                    [b.copy() for b in self.model.biases])

            if (epoch + 1) % self.cfg.LOG_INTERVAL == 0 or epoch == 0:
                print(f"{epoch+1:5d}  {loss:.4f}    {val_loss:.4f}   "
                      f"{acc:.4f}    {val_acc:.4f}  {time.time()-t0:.2f}s")

        if self.best_params:
            self.model.weights, self.model.biases = self.best_params
        self.history = hist
        self._save_model()
        return hist

    def evaluate(self, X_test, y_test):
        y_proba = self.model.predict_proba(X_test)
        y_pred = np.argmax(y_proba, axis=1) if y_proba.shape[1] > 1 \
            else (y_proba.flatten() > 0.5).astype(int)
        y_true = np.argmax(y_test, axis=1) if y_test.ndim > 1 else y_test
        acc = float(np.mean(y_true == y_pred))

        n_classes = y_proba.shape[1]
        names = [f"Class {i}" for i in range(n_classes)]

        self.viz.confusion_matrix(y_true, y_pred, names,
                                  self.cfg.CONFUSION_MATRIX_PATH,
                                  title=f"Confusion Matrix (Acc={acc:.4f})")
        if self.history:
            self.viz.training_history(self.history,
                                      self.cfg.TRAINING_HISTORY_PLOT_PATH)
        self.viz.roc_curves(y_true, y_proba, names, self.cfg.ROC_CURVE_PATH)

        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=list(range(n_classes)),
            average=None, zero_division=0)
        self.viz.class_metrics_bar(names, precision, recall, f1,
                                   self.cfg.CLASS_METRICS_BAR_PATH)

        print(f"[TEST] accuracy = {acc:.4f}")
        return acc, {"precision": precision, "recall": recall, "f1": f1}

    def _save_model(self):
        weights, biases = self.model.get_parameters()
        with open(self.cfg.MODEL_WEIGHTS_PATH, "wb") as f:
            pickle.dump({
                "weights": weights,
                "biases": biases,
                "hidden_sizes": self.model.hidden_sizes,
                "input_size": self.model.input_size,
                "output_size": self.model.output_size,
                "activation": self.model.activation,
                "output_activation": self.model.output_activation,
            }, f)
        print(f"[INFO] saved model -> {self.cfg.MODEL_WEIGHTS_PATH}")
