"""Plotting utilities (headless-friendly)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc


class Visualiser:
    def __init__(self, output_dir, dpi=300):
        self.output_dir = output_dir
        self.dpi = dpi
        os.makedirs(output_dir, exist_ok=True)

    def _save(self, fig, path, formats=("png", "svg")):
        for fmt in formats:
            out = os.path.splitext(path)[0] + "." + fmt
            fig.savefig(out, dpi=self.dpi, bbox_inches="tight", format=fmt)
        plt.close(fig)

    def confusion_matrix(self, y_true, y_pred, class_names, path,
                         normalize=False, title="Confusion Matrix"):
        cm = confusion_matrix(y_true, y_pred)
        fmt = "d"
        if normalize:
            cm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1e-12)
            fmt = ".2f"
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(cm, annot=True, fmt=fmt, cmap="Blues",
                    xticklabels=class_names, yticklabels=class_names, ax=ax)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
        fig.tight_layout()
        self._save(fig, path)

    def training_history(self, history, path):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
        ax1.plot(history["train_loss"], label="Train")
        ax1.plot(history["val_loss"], label="Val")
        ax1.set_title("Loss"); ax1.set_xlabel("Epoch"); ax1.legend()
        ax2.plot(history["train_acc"], label="Train")
        ax2.plot(history["val_acc"], label="Val")
        ax2.set_title("Accuracy"); ax2.set_xlabel("Epoch"); ax2.legend()
        fig.tight_layout()
        self._save(fig, path)

    def roc_curves(self, y_true, y_proba, class_names, path):
        fig, ax = plt.subplots(figsize=(8, 7))
        for i, name in enumerate(class_names):
            if y_proba.shape[1] <= i:
                continue
            fpr, tpr, _ = roc_curve((y_true == i).astype(int), y_proba[:, i])
            ax.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
        ax.plot([0, 1], [0, 1], "k--")
        ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
        ax.set_title("ROC (one-vs-rest)")
        ax.legend(loc="lower right"); ax.grid(alpha=0.3)
        fig.tight_layout()
        self._save(fig, path)

    def class_metrics_bar(self, class_names, precision, recall, f1, path):
        x = np.arange(len(class_names)); w = 0.25
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(x - w, precision, w, label="Precision")
        ax.bar(x, recall, w, label="Recall")
        ax.bar(x + w, f1, w, label="F1")
        ax.set_xticks(x); ax.set_xticklabels(class_names, rotation=30, ha="right")
        ax.set_ylim(0, 1.05); ax.legend(); ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        self._save(fig, path)
