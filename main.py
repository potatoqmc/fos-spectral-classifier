"""Entry point: train a neural network from a config file."""
import importlib.util
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from fos_spectral_classifier import DataLoader, NeuralNetwork, Trainer


def load_config(path):
    spec = importlib.util.spec_from_file_location("config", path)
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    return cfg


def main(config_path):
    cfg = load_config(config_path)
    np.random.seed(cfg.SEED)
    os.makedirs(cfg.BASE_OUTPUT_DIR, exist_ok=True)

    loader = DataLoader()
    X, y = loader.load(cfg.DATA_ROOT_PATH, cfg.FILE_EXTENSIONS)
    X_tr, X_va, X_te, y_tr, y_va, y_te = loader.split(
        X, y, cfg.TRAIN_RATIO, cfg.VAL_RATIO, cfg.TEST_RATIO, seed=cfg.SEED)

    model = NeuralNetwork(
        input_size=X.shape[1],
        hidden_sizes=cfg.HIDDEN_SIZES,
        output_size=y.shape[1],
        learning_rate=cfg.LEARNING_RATE,
        activation=cfg.ACTIVATION_FUNC,
        output_activation=cfg.OUTPUT_ACTIVATION,
        regularization=cfg.REGULARIZATION,
        lambda_reg=cfg.LAMBDA_REG,
        use_gpu=cfg.USE_GPU,
    )

    trainer = Trainer(model, cfg)
    trainer.train(X_tr, y_tr, X_va, y_va)
    trainer.evaluate(X_te, y_te)


if __name__ == "__main__":
    default = os.path.join(os.path.dirname(__file__), "configs", "config_demo.py")
    path = sys.argv[1] if len(sys.argv) > 1 else default
    main(path)
