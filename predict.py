"""Entry point: predict on a new folder with a trained model."""
import importlib.util
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fos_spectral_classifier.predictor import Predictor


def load_config(path):
    spec = importlib.util.spec_from_file_location("config", path)
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    return cfg


if __name__ == "__main__":
    default = os.path.join(os.path.dirname(__file__), "configs", "config_demo.py")
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else default)
    pred = Predictor(
        model_path=cfg.MODEL_WEIGHTS_PATH,
        data_root=cfg.DATA_ROOT_PATH,
        output_dir=os.path.join(cfg.BASE_OUTPUT_DIR, "predictions"),
    )
    pred.run()
