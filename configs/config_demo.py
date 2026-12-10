# ======================================================================
# Demo configuration
# ======================================================================
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# ----- Data -----------------------------------------------------------
DATA_ROOT_PATH = str(BASE_DIR / "data" / "demo")
FILE_EXTENSIONS = [".csv"]

# ----- Network --------------------------------------------------------
HIDDEN_SIZES = [64, 32]     # One int per hidden layer
ACTIVATION_FUNC = "relu"    # "relu" | "sigmoid"
OUTPUT_ACTIVATION = "softmax"   # "softmax" for multi-class
REGULARIZATION = "L2"       # None | "L1" | "L2"
LAMBDA_REG = 0.001

# ----- Training -------------------------------------------------------
EPOCHS = 2000
BATCH_SIZE = 128
LEARNING_RATE = 0.01
SEED = 42
LOG_INTERVAL = 200

# ----- Split ----------------------------------------------------------
TRAIN_RATIO = 0.7
VAL_RATIO = 0.1
TEST_RATIO = 0.2

# ----- Output ---------------------------------------------------------
BASE_OUTPUT_DIR = str(BASE_DIR / "results")
MODEL_WEIGHTS_PATH = f"{BASE_OUTPUT_DIR}/model_weights.pkl"
CONFUSION_MATRIX_PATH = f"{BASE_OUTPUT_DIR}/confusion_matrix.png"
TRAINING_HISTORY_PLOT_PATH = f"{BASE_OUTPUT_DIR}/training_history.png"
ROC_CURVE_PATH = f"{BASE_OUTPUT_DIR}/roc_curves.png"
CLASS_METRICS_BAR_PATH = f"{BASE_OUTPUT_DIR}/class_metrics_bar.png"

# ----- GPU ------------------------------------------------------------
USE_GPU = True
