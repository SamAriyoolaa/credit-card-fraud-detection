"""Central configuration: paths, seeds, schema, costs and evaluation settings.

Every assumption that affects results is stated here so it can be reviewed and changed in one place.
"""
from pathlib import Path

PROJECT_NAME = "credit-card-fraud"
RANDOM_STATE = 42
N_JOBS = 2

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RAW_DATA = RAW_DIR / "creditcard.csv"
KAGGLE_URL = "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
# Kaggle requires a login; this public GitHub copy of the same file is used for scripted downloads.
DATA_URL = "https://raw.githubusercontent.com/stat432/credit-analysis/master/data-raw/creditcard.csv.zip"
ZIP_SHA256 = "d9ade8e5a6c7b39cf3afef2de0fc10ecf9337c2cebdc6cc59a54b1d9dce007cc"
CSV_SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
MODEL_PATH = ROOT / "models" / "fraud_model.joblib"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# ---------------------------------------------------------------- schema
TARGET = "Class"
PCA_FEATURES = [f"V{i}" for i in range(1, 29)]   # anonymised PCA components supplied by the data owner
NUMERIC_FEATURES = ["Time", "Amount"] + PCA_FEATURES
CATEGORICAL_FEATURES: list[str] = []
REQUIRED_FIELDS = ["Amount"] + PCA_FEATURES      # Time is optional (only hour of day is derived from it)
IGNORED_INPUT_FIELDS = [TARGET]
CLASS_LABELS = ("legitimate", "fraud")

# ---------------------------------------------------------------- business costs (assumptions)
# False negative: the fraudulent amount is lost (charge-back), plus a fixed handling cost.
# False positive: an analyst review plus customer friction (a declined or delayed genuine purchase).
# Figures are illustrative; replace with the issuer's own numbers.
FN_FIXED_COST = 25.0          # charge-back handling per missed fraud, on top of the amount
FP_COST = 10.0                # review + friction per false alarm
# For threshold selection the amount-dependent loss is approximated by its training-set average:
# cost_fn = mean fraud amount in the training split ($115.94) + FN_FIXED_COST = $141, i.e. a missed fraud
# costs about 14 false alarms. The notebook re-evaluates every model with the exact per-transaction amounts.
MEAN_FRAUD_AMOUNT = 116.0

# ---------------------------------------------------------------- sampling / imbalance
SMOTE_RATIO = 0.10            # after SMOTE, frauds = 10% of legitimate rows in the training fold

# ---------------------------------------------------------------- evaluation
TEST_SIZE = 0.2
CV_FOLDS = 5
TUNE_FOLDS = 3
TUNE_MAX_ROWS = 100_000       # stratified subsample for hyperparameter search (~170 frauds)
CV_MAX_ROWS = None            # out-of-fold estimates use the whole training set
LEARNING_CURVE_MAX_ROWS = 120_000
PERMUTATION_MAX_ROWS = None   # use the full test set: it has only ~95 frauds

TUNING_SCORING = "average_precision"     # PR-AUC: the right summary when positives are 0.17%
PRIMARY_METRIC = "pr_auc"                # model selection uses CV PR-AUC (threshold-free)
THRESHOLD_OBJECTIVE = ("cost", FP_COST, MEAN_FRAUD_AMOUNT + FN_FIXED_COST)
LEARNING_CURVE_SCORING = "average_precision"
IMPORTANCE_SCORING = "average_precision"
SELECTION_RULE = "one_se"
BASELINE_MODEL = "Logistic Regression (class weights)"

# --quick smoke runs (CI): enough rows that every fold still holds frauds for SMOTE's 5 neighbours
QUICK_ROWS = 60_000
QUICK_TUNE = 30_000
QUICK_CV = None
QUICK_LC = 30_000
QUICK_PERM = None
