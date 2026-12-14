"""Project-wide configuration for the IEEE-CIS fraud detection capstone project.

All paths, split ratios and analysis thresholds are defined here so that every
script uses the same settings and the analysis can be reproduced exactly.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_ZIP_PATH = DATA_DIR / "ieee-fraud-detection.zip"   # archive downloaded from Kaggle
CACHE_DIR = DATA_DIR / "cache"                          # compact Parquet copies

OUTPUT_DIR = PROJECT_ROOT / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"
MODEL_DIR = OUTPUT_DIR / "models"
PREDICTION_DIR = OUTPUT_DIR / "predictions"

# ---------------------------------------------------------------------------
# Column roles
# ---------------------------------------------------------------------------
ID_COLUMN = "TransactionID"     # row identifier, never used as a model input
TARGET_COLUMN = "isFraud"
TIME_COLUMN = "TransactionDT"   # seconds from an undisclosed reference time; used only for splitting

SECONDS_PER_DAY = 86_400

# Categorical variables as listed in the official data description published by
# the data provider (Vesta) on the competition forum. Several of them are stored
# as numbers (e.g. card1, addr1, id_13) although their values are codes, not
# quantities, so the dtype in the CSV files cannot be used to identify them.
CATEGORICAL_COLUMNS = (
    ["ProductCD"]
    + [f"card{i}" for i in range(1, 7)]
    + ["addr1", "addr2", "P_emaildomain", "R_emaildomain"]
    + [f"M{i}" for i in range(1, 10)]
    + ["DeviceType", "DeviceInfo"]
    + [f"id_{i}" for i in range(12, 39)]
)

# ---------------------------------------------------------------------------
# Chronological split
# ---------------------------------------------------------------------------
# Target shares of transactions in each period. Boundaries are placed on whole
# days so that no calendar day is divided between two periods.
TRAIN_SHARE = 0.60
VALIDATION_SHARE = 0.20      # the remaining share forms the test period
PERIOD_ORDER = ["train", "validation", "test"]

# ---------------------------------------------------------------------------
# Variable inventory thresholds (computed on the training period only)
# ---------------------------------------------------------------------------
# A variable is treated as near-constant if its most frequent non-missing value
# covers at least this share of its non-missing observations.
NEAR_CONSTANT_SHARE = 0.99

# Candidate missing-rate thresholds to be compared; the final value is chosen
# on the training period before any model is evaluated.
MISSING_THRESHOLDS = [0.50, 0.80, 0.90]

# ---------------------------------------------------------------------------
# Preprocessing (all statistics are learned on the training period only)
# ---------------------------------------------------------------------------
# Settings chosen by run_lgbm_variants.py on the validation period (5 seeds,
# decision rule fixed in that script; outputs/tables/lgbm_variants_*.csv):
#   - no missing-rate or near-constant filter: keeping the 101 filtered
#     variables raised average precision by 0.005 (all 5 seeds), since their
#     presence or rare values carry fraud signal;
#   - all categoricals as native LightGBM categoricals: frequency encoding lost
#     signal and made early stopping unstable (gain 0.011-0.016);
#   - hour of day added (gain 0.0035, larger than the seed noise of 0.002).
# Truly constant variables are always removed.
MISSING_THRESHOLD = 1.0
DROP_NEAR_CONSTANT = False
HIGH_CARDINALITY_THRESHOLD = None  # None: every categorical is native
ADD_HOUR_FEATURE = True

# The original settings, kept for the comparison and the report.
ORIGINAL_MISSING_THRESHOLD = 0.80
ORIGINAL_HIGH_CARDINALITY_THRESHOLD = 200

# ---------------------------------------------------------------------------
# FCM input representation (learned on the training period only)
# ---------------------------------------------------------------------------
# Categorical variables with at most this many distinct training values are
# one-hot encoded for FCM (missing values form their own level); the others are
# frequency-encoded as a single column.
FCM_ONE_HOT_MAX_LEVELS = 10

# Missingness pattern indicators (only with missing values kept). Variables
# that are missing in exactly the same training transactions form one pattern;
# patterns whose indicators are almost identical (|correlation| >= the value
# below, complete linkage) are merged, so that the same piece of information
# (e.g. "the identity table is absent") enters the distance once. Patterns
# missing in fewer than FCM_PATTERN_MIN_RATE of the training transactions are
# left out (6 and 12 transactions on this data set: too few to describe).
FCM_PATTERN_INDICATORS = True
FCM_PATTERN_MERGE_CORR = 0.95
FCM_PATTERN_MIN_RATE = 0.001

# Variables whose observed values other than the most frequent one occur in
# fewer than this share of the training transactions are left out of the FCM
# input (they stay in every LightGBM model and their missingness still enters
# the pattern indicators). With partial distances, a cluster in which such a
# variable is observed only in its few rare-valued transactions has zero
# dispersion for it, which gives the largest possible weight on the evidence of
# a handful of transactions: in the first run with all variables, M1 (7 rare
# values), V1 (5) and id_27 (8) took ranks 1-3 this way.
FCM_MIN_MINORITY_RATE = 0.001

# ---------------------------------------------------------------------------
# Feature-weighted FCM: parameter grid and selection
# ---------------------------------------------------------------------------
# Fuzzifier m. Pal and Bezdek (1995) suggest [1.5, 2.5], but on this data the
# upper bound of Yu, Cheng and Huang (2004), above which all centres collapse
# onto the grand mean, is lower: 1.45 on the 50,000-transaction training sample
# with the approximation used in the code (src/weighted_fcm.py), 1.53 with the
# exact definition (run_fuzzifier_bound_check.py). Values at or above the
# approximate bound computed by run_fcm_selection.py are skipped.
FCM_M_GRID = [1.1, 1.2, 1.3, 1.4]
# Number of clusters: the range examined by Pal and Bezdek (1995).
FCM_C_GRID = list(range(2, 11))
# Weight exponent beta (> 1). There is no accepted unsupervised rule for beta
# (de Amorim and Mirkin, 2012); it is chosen by ranking stability.
FCM_BETA_GRID = [1.5, 2.0, 4.0, 8.0]

# Parameter search runs on random samples (cost check suggested by the advisor):
# FCM is fitted on a training-period sample and the Xie-Beni index is computed on
# a validation-period sample with the fitted centres and weights held fixed.
FCM_SAMPLE_SIZE = 50_000
FCM_MAX_ITER = 300

# Stability: the selected setting of each beta is refitted this many times,
# each time on a different training sample and from a different random
# initialisation; rankings are compared with the mean pairwise Jaccard
# similarity of their top-k variable sets. Beta is chosen by this sample
# stability. Stability across initialisations on one fixed sample is reported
# as well, but it is not used for the choice: on this data every
# initialisation reaches the same optimum, so it cannot separate the betas.
FCM_N_STABILITY_SEEDS = 10
FCM_STABILITY_K = [20, 50, 100]
# Temporal comparison of the chosen setting: rankings fitted on this many
# training-period samples versus as many validation-period samples.
FCM_N_TEMPORAL_SAMPLES = 5

# ---------------------------------------------------------------------------
# SHAP ranking (baseline model, training period)
# ---------------------------------------------------------------------------
# TreeSHAP values are exact but cost grows with the number of trees (2,937
# boosting rounds in the final baseline), so they are computed on random
# training samples.
SHAP_SAMPLE_SIZE = 20_000             # sample for the SHAP ranking itself
SHAP_N_STABILITY_SAMPLES = 5          # further samples to measure ranking stability
SHAP_STABILITY_SAMPLE_SIZE = 5_000
# Top-k sizes for the FCM-SHAP overlap curve.
OVERLAP_K = list(range(5, 105, 5))

# ---------------------------------------------------------------------------
# Model selection and evaluation
# ---------------------------------------------------------------------------
# Every LightGBM model in the comparison receives the same tuning budget.
N_TUNING_TRIALS = 20

# ---------------------------------------------------------------------------
# Model comparison: number of selected variables (k) and membership clusters (c)
# ---------------------------------------------------------------------------
# k and c are chosen on the validation period with the baseline parameters
# (run_select_k.py). Rule fixed in advance: the smallest k (or c) whose
# validation average precision is within SELECTION_TOLERANCE of the best one.
# The tolerance is the seed standard deviation of the baseline setting measured
# in run_lgbm_variants.py (0.0021), so differences below it are treated as noise.
# 300 was added after the first run, in which the FCM rankings reached their
# best value at the largest k (200); no test data had been looked at.
K_GRID = [10, 20, 30, 40, 50, 75, 100, 150, 200, 300]
# Control experiment (run_random_selection.py): random variable rankings drawn
# from the same candidate pool as the global FCM ranking, scored exactly like
# the rankings in run_select_k.py. Added after the test evaluation, as a control
# requested in review; it uses the training and validation periods only.
RANDOM_SELECTION_DRAWS = 5
MEMBERSHIP_C_GRID = [2, 3, 4, 5, 6, 7, 8]
SELECTION_TOLERANCE = 0.002
# Patience of early stopping on validation average precision. 100 rounds was
# too short: the validation curve of a model with few variables can dip for
# more than 100 rounds and then rise again (SHAP top-40: stopped at round 161
# with AP 0.582; trained on, AP 0.624 at round 2963). With 500 rounds a model
# whose curve really peaks early keeps its early best iteration (global FCM
# top-200: best at round 106, AP falling to 0.361 by round 3000).
EARLY_STOPPING_ROUNDS = 500
MAX_BOOSTING_ROUNDS = 5000

# Review rates: share of transactions (highest scores first) an analyst would
# inspect. Fixed in advance, before any test-period result is seen.
REVIEW_RATES = [0.01, 0.02, 0.05]

# The test period stays closed until all modelling decisions are final.
# Set to True only for the final evaluation run. The reported evaluation was
# run once with True (outputs/models/test_evaluation_record.json); the
# repository ships with False so that a new run starts with the test closed.
EVALUATE_TEST = False

# Test-period uncertainty (run_test_evaluation.py): paired bootstrap over whole days.
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_LEVEL = 0.95

RANDOM_SEED = 42
