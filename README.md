# Credit Card Fraud Detection

Detect fraudulent card transactions when fraud is only **0.17%** of the data. The project compares
SMOTE, class weights and threshold tuning across Logistic Regression, Random Forest, XGBoost and an
unsupervised Isolation Forest. Results are reported with precision, recall, F1 and the
**precision-recall curve** (preferred over ROC at this imbalance), and the alert threshold is chosen
from the cost of a missed fraud versus a false alarm.

| | |
|---|---|
| **Task** | Binary classification (fraud = 1) at 0.17% prevalence |
| **Data** | ULB / Kaggle `creditcard.csv`: 284,807 transactions, 492 frauds (283,726 / 473 after de-duplication) |
| **Selected model** | XGBoost with class weights (`scale_pos_weight` = 599), cost-tuned threshold 0.297 |
| **Test results** | Precision 0.743, recall 0.821, F1 0.780, **PR-AUC 0.825**, ROC-AUC 0.970 (95 test frauds) |

## Contents
- [Dataset](#dataset) · [Repository structure](#repository-structure) · [Setup](#setup) · [How to run](#how-to-run)
- [Method](#method) · [Results](#results) · [Key findings](#key-findings) · [Cost of errors](#cost-of-false-positives-vs-false-negatives)
- [Model selection](#model-selection) · [Deployment](#deployment) · [Assumptions and limitations](#assumptions-and-limitations) · [Author and licence](#author-and-licence)

## Dataset
- **Source:** *Credit Card Fraud Detection*, Machine Learning Group, Université Libre de Bruxelles,
  <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud>.
- 284,807 European card transactions over two days in September 2013, 492 frauds (0.173%).
  - `Time` is seconds since the first transaction; `Amount` is in euros.
  - `V1`-`V28` are principal components of confidential raw fields.
  - `Class` is 1 for fraud.
- **Cleaning:** 1,081 exact duplicate rows are removed before the split, so no copy can sit in training
  while its twin sits in test. That leaves 283,726 rows and 473 frauds (0.167%).
- **Download:** `python -m src.data --download` fetches a public GitHub copy of the Kaggle file
  (Kaggle requires a login), verifies the SHA-256 of the archive and the CSV, and extracts it to
  `data/raw/creditcard.csv`. You can also download `creditcard.csv` from Kaggle into `data/raw/`.
- `data/sample/` holds a 300-row fraud-enriched sample (used by the tests) and `example_input.json`.

## Repository structure
```
credit-card-fraud-detection/
├── README.md
├── LICENSE                     MIT
├── requirements.txt            pinned versions used for the reported results
├── Makefile                    make data | train | quick | test | predict | notebook
├── pytest.ini
├── .github/workflows/tests.yml CI: unit tests on every push
├── data/
│   ├── raw/                    creditcard.csv (git-ignored; downloaded)
│   ├── processed/
│   └── sample/                 creditcard_sample_300.csv, example_input.json
├── notebooks/
│   └── credit_card_fraud_detection.ipynb   EDA -> PCA analysis -> models -> PR evaluation -> costs (executed)
├── src/
│   ├── config.py               paths, schema, error costs, SMOTE ratio, CV and selection settings
│   ├── data.py                 download with checksums, load, validation, de-duplication
│   ├── pca_analysis.py         variance profile of V1-V28, projections, PCA-truncation test
│   ├── features.py             FraudFeatureEngineer (hour, log amount, $0 flag), IsolationForestClassifier
│   ├── preprocessing.py        Pipeline: features -> impute -> RobustScaler -> [SMOTE] -> model
│   ├── models.py               6 configurations + search spaces, importance helpers
│   ├── train.py                tuning, stratified CV, one-SE selection, test evaluation, artifact export
│   └── predict.py              validated single-transaction scoring (CLI + Python API)
├── models/
│   └── fraud_model.joblib      selected pipeline + threshold + input schema + metadata
├── reports/
│   ├── metrics_table.csv, cv_fold_metrics.csv, best_params.json, summary.json
│   ├── classification_report.txt, permutation_importance.csv, model_feature_importance.csv
│   └── figures/                EDA, PCA, confusion matrices, PR/ROC, threshold, learning curves, importance
└── tests/                      test_features.py, test_preprocessing.py, test_predict.py (26 tests)
```

Shared code (EDA tables and plots, classification metrics, threshold selection and evaluation plots,
seeding, logging and artifact I/O) lives in [ml-toolkit](https://github.com/SamAriyoolaa/ml-toolkit), a
small package used by all four of my projects and installed by `requirements.txt`.

## Setup
```bash
git clone https://github.com/SamAriyoolaa/credit-card-fraud-detection.git && cd credit-card-fraud-detection
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Python 3.10 or newer. Results were produced with Python 3.13 and the pinned versions.

## How to run
| Step | Command | Output |
|---|---|---|
| Download data | `python -m src.data --download` (69 MB) | `data/raw/creditcard.csv` |
| Train and evaluate | `python -m src.train` (about 35 min on 2 cores) | `models/`, `reports/` |
| Smoke run | `python -m src.train --quick` (about 1 min) | `reports/quick/` (does not touch the saved model) |
| Unit tests | `pytest -q` | 26 tests; only the bundled sample is needed |
| Score one transaction | `python -m src.predict --input data/sample/example_input.json` | JSON with risk score and decision |
| Notebook | `jupyter notebook notebooks/credit_card_fraud_detection.ipynb` | full analysis |

## Method
- **Pipeline** (`src/preprocessing.py`, imbalanced-learn): features -> median imputation ->
  **RobustScaler** -> SMOTE (SMOTE variants only, fit time only) -> model. It is fitted on training
  folds only.
- **Missing values:** none in the data. Any at prediction time are median-imputed (for example, an
  absent `Time`).
- **Outliers:** kept. Extreme values of V14, V12, V10 and V17 *are* the fraud signal, and amounts are
  genuine. RobustScaler (median and IQR) keeps the tails from compressing the bulk of each feature.
- **Features:** the 28 PCA components, `Amount`, `log_amount`, `hour_of_day` (from `Time`; fraud is
  about 5x as common between 1 am and 6 am), and `is_zero_amount` (zero-amount verification
  charges are 8x as common among frauds). Raw `Time` is dropped, because a two-day counter would only let a model
  memorise when this sample's fraud bursts happened.
- **PCA analysis:**
  - The V components are uncorrelated (max |r| 0.04), with variances decreasing from V1 to V28.
  - The most fraud-relevant components (V17, V14, V12, V10) are mid-ranked by variance, so classic
    PCA truncation (keep the top-k by variance) would discard signal. The notebook measures this.
  - All 28 are kept.
- **Imbalance:** class weights (`balanced`; XGBoost `scale_pos_weight` = 599), SMOTE to 1:10 in the
  training fold, threshold tuning for every model, and an unsupervised Isolation Forest.
- **Tuning:** Grid / RandomizedSearchCV on PR-AUC, stratified 3-fold, on a 100,000-row stratified
  subsample of the training set.
- **Threshold and CV:** stratified 5-fold out-of-fold predictions on the full training set (227,000
  rows, 378 frauds). Each model's threshold minimises expected cost: a missed fraud costs €141 (average
  fraud €116 + €25 handling) and a false alarm €10.
- **Selection rule:** the simplest model within one standard error of the best CV PR-AUC.
- **Seeds:** `RANDOM_STATE = 42` throughout.

## Results
5-fold CV on the training set (226,980 transactions, 378 frauds) and the untouched test set (56,746
transactions, 95 frauds). Thresholds are cost-tuned on out-of-fold predictions; test metrics are at
those thresholds.

| Model | CV PR-AUC | CV SD | Threshold | Precision | Recall | F1 | PR-AUC | ROC-AUC | Missed / false alarms |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression (class weights) | 0.745 | 0.034 | 0.977 | 0.560 | 0.789 | 0.655 | 0.682 | 0.966 | 20 / 59 |
| Logistic Regression (SMOTE) | 0.749 | 0.031 | 0.518 | 0.682 | 0.789 | 0.732 | 0.684 | 0.956 | 20 / 35 |
| Random Forest (class weights) | 0.835 | 0.038 | 0.095 | 0.815 | 0.789 | 0.802 | 0.804 | 0.938 | 20 / 17 |
| **XGBoost (class weights)** (selected) | 0.844 | 0.032 | 0.297 | 0.743 | 0.821 | 0.780 | **0.825** | 0.970 | **17 / 27** |
| XGBoost (SMOTE) | 0.852 | 0.032 | 0.615 | 0.913 | 0.768 | 0.834 | 0.808 | 0.974 | 22 / 7 |
| Isolation Forest (unsupervised) | 0.248 | 0.026 | 0.376 | 0.187 | 0.558 | 0.280 | 0.183 | 0.946 | 42 / 230 |

The no-skill PR-AUC is 0.0017 (the fraud rate). Figures in `reports/figures/`: PR and ROC curves,
confusion matrices, threshold trade-off, learning curves, permutation and gain importance, and the PCA
analysis.

## Key findings
1. **Tree ensembles win clearly** on PR-AUC (0.83-0.85 CV) over logistic regression (0.75). Fraud lives
   in non-linear regions of the component space.
2. **SMOTE vs class weights is a wash in ranking quality** (differences within fold noise for both LR
   and XGBoost). SMOTE mostly moves the scores, so the threshold must be re-tuned after resampling.
   Threshold tuning matters more than the resampling choice.
3. **PR curves and ROC curves disagree.** ROC ranks logistic regression (0.966) above the random forest
   (0.938) and makes the Isolation Forest look good (0.946). PR-AUC reverses the first ranking
   (0.682 vs 0.804) and exposes the Isolation Forest (0.183). At 0.17% prevalence, ROC hides the false
   alarms that investigators actually handle.
4. **Unsupervised detection works only partly:** Isolation Forest, trained without labels, gives a
   100-fold lift over random but catches 56% of frauds at 19% precision. It is useful as a fallback
   for new fraud patterns, not as the main model.
5. **V14, V4, V12 and V10 carry most of the signal** (permutation importance; V14 alone accounts for 0.21
   of the PR-AUC). These are the components where frauds sit in the extreme tails, which is why
   outliers were kept.
6. **PCA analysis:** the components are uncorrelated and variance-ordered, but variance does not equal
   fraud relevance. Keeping the first 10 components (65% of variance) drops a
   linear model's CV PR-AUC to 0.53; the 10 most fraud-correlated components keep 0.72, and V17 + V14
   alone give 0.68. Unsupervised dimensionality reduction would discard the fraud signal, so all 28 are kept.
7. **Learning curves:** XGBoost fits training data perfectly, and its validation PR-AUC is still rising
   (0.70 -> 0.84 from 13 to 130 training frauds), so more labelled fraud would help. Logistic
   regression has plateaued (high bias).

## Cost of false positives vs false negatives
- **False negative (missed fraud):** the fraudulent amount is lost (charge-back) plus handling,
  assumed €25. It is expensive per case and discovered late, by the cardholder.
- **False positive (false alarm):** an analyst review and a declined or delayed genuine purchase,
  assumed €10. It is cheap per case, but it comes in volume, and repeated false declines push customers
  to other cards.
- With the average fraud at €116, **one missed fraud costs about 14 false alarms** (€141 vs €10). The
  threshold is chosen to minimise this expected cost on out-of-fold training predictions, not to
  maximise F1.
- **On the test set** (95 frauds), at average miss cost:
  - The selected XGBoost costs about €2.7k (17 missed, 27 false alarms).
  - XGBoost with SMOTE costs about €3.2k (22 missed, 7 false alarms); its higher precision does not pay
    for 5 more misses.
  - Approving everything costs about €13.4k.
  - **With each missed fraud's actual amount**, the selected model costs €4,027 against €17,141 for
    approving everything (a 77% saving). Its cost-tuned threshold also beats the default 0.5 (€4,383)
    and even the F1-optimal threshold chosen in hindsight on the test labels (€4,302).
- If false alarms are more expensive (outright declines rather than reviews), raise `FP_COST`: the
  threshold rises and the model trades recall for precision.

## Model selection
**XGBoost with class weights** (360 trees, depth 3, learning rate 0.14), threshold 0.297:
- **Metric:** CV PR-AUC 0.844, within one standard error of the best (XGBoost + SMOTE, 0.852). The
  one-SE rule prefers the configuration without a resampling step. It has the best test PR-AUC (0.825)
  and recall (82%).
- **Business cost:** the lowest expected cost on the test set among the six models. It trains in about
  4 s and scores about 1.4 ms per 1,000 transactions.
- **Honest limits:** 18% of test frauds are still missed. With 95 test frauds, ±4 points of recall is
  noise; the data spans two days, so temporal drift is untested.

## Deployment
The bundle `models/fraud_model.joblib` holds the whole Pipeline (no SMOTE at inference), the cost-tuned
threshold and the input schema.

**Command line**
```bash
python -m src.predict --input data/sample/example_input.json
```
Output for the example, a test-set fraud of €76.94 (V14 = -3.8, V17 = -5.2):
```json
{"prediction": 1, "label": "fraud", "risk_score": 0.99968, "threshold": 0.29658, "model": "XGBoost (class weights)", "warnings": []}
```

- Required fields: `Amount` and `V1`-`V28`; `Time` is optional.
- Non-numeric, boolean or infinite values, missing required fields and malformed JSON are rejected with
  exit code 1 and a JSON error. Out-of-range values produce warnings.
- `risk_score` ranks transactions but is **not a calibrated probability**: class weighting and SMOTE
  inflate it. Compare it with the returned threshold, or recalibrate with `CalibratedClassifierCV`
  if probabilities are needed.

**Python (real-time scoring service or batch job)**
```python
from src.predict import load_model, predict_record
bundle = load_model()                 # load once at start-up
result = predict_record(transaction_dict, bundle)
```
For real-time use, wrap `predict_record` in a FastAPI/Flask handler that loads the bundle once.
A single call takes about 10-20 ms, mostly pandas overhead; batch scoring runs at about 1.4 ms per
1,000 transactions. Both fit a card-authorisation budget.
`python -m src.train` rebuilds everything deterministically.

## Assumptions and limitations
- **Costs are illustrative** (`config.py`: €10 per false alarm, the fraud amount plus €25 per miss).
  With an issuer's real figures, change `FP_COST` / `FN_FIXED_COST` and retrain; the threshold moves
  accordingly.
- **Two days of data, random split.** Fraud patterns drift. In production, validate on a later time
  window and retrain regularly; the learning curves suggest that more frauds would still help.
- **Small positive class:** the test set holds 95 frauds, so each one is about 1 point of recall. CV
  fold SDs (about 0.03 PR-AUC) are the honest error bars.
- **Anonymised features:** V1-V28 cannot be interpreted as business variables. Importance statements
  are about components, not about merchant or customer attributes.

## Author and licence
Built by [SamAriyoolaa](https://github.com/SamAriyoolaa). Released under the MIT License (see
`LICENSE`).

Other projects in this series:
- [Customer churn prediction](https://github.com/SamAriyoolaa/customer-churn-prediction)
- [House price prediction](https://github.com/SamAriyoolaa/house-price-prediction)
- [Loan default prediction](https://github.com/SamAriyoolaa/loan-default-prediction)
- [ml-toolkit](https://github.com/SamAriyoolaa/ml-toolkit): the shared helpers these projects install
