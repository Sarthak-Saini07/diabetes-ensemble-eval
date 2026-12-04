# diabetes-ensemble-eval

Leak-free, reproducible preprocessing and evaluation framework for **CDC Diabetes Health Indicators (BRFSS 2015)**, implementing the audit findings (Section III-C, Table II), methodological safeguards (Section IX, Table IV), and evaluation protocol (Figure 2, Section VI-B) from the review manuscript:

> *An Optimized Ensemble Machine Learning Framework for Early Diabetes Risk Prediction: A Critical Review*

---

## Repository Contents

- `Final_IEEE_Review_Paper_IEEE (1) (1) (2).docx`: Review manuscript specifying the problem definition, dataset audit, and evaluation protocol.
- `dataset.zip` & extracted CSV files:
  - `diabetes_binary_health_indicators_BRFSS2015.csv` (Primary natural-prevalence binary benchmark: `253,680 × 22`)
  - `diabetes_binary_5050split_health_indicators_BRFSS2015.csv` (Pre-balanced 50/50 subsample: `70,692 × 22`; the pipeline refuses it by default)
  - `diabetes_012_health_indicators_BRFSS2015.csv` (Three-class file: `0` = No diabetes, `1` = Prediabetes, `2` = Diabetes; used to verify the binary target coding)
- `pipeline.py`: Schema validation, target-coding check, data audit, stratified split, in-fold `imblearn` preprocessing & CV baseline evaluator, and Parquet exporter.
- `processed_data/`: Splits from the file as distributed (`--duplicates keep`, the default).
- `processed_data_group/`: Duplicate-aware splits (`--duplicates group`): all rows kept, identical records never split across train and test. **Recommended for model experiments.**
- `processed_data_dedup/`: Splits after dropping exact duplicates (`--duplicates drop`), for the Table IV sensitivity analysis.

Each split folder contains `X_train/X_test/y_train/y_test.parquet`, `train_row_index.parquet` / `test_row_index.parquet` (original 0-based CSV row numbers, aligned with the exported rows) and `manifest.json` (settings, scaler parameters, column order, audit, leakage checks, CV results and package versions).

Exported feature columns are ordered `BMI, MentHlth, PhysHlth` (standardised with training-set statistics) followed by the 18 binary/ordinal features unchanged; the exact order is in `manifest.json`.

---

## Data Integrity Audit Summary (Natural-Prevalence Binary File)

| Audit Metric | Observed Value |
| :--- | :--- |
| Dimensions (`rows × cols`) | `253,680 × 22` (`Diabetes_binary` + 21 features) |
| Schema & value ranges | All integer-coded and within documented ranges (BMI 12–98, GenHlth 1–5, MentHlth/PhysHlth 0–30, Age 1–13, Education 1–6, Income 1–8, others 0/1) |
| Missing values | `0` |
| Class `0` (No diabetes or prediabetes) | `218,334` (`86.07%`) |
| Class `1` (Diabetes only) | `35,346` (`13.93%`) |
| Target coding check | Binary class `1` equals three-class class `2` row by row; all `4,631` prediabetes rows are coded `0` |
| Exact duplicate rows | `24,206` (`9.54%`) — Class `0`: `23,957`, Class `1`: `249` |
| Ambiguous feature patterns (`>1` label) | `1,566` patterns (`5,218` rows, `2.06%`) |

---

## Leakage-Safe Protocol (Figure 2)

1. **Validate first:** the pipeline stops if columns, integer coding or value ranges differ from Section III-C, if the input is the pre-balanced 50/50 file (> 40% positives), or if the binary target does not match the three-class file.
2. **Stratified Split First (`test_size=0.2`, `random_state=42`):** Locks away `X_test`/`y_test` at natural prevalence before any fitting or resampling.
3. **In-Fold Preprocessing (`imblearn.pipeline.Pipeline`):**
   - `ColumnTransformer` fits `StandardScaler` on `BMI`, `MentHlth`, `PhysHlth` inside each training fold and passes the 18 binary/ordinal survey features through unchanged.
   - Optional imbalance handling (`class_weight='balanced'`, `RandomUnderSampler` or `SMOTENC`) runs strictly inside CV training folds; validation folds and the test set stay at natural prevalence.
   - Fold indices are computed once and shared by every configuration, so configurations are compared on identical folds.
4. **Duplicate handling (`--duplicates`):**
   - `keep` (default): the file as distributed. With a random split, **6,375 test rows (12.57%) have an identical copy in the training set**, and copies also straddle CV folds.
   - `group`: keeps all `253,680` rows but assigns every identical feature vector to one side (`StratifiedGroupKFold` for the test split and for CV). Zero test rows share a feature vector with training; prevalence stays `13.93%`.
   - `drop`: removes the `24,206` exact duplicates before splitting (`229,474 × 22`, `15.29%` positives). This changes the population as well as removing overlap, so treat it as a sensitivity analysis.

---

## Baseline 5-Fold CV Metrics (training set only, mean ± SD)

**`--duplicates keep` (default, file as distributed)**

| In-Fold Pipeline | Recall | Balanced Acc | ROC-AUC | PR-AUC | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `LR (Natural, unweighted)` | `0.1582 ± 0.0072` | `0.5682 ± 0.0034` | `0.8228 ± 0.0015` | `0.4075 ± 0.0049` | `0.0989 ± 0.0003` |
| `LR (In-fold class_weight='balanced')` | `0.7657 ± 0.0021` | `0.7461 ± 0.0011` | `0.8233 ± 0.0016` | `0.4060 ± 0.0046` | `0.1765 ± 0.0008` |
| `LR + In-fold RandomUnderSampler` | `0.7666 ± 0.0022` | `0.7464 ± 0.0011` | `0.8233 ± 0.0017` | `0.4060 ± 0.0046` | `0.1768 ± 0.0008` |
| `LR + In-fold SMOTENC` | `0.7393 ± 0.0049` | `0.7365 ± 0.0024` | `0.8115 ± 0.0028` | `0.3905 ± 0.0053` | `0.1737 ± 0.0012` |

**`--duplicates group` (recommended)**

| In-Fold Pipeline | Recall | Balanced Acc | ROC-AUC | PR-AUC | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `LR (Natural, unweighted)` | `0.1535 ± 0.0031` | `0.5659 ± 0.0020` | `0.8217 ± 0.0026` | `0.4045 ± 0.0055` | `0.0991 ± 0.0006` |
| `LR (In-fold class_weight='balanced')` | `0.7640 ± 0.0049` | `0.7446 ± 0.0038` | `0.8222 ± 0.0024` | `0.4030 ± 0.0050` | `0.1771 ± 0.0012` |
| `LR + In-fold RandomUnderSampler` | `0.7646 ± 0.0040` | `0.7446 ± 0.0034` | `0.8220 ± 0.0027` | `0.4026 ± 0.0056` | `0.1775 ± 0.0011` |

**`--duplicates drop` (sensitivity)**

| In-Fold Pipeline | Recall | Balanced Acc | ROC-AUC | PR-AUC | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `LR (Natural, unweighted)` | `0.1483 ± 0.0042` | `0.5627 ± 0.0021` | `0.8062 ± 0.0010` | `0.4056 ± 0.0059` | `0.1083 ± 0.0004` |
| `LR (In-fold class_weight='balanced')` | `0.7540 ± 0.0076` | `0.7324 ± 0.0024` | `0.8067 ± 0.0011` | `0.4041 ± 0.0059` | `0.1840 ± 0.0011` |
| `LR + In-fold RandomUnderSampler` | `0.7547 ± 0.0069` | `0.7325 ± 0.0024` | `0.8066 ± 0.0011` | `0.4041 ± 0.0058` | `0.1842 ± 0.0010` |

Notes:
- Keeping duplicates split across folds inflates ROC-AUC only slightly for logistic regression (`0.8228` vs `0.8217` with grouping); flexible models that can memorise records may gain more, so use `group` splits for ensemble experiments.
- The larger drop under `drop` reflects a different population (most removed copies are negatives), not leakage alone.
- Class weighting and resampling push predicted probabilities towards 50%, so their Brier scores measure miscalibration at natural prevalence. Recalibrate before comparing calibration.
- Metrics were produced with the exact versions pinned in `requirements.txt` (Python 3.13); other versions can change the fourth decimal place.

---

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# File as distributed (exports to ./processed_data/)
.venv/bin/python3 pipeline.py

# Duplicate-aware split, recommended for model experiments
.venv/bin/python3 pipeline.py --duplicates group --output-dir ./processed_data_group

# Duplicate sensitivity analysis (drops exact duplicates prior to split)
.venv/bin/python3 pipeline.py --duplicates drop --output-dir ./processed_data_dedup

# In-fold SMOTE-NC resampling inside CV folds
.venv/bin/python3 pipeline.py --resampler smote_nc
```

`--drop-duplicates` still works as an alias for `--duplicates drop`.
