# diabetes-ensemble-eval

Leak-free, reproducible preprocessing and evaluation framework for **CDC Diabetes Health Indicators (BRFSS 2015)**, implementing the audit findings (Section III-C, Table II), methodological safeguards (Section IX, Table IV), and evaluation protocol (Figure 2, Section VI-B) from the review manuscript:

> *An Optimized Ensemble Machine Learning Framework for Early Diabetes Risk Prediction: A Critical Review*

---

## Repository Contents

- `Final_IEEE_Review_Paper_IEEE (1) (1) (2).docx`: Review manuscript specifying the problem definition, dataset audit, and evaluation protocol.
- `dataset.zip` & extracted CSV files:
  - `diabetes_binary_health_indicators_BRFSS2015.csv` (Primary natural-prevalence binary benchmark: `253,680 × 22`)
  - `diabetes_binary_5050split_health_indicators_BRFSS2015.csv` (Pre-balanced 50/50 subsample: `70,692 × 22`)
  - `diabetes_012_health_indicators_BRFSS2015.csv` (Three-class file: `0` = No diabetes, `1` = Prediabetes, `2` = Diabetes)
- `pipeline.py`: Leakage-safe data audit, stratified split, in-fold `imblearn` preprocessing & CV baseline evaluator, and Parquet exporter.
- `processed_data/`: Leak-free exported train/test Parquet splits (`X_train.parquet`, `X_test.parquet`, `y_train.parquet`, `y_test.parquet`).

---

## Data Integrity Audit Summary (Natural-Prevalence Binary File)

| Audit Metric | Observed Value |
| :--- | :--- |
| Dimensions (`rows × cols`) | `253,680 × 22` (`Diabetes_binary` + 21 features) |
| Missing values | `0` |
| Class `0` (No diabetes / prediabetes) | `218,334` (`86.07%`) |
| Class `1` (Diabetes only) | `35,346` (`13.93%`) |
| Exact duplicate rows | `24,206` (`9.54%`) — Class `0`: `23,957`, Class `1`: `249` |
| Ambiguous feature patterns (`>1` label) | `1,566` patterns (`5,218` rows, `2.06%`) |

---

## Leakage-Safe Protocol (Figure 2)

1. **Stratified Split First (`test_size=0.2`, `random_state=42`):** Locks away `X_test`/`y_test` (`50,736` rows at `13.93%` natural prevalence) before any fitting or resampling.
2. **In-Fold Preprocessing (`imblearn.pipeline.Pipeline`):**
   - `ColumnTransformer` fits `StandardScaler` on continuous/discrete count features (`BMI`, `MentHlth`, `PhysHlth`) inside each training fold and passes through the 18 binary/ordinal survey features unchanged.
   - Optional resampling (`RandomUnderSampler` or `SMOTENC`) runs strictly inside CV training folds; validation and test sets remain unbalanced at natural prevalence.
3. **Duplicate Sensitivity Branch (`--drop-duplicates`):** Drops all `24,206` exact duplicate rows prior to splitting (`229,474 × 22`, `15.29%` positive prevalence) to measure sensitivity per Table IV.

---

## Baseline 5-Fold Stratified CV Metrics (Natural Prevalence)

| In-Fold Pipeline | Recall | Balanced Acc | ROC-AUC | PR-AUC | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `LR (Natural, unweighted)` | `0.1581 ± 0.0075` | `0.5681 ± 0.0036` | `0.8228 ± 0.0015` | `0.4076 ± 0.0049` | `0.0989 ± 0.0003` |
| `LR (In-fold class_weight='balanced')` | `0.7658 ± 0.0021` | `0.7461 ± 0.0010` | `0.8233 ± 0.0016` | `0.4060 ± 0.0046` | `0.1765 ± 0.0008` |
| `LR + In-fold RandomUnderSampler` | `0.7667 ± 0.0020` | `0.7465 ± 0.0012` | `0.8233 ± 0.0017` | `0.4060 ± 0.0046` | `0.1768 ± 0.0008` |

---

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Primary natural-prevalence pipeline (exports to ./processed_data/)
.venv/bin/python3 pipeline.py

# Duplicate sensitivity analysis (drops exact duplicates prior to split)
.venv/bin/python3 pipeline.py --drop-duplicates --output-dir ./processed_data_dedup

# In-fold SMOTE-NC resampling inside CV folds
.venv/bin/python3 pipeline.py --resampler smote_nc
```
