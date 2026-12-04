#!/usr/bin/env python3
"""
Leak-free, reproducible preprocessing and baseline evaluation pipeline for the
CDC Diabetes Health Indicators (BRFSS 2015) dataset.

Implements the audit findings (Section III-C, Table II), pitfalls mitigation
(Section IX, Table IV), and leakage-safe evaluation protocol (Figure 2,
Section VI-B) from:
  "An Optimized Ensemble Machine Learning Framework for Early Diabetes Risk
   Prediction: A Critical Review"
"""

from __future__ import annotations

import argparse
import json
import platform
from dataclasses import asdict, dataclass
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from tabulate import tabulate

# ---------------------------------------------------------------------------
# Dataset Schema (Section III-C)
# ---------------------------------------------------------------------------
DEFAULT_DATA_PATH = Path("diabetes_binary_health_indicators_BRFSS2015.csv")
DEFAULT_THREE_CLASS_NAME = "diabetes_012_health_indicators_BRFSS2015.csv"
DEFAULT_OUTPUT_DIR = Path("processed_data")
TARGET_COL = "Diabetes_binary"
THREE_CLASS_TARGET_COL = "Diabetes_012"

# 3 continuous / discrete count features -> StandardScaler inside training fold
SCALE_FEATURES: list[str] = ["BMI", "MentHlth", "PhysHlth"]

# 14 binary yes/no indicators + 4 ordinal survey codes -> passthrough
BINARY_FEATURES: list[str] = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "DiffWalk",
    "Sex",
]
ORDINAL_FEATURES: list[str] = ["GenHlth", "Age", "Education", "Income"]
PASSTHROUGH_FEATURES: list[str] = BINARY_FEATURES + ORDINAL_FEATURES
ALL_FEATURES: list[str] = SCALE_FEATURES + PASSTHROUGH_FEATURES

# Documented value domains (Section III-C): inclusive (min, max), all integer-coded
VALUE_DOMAINS: dict[str, tuple[int, int]] = {
    TARGET_COL: (0, 1),
    **{c: (0, 1) for c in BINARY_FEATURES},
    "BMI": (12, 98),
    "GenHlth": (1, 5),
    "MentHlth": (0, 30),
    "PhysHlth": (0, 30),
    "Age": (1, 13),
    "Education": (1, 6),
    "Income": (1, 8),
}

# Guard against accidentally evaluating on the pre-balanced 50/50 file (Table IV)
MAX_NATURAL_PREVALENCE = 0.40

DUPLICATE_STRATEGIES = ("keep", "drop", "group")


@dataclass(frozen=True)
class AuditReport:
    """Summary of Step 1 data integrity audit aligned with Table II."""

    n_rows: int
    n_cols: int
    n_features: int
    missing_values: int
    class_counts: dict[int, int]
    class_pcts: dict[int, float]
    n_duplicates: int
    dup_pct: float
    dup_class_counts: dict[int, int]
    n_ambiguous_patterns: int
    n_ambiguous_rows: int
    ambiguous_pct: float


@dataclass(frozen=True)
class TargetCodingReport:
    """Row-by-row check of the binary target against the three-class file (Table IV, row 1)."""

    status: str  # PASS / FAIL / SKIPPED
    detail: str


@dataclass(frozen=True)
class LeakageReport:
    """Verification checks proving zero train/test leakage."""

    index_disjoint: bool
    row_conservation_ok: bool
    prevalence_preserved: bool
    scaler_matches_train_only: bool
    scaler_differs_from_full: bool
    test_not_resampled: bool
    exact_row_overlap_train_test: int
    feature_vector_overlap_train_test: int


# ---------------------------------------------------------------------------
# Step 0: schema validation and target coding
# ---------------------------------------------------------------------------
def validate_schema(df: pd.DataFrame, target_col: str = TARGET_COL) -> None:
    """Fail fast if columns, integer coding or value ranges differ from Section III-C."""
    if target_col not in df.columns:
        if THREE_CLASS_TARGET_COL in df.columns:
            raise ValueError(
                f"'{target_col}' not found: this looks like the three-class file. "
                "Pass diabetes_binary_health_indicators_BRFSS2015.csv as --data-path."
            )
        raise ValueError(f"Target column '{target_col}' not found in input data.")

    missing_cols = [c for c in ALL_FEATURES if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in ALL_FEATURES + [target_col]]
    problems: list[str] = []
    if missing_cols:
        problems.append(f"missing feature columns: {missing_cols}")
    if extra_cols:
        problems.append(f"unexpected columns: {extra_cols}")

    for col, (lo, hi) in VALUE_DOMAINS.items():
        if col not in df.columns:
            continue
        s = df[col]
        if not pd.api.types.is_numeric_dtype(s):
            problems.append(f"{col}: non-numeric dtype {s.dtype}")
            continue
        if s.isna().any():
            continue  # reported by the audit as missing values
        if not np.all(np.mod(s.to_numpy(), 1) == 0):
            problems.append(f"{col}: non-integer values present")
        if s.min() < lo or s.max() > hi:
            problems.append(f"{col}: values outside [{lo}, {hi}] (observed {s.min():g}–{s.max():g})")

    if problems:
        raise ValueError("Schema validation failed:\n  - " + "\n  - ".join(problems))

    prevalence = float(df[target_col].mean())
    if prevalence > MAX_NATURAL_PREVALENCE:
        raise ValueError(
            f"Positive prevalence is {prevalence:.2%}, which looks like the pre-balanced "
            "50/50 file. Table IV requires evaluation at natural prevalence; use the "
            "natural-prevalence binary file (or pass --allow-balanced-input to override)."
        )


def check_target_coding(df: pd.DataFrame, three_class_path: Path | None) -> TargetCodingReport:
    """Confirm binary class 1 == three-class class 2 row by row, and prediabetes is coded 0."""
    if three_class_path is None or not three_class_path.exists():
        return TargetCodingReport("SKIPPED", "three-class file not found")
    tri = pd.read_csv(three_class_path)
    if THREE_CLASS_TARGET_COL not in tri.columns or len(tri) != len(df):
        return TargetCodingReport("FAIL", "three-class file has a different shape or target column")
    if not df[ALL_FEATURES].reset_index(drop=True).equals(tri[ALL_FEATURES].reset_index(drop=True)):
        return TargetCodingReport("FAIL", "feature rows differ from the three-class file")
    pos_is_diabetes = bool(((df[TARGET_COL] == 1).to_numpy() == (tri[THREE_CLASS_TARGET_COL] == 2).to_numpy()).all())
    prediabetes_coded = df.loc[tri[THREE_CLASS_TARGET_COL].to_numpy() == 1, TARGET_COL].unique().tolist()
    if pos_is_diabetes and prediabetes_coded in ([0], [0.0], []):
        n_pre = int((tri[THREE_CLASS_TARGET_COL] == 1).sum())
        return TargetCodingReport(
            "PASS", f"class 1 = diabetes only; {n_pre:,} prediabetes rows are coded 0"
        )
    return TargetCodingReport("FAIL", "binary class 1 does not match three-class class 2")


# ---------------------------------------------------------------------------
# Step 1: audit
# ---------------------------------------------------------------------------
def run_data_audit(df: pd.DataFrame, target_col: str = TARGET_COL) -> AuditReport:
    """Verify dimensions, class balance, missing values, duplicates, and label conflicts."""
    features = [c for c in df.columns if c != target_col]
    n_rows, n_cols = df.shape
    missing_values = int(df.isna().sum().sum())

    vc = df[target_col].value_counts().sort_index()
    class_counts = {int(k): int(v) for k, v in vc.items()}
    class_pcts = {int(k): round(float(v) / n_rows * 100.0, 2) for k, v in vc.items()}

    dup_mask = df.duplicated(keep="first")
    n_duplicates = int(dup_mask.sum())
    dup_pct = round(n_duplicates / n_rows * 100.0, 2)
    dup_vc = df.loc[dup_mask, target_col].value_counts().sort_index()
    dup_class_counts = {int(k): int(v) for k, v in dup_vc.items()}

    # Identical feature vectors mapped to > 1 distinct target value
    label_nunique = df.groupby(features, sort=False)[target_col].transform("nunique")
    ambiguous_df = df.loc[label_nunique > 1]
    n_ambiguous_rows = int(len(ambiguous_df))
    n_ambiguous_patterns = int(len(ambiguous_df.drop_duplicates(subset=features)))
    ambiguous_pct = round(n_ambiguous_rows / n_rows * 100.0, 2)

    return AuditReport(
        n_rows=n_rows,
        n_cols=n_cols,
        n_features=len(features),
        missing_values=missing_values,
        class_counts=class_counts,
        class_pcts=class_pcts,
        n_duplicates=n_duplicates,
        dup_pct=dup_pct,
        dup_class_counts=dup_class_counts,
        n_ambiguous_patterns=n_ambiguous_patterns,
        n_ambiguous_rows=n_ambiguous_rows,
        ambiguous_pct=ambiguous_pct,
    )


# ---------------------------------------------------------------------------
# Step 2: preprocessing, split, in-fold CV
# ---------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    """Create ColumnTransformer scaling numeric counts and passing survey codes through."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("scale", StandardScaler(), SCALE_FEATURES),
            ("passthrough", "passthrough", PASSTHROUGH_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor


def build_cv_pipeline(
    resampler_name: str = "rus",
    class_weight: str | None = None,
    random_state: int = 42,
) -> ImbPipeline:
    """
    Construct an imbalanced-learn Pipeline executed strictly inside CV training folds.

    Steps follow Figure 2:
      1. ColumnTransformer (StandardScaler on BMI/MentHlth/PhysHlth, passthrough others)
      2. Optional in-fold imbalance handler (RandomUnderSampler or SMOTENC)
      3. Baseline classifier (LogisticRegression)
    """
    steps: list[tuple[str, Any]] = [("preprocessor", build_preprocessor())]

    if resampler_name == "rus":
        steps.append(("resampler", RandomUnderSampler(random_state=random_state)))
    elif resampler_name == "smote_nc":
        # Categorical indices correspond to PASSTHROUGH_FEATURES after ColumnTransformer
        cat_indices = list(range(len(SCALE_FEATURES), len(ALL_FEATURES)))
        steps.append(
            (
                "resampler",
                SMOTENC(categorical_features=cat_indices, random_state=random_state),
            )
        )
    elif resampler_name != "none":
        raise ValueError(f"Unsupported resampler: {resampler_name}")

    clf = LogisticRegression(
        max_iter=1000,
        class_weight=class_weight,
        random_state=random_state,
    )
    steps.append(("classifier", clf))
    return ImbPipeline(steps=steps)


def feature_vector_groups(X: pd.DataFrame) -> pd.Series:
    """Group id per row: identical feature vectors share one id (exact duplicates and label conflicts)."""
    groups = pd.Series(
        pd.util.hash_pandas_object(X[ALL_FEATURES], index=False).to_numpy(), index=X.index
    )
    n_unique_vectors = len(X[ALL_FEATURES].drop_duplicates())
    if groups.nunique() != n_unique_vectors:
        raise RuntimeError("Hash collision while building duplicate groups; cannot group safely.")
    return groups


def split_dataset(
    df: pd.DataFrame,
    duplicates: str = "keep",
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, pd.Series | None]:
    """
    Perform stratified train/test split BEFORE any feature scaling or resampling.

    duplicates:
      keep  - natural file as distributed (copies may fall on both sides of the split)
      drop  - drop exact duplicate rows before splitting (Table IV sensitivity)
      group - keep every row but send all copies of a feature vector to the same side
              (StratifiedGroupKFold), so no test record has an identical copy in train
    """
    if duplicates not in DUPLICATE_STRATEGIES:
        raise ValueError(f"Unsupported duplicate strategy: {duplicates}")

    working_df = df.drop_duplicates(keep="first").copy() if duplicates == "drop" else df.copy()
    X = working_df[ALL_FEATURES]
    y = working_df[TARGET_COL].astype(np.int64)

    if duplicates != "group":
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            stratify=y,
            random_state=random_state,
        )
        return X_train_raw, X_test_raw, y_train, y_test, working_df, None

    n_folds = round(1.0 / test_size)
    if n_folds < 2 or abs(1.0 / n_folds - test_size) > 1e-9:
        raise ValueError("--duplicates group needs --test-size equal to 1/k (e.g. 0.2, 0.25, 0.1).")
    groups = feature_vector_groups(X)
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    tr_idx, te_idx = next(splitter.split(X, y, groups))
    return (
        X.iloc[tr_idx],
        X.iloc[te_idx],
        y.iloc[tr_idx],
        y.iloc[te_idx],
        working_df,
        groups,
    )


def make_cv_folds(
    X_train_raw: pd.DataFrame,
    y_train: pd.Series,
    groups: pd.Series | None,
    n_splits: int = 5,
    random_state: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Fold indices computed once and shared by every configuration (group-aware if requested)."""
    if groups is None:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        return list(cv.split(X_train_raw, y_train))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(cv.split(X_train_raw, y_train, groups.loc[X_train_raw.index]))


def evaluate_in_fold_cv(
    X_train_raw: pd.DataFrame,
    y_train: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
    resampler_name: str = "rus",
    class_weight: str | None = None,
    random_state: int = 42,
) -> list[dict[str, float]]:
    """
    Run Stratified K-Fold CV strictly on the training set.
    Scaling and resampling are fit only on each inner training fold and evaluated
    on the untouched, natural-prevalence validation fold.
    """
    fold_metrics: list[dict[str, float]] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(folds, start=1):
        X_tr, y_tr = X_train_raw.iloc[tr_idx], y_train.iloc[tr_idx]
        X_val, y_val = X_train_raw.iloc[val_idx], y_train.iloc[val_idx]

        pipe = build_cv_pipeline(
            resampler_name=resampler_name,
            class_weight=class_weight,
            random_state=random_state,
        )
        pipe.fit(X_tr, y_tr)
        y_pred = pipe.predict(X_val)
        y_prob = pipe.predict_proba(X_val)[:, 1]

        fold_metrics.append(
            {
                "fold": float(fold_idx),
                "recall": float(recall_score(y_val, y_pred)),
                "balanced_accuracy": float(balanced_accuracy_score(y_val, y_pred)),
                "roc_auc": float(roc_auc_score(y_val, y_prob)),
                "pr_auc": float(average_precision_score(y_val, y_prob)),
                "brier_score": float(brier_score_loss(y_val, y_prob)),
            }
        )

    return fold_metrics


def verify_zero_leakage(
    working_df: pd.DataFrame,
    X_train_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    X_train_proc: pd.DataFrame,
    X_test_proc: pd.DataFrame,
    fitted_preprocessor: ColumnTransformer,
) -> LeakageReport:
    """Programmatically verify split disjointness, prevalence, and scaler provenance."""
    index_disjoint = set(X_train_raw.index).isdisjoint(set(X_test_raw.index))
    row_conservation_ok = (len(X_train_proc) + len(X_test_proc)) == len(working_df)
    active_prev = float(working_df[TARGET_COL].mean())
    prevalence_preserved = (
        abs(float(y_train.mean()) - active_prev) < 2e-3 and abs(float(y_test.mean()) - active_prev) < 2e-3
    )

    scaler: StandardScaler = fitted_preprocessor.named_transformers_["scale"]
    train_means = X_train_raw[SCALE_FEATURES].mean(axis=0).to_numpy()
    train_stds = X_train_raw[SCALE_FEATURES].std(axis=0, ddof=0).to_numpy()
    full_means = working_df[SCALE_FEATURES].mean(axis=0).to_numpy()

    scaler_matches_train_only = bool(
        np.allclose(scaler.mean_, train_means, atol=1e-12)
        and np.allclose(scaler.scale_, train_stds, atol=1e-12)
    )
    scaler_differs_from_full = not bool(np.allclose(scaler.mean_, full_means, atol=1e-12))
    test_not_resampled = len(X_test_proc) == len(X_test_raw) == len(y_test)

    # Identical (X, y) records, and identical feature vectors, appearing in both train and test
    train_xy = set(pd.concat([X_train_raw, y_train], axis=1).itertuples(index=False, name=None))
    exact_row_overlap_train_test = int(
        sum(row in train_xy for row in pd.concat([X_test_raw, y_test], axis=1).itertuples(index=False, name=None))
    )
    train_x = set(X_train_raw.itertuples(index=False, name=None))
    feature_vector_overlap_train_test = int(
        sum(row in train_x for row in X_test_raw.itertuples(index=False, name=None))
    )

    return LeakageReport(
        index_disjoint=index_disjoint,
        row_conservation_ok=row_conservation_ok,
        prevalence_preserved=prevalence_preserved,
        scaler_matches_train_only=scaler_matches_train_only,
        scaler_differs_from_full=scaler_differs_from_full,
        test_not_resampled=test_not_resampled,
        exact_row_overlap_train_test=exact_row_overlap_train_test,
        feature_vector_overlap_train_test=feature_vector_overlap_train_test,
    )


def enforce_leakage_guardrails(leakage: LeakageReport) -> None:
    """Abort export on any hard failure (explicit raises survive `python -O`)."""
    checks = {
        "train/test indices overlap": leakage.index_disjoint,
        "row count mismatch": leakage.row_conservation_ok,
        "class prevalence not preserved": leakage.prevalence_preserved,
        "scaler did not fit solely on X_train": leakage.scaler_matches_train_only,
        "scaler matches full dataset": leakage.scaler_differs_from_full,
        "test set size altered": leakage.test_not_resampled,
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise RuntimeError("Leakage check failed: " + "; ".join(failed))


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
def export_splits(
    X_train_proc: pd.DataFrame,
    X_test_proc: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    output_dir: Path,
    manifest: dict[str, Any],
) -> None:
    """Export leak-free preprocessed train/test splits to Parquet, plus a provenance manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    X_train_proc.to_parquet(output_dir / "X_train.parquet", index=False)
    X_test_proc.to_parquet(output_dir / "X_test.parquet", index=False)
    y_train.to_frame(name=TARGET_COL).to_parquet(output_dir / "y_train.parquet", index=False)
    y_test.to_frame(name=TARGET_COL).to_parquet(output_dir / "y_test.parquet", index=False)
    # Original CSV row numbers (0-based, header excluded), aligned with the exported rows
    pd.DataFrame({"row_index": manifest["_train_index"]}).to_parquet(output_dir / "train_row_index.parquet", index=False)
    pd.DataFrame({"row_index": manifest["_test_index"]}).to_parquet(output_dir / "test_row_index.parquet", index=False)
    slim = {k: v for k, v in manifest.items() if k not in ("_train_index", "_test_index")}
    (output_dir / "manifest.json").write_text(json.dumps(slim, indent=2))


def build_manifest(
    args: argparse.Namespace,
    audit: AuditReport,
    coding: TargetCodingReport,
    leakage: LeakageReport,
    preprocessor: ColumnTransformer,
    X_train_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    cv_results: dict[str, list[dict[str, float]]],
) -> dict[str, Any]:
    scaler: StandardScaler = preprocessor.named_transformers_["scale"]
    summary = {
        label: {m: [float(pd.Series([f[m] for f in folds]).mean()), float(pd.Series([f[m] for f in folds]).std())]
                for m in ("recall", "balanced_accuracy", "roc_auc", "pr_auc", "brier_score")}
        for label, folds in cv_results.items()
    }
    return {
        "data_path": str(args.data_path),
        "duplicates": args.duplicates,
        "test_size": args.test_size,
        "n_splits": args.n_splits,
        "random_state": args.random_state,
        "column_order": list(preprocessor.get_feature_names_out()),
        "scaled_features": SCALE_FEATURES,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "n_train": int(len(X_train_raw)),
        "n_test": int(len(X_test_raw)),
        "train_prevalence": float(y_train.mean()),
        "test_prevalence": float(y_test.mean()),
        "audit": asdict(audit),
        "target_coding": asdict(coding),
        "leakage": asdict(leakage),
        "cv_mean_std": summary,
        "versions": {
            "python": platform.python_version(),
            **{p: pkg_version(p) for p in ("numpy", "pandas", "scikit-learn", "imbalanced-learn", "pyarrow")},
        },
        "_train_index": [int(i) for i in X_train_raw.index],
        "_test_index": [int(i) for i in X_test_raw.index],
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def print_summary(
    audit: AuditReport,
    coding: TargetCodingReport,
    working_df: pd.DataFrame,
    X_train_proc: pd.DataFrame,
    X_test_proc: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    leakage: LeakageReport,
    cv_results: dict[str, list[dict[str, float]]],
    duplicates: str,
    output_dir: Path,
) -> None:
    """Print terminal summary tables for audit, splits, leakage verification, and CV metrics."""
    print("\n" + "=" * 78)
    print("STEP 1: DATA INTEGRITY AUDIT (Section III-C & Table II)")
    print("=" * 78)
    audit_rows = [
        ["Dimensions (rows x cols)", f"{audit.n_rows:,} x {audit.n_cols} (1 target + {audit.n_features} features)"],
        ["Schema & value ranges (Sec. III-C)", "PASS"],
        ["Missing values", f"{audit.missing_values:,}"],
        [
            "Class 0 (No diabetes or prediabetes)",
            f"{audit.class_counts[0]:,} ({audit.class_pcts[0]:.2f}%)",
        ],
        [
            "Class 1 (Diabetes only)",
            f"{audit.class_counts[1]:,} ({audit.class_pcts[1]:.2f}%)",
        ],
        ["Target coding vs three-class file", f"{coding.status} ({coding.detail})"],
        [
            "Exact duplicate rows",
            f"{audit.n_duplicates:,} ({audit.dup_pct:.2f}%) | Class 0: {audit.dup_class_counts.get(0, 0):,}, Class 1: {audit.dup_class_counts.get(1, 0):,}",
        ],
        [
            "Ambiguous feature patterns (>1 label)",
            f"{audit.n_ambiguous_patterns:,} patterns ({audit.n_ambiguous_rows:,} rows, {audit.ambiguous_pct:.2f}%)",
        ],
    ]
    print(tabulate(audit_rows, headers=["Audit Metric", "Observed Value"], tablefmt="github"))

    print("\n" + "=" * 78)
    print(f"STEP 2: SPLIT & SHAPE SUMMARY (--duplicates={duplicates})")
    print("=" * 78)
    shape_rows = [
        ["Raw input dataset", f"{audit.n_rows:,} x {audit.n_cols}", f"{audit.class_pcts[1]:.2f}%"],
        [
            "Post duplicate-handling dataset",
            f"{working_df.shape[0]:,} x {working_df.shape[1]}",
            f"{working_df[TARGET_COL].mean() * 100:.2f}%",
        ],
        [
            "X_train (exported, scaled on train only)",
            f"{X_train_proc.shape[0]:,} x {X_train_proc.shape[1]}",
            f"{y_train.mean() * 100:.2f}%",
        ],
        [
            "X_test (locked, transformed using train stats)",
            f"{X_test_proc.shape[0]:,} x {X_test_proc.shape[1]}",
            f"{y_test.mean() * 100:.2f}%",
        ],
    ]
    print(tabulate(shape_rows, headers=["Dataset Stage", "Shape", "Positive Rate"], tablefmt="github"))

    print("\n" + "=" * 78)
    print("LEAKAGE VERIFICATION CHECKS")
    print("=" * 78)
    n_test = len(X_test_proc)
    overlap_note = {
        "keep": " (natural duplicates; see --duplicates group/drop)",
        "drop": "",
        "group": "",
    }[duplicates]
    leak_rows = [
        ["Train/Test indices strictly disjoint", "PASS" if leakage.index_disjoint else "FAIL"],
        ["Row conservation (train + test == active)", "PASS" if leakage.row_conservation_ok else "FAIL"],
        ["Natural prevalence preserved in train and test", "PASS" if leakage.prevalence_preserved else "FAIL"],
        ["StandardScaler fit solely on X_train", "PASS" if leakage.scaler_matches_train_only else "FAIL"],
        ["StandardScaler differs from full-dataset stats", "PASS" if leakage.scaler_differs_from_full else "FAIL"],
        ["Locked test set untouched by resampling", "PASS" if leakage.test_not_resampled else "FAIL"],
        [
            "Test rows with identical (X, y) copy in train",
            f"{leakage.exact_row_overlap_train_test:,} ({leakage.exact_row_overlap_train_test / n_test:.2%} of test){overlap_note}",
        ],
        [
            "Test rows whose feature vector occurs in train",
            f"{leakage.feature_vector_overlap_train_test:,} ({leakage.feature_vector_overlap_train_test / n_test:.2%} of test)",
        ],
    ]
    print(tabulate(leak_rows, headers=["Verification Check", "Status"], tablefmt="github"))

    print("\n" + "=" * 78)
    cv_kind = "STRATIFIED GROUP" if duplicates == "group" else "STRATIFIED"
    print(f"STEP 3: IN-FOLD {cv_kind} K-FOLD CV BASELINE METRICS (Section VI-B)")
    print("=" * 78)
    metric_rows = []
    for label, folds in cv_results.items():
        df_m = pd.DataFrame(folds)
        metric_rows.append(
            [
                label,
                f"{df_m['recall'].mean():.4f} +/- {df_m['recall'].std():.4f}",
                f"{df_m['balanced_accuracy'].mean():.4f} +/- {df_m['balanced_accuracy'].std():.4f}",
                f"{df_m['roc_auc'].mean():.4f} +/- {df_m['roc_auc'].std():.4f}",
                f"{df_m['pr_auc'].mean():.4f} +/- {df_m['pr_auc'].std():.4f}",
                f"{df_m['brier_score'].mean():.4f} +/- {df_m['brier_score'].std():.4f}",
            ]
        )
    print(
        tabulate(
            metric_rows,
            headers=["In-Fold Pipeline", "Recall", "Balanced Acc", "ROC-AUC", "PR-AUC", "Brier Score"],
            tablefmt="github",
        )
    )
    print(
        "\nNote: class weighting and resampling shift predicted probabilities towards 50%, so their "
        "Brier scores reflect miscalibration at natural prevalence, not worse ranking; recalibrate "
        "before comparing calibration."
    )
    print(f"Exported Parquet splits and manifest.json to: {output_dir.resolve()}/")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Leak-free preprocessing & CV baseline pipeline for CDC BRFSS 2015 Diabetes data."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to diabetes_binary_health_indicators_BRFSS2015.csv",
    )
    parser.add_argument(
        "--three-class-path",
        type=Path,
        default=None,
        help=f"Path to {DEFAULT_THREE_CLASS_NAME} for the target-coding check "
        "(default: looked up next to --data-path; check is skipped if absent).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to export Parquet splits (default: ./processed_data)",
    )
    parser.add_argument(
        "--duplicates",
        choices=DUPLICATE_STRATEGIES,
        default="keep",
        help="keep: file as distributed; drop: remove exact duplicates before splitting (Table IV "
        "sensitivity); group: keep all rows but put identical feature vectors on one side of every split.",
    )
    parser.add_argument(
        "--drop-duplicates",
        action="store_true",
        help="Deprecated alias for --duplicates drop.",
    )
    parser.add_argument(
        "--allow-balanced-input",
        action="store_true",
        help="Allow input with > 40%% positives (e.g. the 50/50 file). Not recommended (Table IV).",
    )
    parser.add_argument(
        "--resampler",
        choices=["rus", "smote_nc", "none", "all_baselines"],
        default="all_baselines",
        help="In-fold imbalance strategy for CV evaluation (default: all_baselines runs none + balanced + rus).",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of Stratified K-Fold CV splits inside training data (default: 5).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data locked away as the test set (default: 0.2).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    args = parser.parse_args(argv)
    if args.drop_duplicates:
        if args.duplicates not in ("keep", "drop"):
            parser.error("--drop-duplicates conflicts with --duplicates " + args.duplicates)
        args.duplicates = "drop"
    if not 0.0 < args.test_size < 1.0:
        parser.error("--test-size must be between 0 and 1")
    if args.n_splits < 2:
        parser.error("--n-splits must be at least 2")
    if args.duplicates == "group":
        k = round(1.0 / args.test_size)
        if k < 2 or abs(1.0 / k - args.test_size) > 1e-9:
            parser.error("--duplicates group needs --test-size equal to 1/k (e.g. 0.2, 0.25, 0.1)")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    df = pd.read_csv(args.data_path)

    # Step 0: schema, value ranges, natural prevalence, target coding
    if args.allow_balanced_input:
        global MAX_NATURAL_PREVALENCE
        MAX_NATURAL_PREVALENCE = 1.0
    validate_schema(df, target_col=TARGET_COL)
    three_class_path = args.three_class_path or args.data_path.with_name(DEFAULT_THREE_CLASS_NAME)
    coding = check_target_coding(df, three_class_path)
    if coding.status == "FAIL":
        raise RuntimeError(f"Target coding check failed: {coding.detail}")

    # Step 1: Audit
    audit = run_data_audit(df, target_col=TARGET_COL)

    # Step 2.1 & 2.3: Stratified Split First (+ duplicate handling)
    X_train_raw, X_test_raw, y_train, y_test, working_df, groups = split_dataset(
        df,
        duplicates=args.duplicates,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    # Step 2.2: In-fold K-Fold CV on X_train_raw ONLY (fold indices shared by all configs)
    cv_configs: list[tuple[str, str, str | None]]
    if args.resampler == "all_baselines":
        cv_configs = [
            ("LR (Natural, unweighted)", "none", None),
            ("LR (In-fold class_weight='balanced')", "none", "balanced"),
            ("LR + In-fold RandomUnderSampler", "rus", None),
        ]
    elif args.resampler == "none":
        cv_configs = [("LR (Natural, unweighted)", "none", None)]
    elif args.resampler == "rus":
        cv_configs = [("LR + In-fold RandomUnderSampler", "rus", None)]
    else:
        cv_configs = [("LR + In-fold SMOTENC", "smote_nc", None)]

    folds = make_cv_folds(X_train_raw, y_train, groups, n_splits=args.n_splits, random_state=args.random_state)
    cv_results: dict[str, list[dict[str, float]]] = {}
    for label, res_name, cw in cv_configs:
        cv_results[label] = evaluate_in_fold_cv(
            X_train_raw,
            y_train,
            folds,
            resampler_name=res_name,
            class_weight=cw,
            random_state=args.random_state,
        )

    # Fit preprocessor strictly on X_train_raw to export clean, leak-free splits
    final_preprocessor = build_preprocessor()
    X_train_proc = final_preprocessor.fit_transform(X_train_raw)
    X_test_proc = final_preprocessor.transform(X_test_raw)

    leakage = verify_zero_leakage(
        working_df=working_df,
        X_train_raw=X_train_raw,
        X_test_raw=X_test_raw,
        y_train=y_train,
        y_test=y_test,
        X_train_proc=X_train_proc,
        X_test_proc=X_test_proc,
        fitted_preprocessor=final_preprocessor,
    )
    enforce_leakage_guardrails(leakage)

    manifest = build_manifest(
        args, audit, coding, leakage, final_preprocessor, X_train_raw, X_test_raw, y_train, y_test, cv_results
    )
    export_splits(X_train_proc, X_test_proc, y_train, y_test, args.output_dir, manifest)

    print_summary(
        audit=audit,
        coding=coding,
        working_df=working_df,
        X_train_proc=X_train_proc,
        X_test_proc=X_test_proc,
        y_train=y_train,
        y_test=y_test,
        leakage=leakage,
        cv_results=cv_results,
        duplicates=args.duplicates,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()