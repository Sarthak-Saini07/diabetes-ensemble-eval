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
from dataclasses import dataclass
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
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from tabulate import tabulate

# ---------------------------------------------------------------------------
# Dataset Schema (Section III-C)
# ---------------------------------------------------------------------------
DEFAULT_DATA_PATH = Path("diabetes_binary_health_indicators_BRFSS2015.csv")
DEFAULT_OUTPUT_DIR = Path("processed_data")
TARGET_COL = "Diabetes_binary"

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
class LeakageReport:
    """Verification checks proving zero train/test leakage."""

    index_disjoint: bool
    row_conservation_ok: bool
    prevalence_preserved: bool
    scaler_matches_train_only: bool
    scaler_differs_from_full: bool
    test_not_resampled: bool
    exact_row_overlap_train_test: int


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
        cat_indices = list(
            range(len(SCALE_FEATURES), len(SCALE_FEATURES) + len(PASSTHROUGH_FEATURES))
        )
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


def split_dataset(
    df: pd.DataFrame,
    drop_duplicates: bool = False,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """
    Perform stratified train/test split BEFORE any feature scaling or resampling.
    Optionally drops exact duplicate rows prior to splitting (Table IV sensitivity).
    """
    working_df = df.drop_duplicates(keep="first").copy() if drop_duplicates else df.copy()
    X = working_df[SCALE_FEATURES + PASSTHROUGH_FEATURES]
    y = working_df[TARGET_COL].astype(np.int64)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    return X_train_raw, X_test_raw, y_train, y_test, working_df


def evaluate_in_fold_cv(
    X_train_raw: pd.DataFrame,
    y_train: pd.Series,
    resampler_name: str = "rus",
    class_weight: str | None = None,
    n_splits: int = 5,
    random_state: int = 42,
) -> list[dict[str, float]]:
    """
    Run Stratified K-Fold CV strictly on the training set.
    Scaling and resampling are fit only on each inner training fold and evaluated
    on the untouched, natural-prevalence validation fold.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_metrics: list[dict[str, float]] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(cv.split(X_train_raw, y_train), start=1):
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
    prevalence_preserved = abs(float(y_train.mean()) - float(y_test.mean())) < 1e-3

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

    # Quantify identical (X, y) records appearing across both train and test
    train_tuples = set(
        pd.concat([X_train_raw, y_train], axis=1).itertuples(index=False, name=None)
    )
    test_df_full = pd.concat([X_test_raw, y_test], axis=1)
    exact_row_overlap_train_test = int(
        sum(row in train_tuples for row in test_df_full.itertuples(index=False, name=None))
    )

    return LeakageReport(
        index_disjoint=index_disjoint,
        row_conservation_ok=row_conservation_ok,
        prevalence_preserved=prevalence_preserved,
        scaler_matches_train_only=scaler_matches_train_only,
        scaler_differs_from_full=scaler_differs_from_full,
        test_not_resampled=test_not_resampled,
        exact_row_overlap_train_test=exact_row_overlap_train_test,
    )


def export_splits(
    X_train_proc: pd.DataFrame,
    X_test_proc: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    output_dir: Path,
) -> None:
    """Export leak-free preprocessed train/test splits to Parquet files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    X_train_proc.to_parquet(output_dir / "X_train.parquet", index=False)
    X_test_proc.to_parquet(output_dir / "X_test.parquet", index=False)
    y_train.to_frame(name=TARGET_COL).to_parquet(output_dir / "y_train.parquet", index=False)
    y_test.to_frame(name=TARGET_COL).to_parquet(output_dir / "y_test.parquet", index=False)


def print_summary(
    audit: AuditReport,
    working_df: pd.DataFrame,
    X_train_proc: pd.DataFrame,
    X_test_proc: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    leakage: LeakageReport,
    cv_results: dict[str, list[dict[str, float]]],
    drop_duplicates: bool,
    output_dir: Path,
) -> None:
    """Print terminal summary tables for audit, splits, leakage verification, and CV metrics."""
    print("\n" + "=" * 78)
    print("STEP 1: DATA INTEGRITY AUDIT (Section III-C & Table II)")
    print("=" * 78)
    audit_rows = [
        ["Dimensions (rows x cols)", f"{audit.n_rows:,} x {audit.n_cols} (1 target + {audit.n_features} features)"],
        ["Missing values", f"{audit.missing_values:,}"],
        [
            "Class 0 (No diabetes / prediabetes)",
            f"{audit.class_counts[0]:,} ({audit.class_pcts[0]:.2f}%)",
        ],
        [
            "Class 1 (Diabetes only)",
            f"{audit.class_counts[1]:,} ({audit.class_pcts[1]:.2f}%)",
        ],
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
    print(f"STEP 2: SPLIT & SHAPE SUMMARY (--drop-duplicates={drop_duplicates})")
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
    leak_rows = [
        ["Train/Test indices strictly disjoint", "PASS" if leakage.index_disjoint else "FAIL"],
        ["Row conservation (train + test == active)", "PASS" if leakage.row_conservation_ok else "FAIL"],
        ["Natural prevalence preserved in locked test", "PASS" if leakage.prevalence_preserved else "FAIL"],
        ["StandardScaler fit solely on X_train", "PASS" if leakage.scaler_matches_train_only else "FAIL"],
        ["StandardScaler differs from full-dataset stats", "PASS" if leakage.scaler_differs_from_full else "FAIL"],
        ["Locked test set untouched by resampling", "PASS" if leakage.test_not_resampled else "FAIL"],
        [
            "Identical (X, y) records across train/test",
            f"{leakage.exact_row_overlap_train_test:,} rows"
            + (" (0 exact duplicates)" if drop_duplicates else " (due to natural duplicates; test with --drop-duplicates)"),
        ],
    ]
    print(tabulate(leak_rows, headers=["Verification Check", "Status"], tablefmt="github"))

    print("\n" + "=" * 78)
    print("STEP 3: IN-FOLD 5-FOLD STRATIFIED CV BASELINE METRICS (Section VI-B)")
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
    print(f"\nExported Parquet splits to: {output_dir.resolve()}/")


def parse_args() -> argparse.Namespace:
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
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to export Parquet splits (default: ./processed_data)",
    )
    parser.add_argument(
        "--drop-duplicates",
        action="store_true",
        help="Drop exact duplicate rows prior to stratified splitting (Table IV sensitivity).",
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.data_path)

    # Step 1: Audit
    audit = run_data_audit(df, target_col=TARGET_COL)

    # Step 2.1 & 2.3: Stratified Split First (+ optional duplicate removal)
    X_train_raw, X_test_raw, y_train, y_test, working_df = split_dataset(
        df,
        drop_duplicates=args.drop_duplicates,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    # Step 2.2: In-fold Stratified K-Fold CV on X_train_raw ONLY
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

    cv_results: dict[str, list[dict[str, float]]] = {}
    for label, res_name, cw in cv_configs:
        cv_results[label] = evaluate_in_fold_cv(
            X_train_raw,
            y_train,
            resampler_name=res_name,
            class_weight=cw,
            n_splits=args.n_splits,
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

    # Guardrail: abort export if any hard leakage assertion fails
    assert leakage.index_disjoint, "Leakage check failed: train/test indices overlap!"
    assert leakage.row_conservation_ok, "Leakage check failed: row count mismatch!"
    assert leakage.scaler_matches_train_only, "Leakage check failed: scaler did not fit solely on X_train!"
    assert leakage.scaler_differs_from_full, "Leakage check failed: scaler matches full dataset!"
    assert leakage.test_not_resampled, "Leakage check failed: test set size altered!"

    export_splits(X_train_proc, X_test_proc, y_train, y_test, args.output_dir)

    print_summary(
        audit=audit,
        working_df=working_df,
        X_train_proc=X_train_proc,
        X_test_proc=X_test_proc,
        y_train=y_train,
        y_test=y_test,
        leakage=leakage,
        cv_results=cv_results,
        drop_duplicates=args.drop_duplicates,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()

