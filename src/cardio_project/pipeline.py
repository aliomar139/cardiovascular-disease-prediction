"""Shared data preparation, model fitting, evaluation, and prediction functions."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_recall_fscore_support, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "data/raw/cardio.csv"
PREPARED_PATH = ROOT / "data/processed/cardio_clean.csv"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

# Model inputs exclude IDs, split metadata, and the target.
CONTINUOUS = ["age_years", "height", "weight", "ap_hi", "ap_lo", "bmi"]
ORDINAL = ["cholesterol", "gluc"]
CATEGORICAL = ["gender", "smoke", "alco", "active"]
BINARY = ["smoke", "alco", "active"]
FEATURES = CONTINUOUS + ORDINAL + ["gender"] + BINARY
SOURCE_COLUMNS = ["id", "age", "gender", "height", "weight", "ap_hi", "ap_lo",
                  "cholesterol", "gluc", "smoke", "alco", "active", "cardio"]
SOURCE_FEATURES = [c for c in SOURCE_COLUMNS if c not in ["id", "cardio"]]
CODES = {"gender": [1, 2], "cholesterol": [1, 2, 3], "gluc": [1, 2, 3],
         "smoke": [0, 1], "alco": [0, 1], "active": [0, 1]}
MODEL_NAMES = ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost", "CatBoost"]
MODEL_FILES = {"Logistic Regression": "logistic_regression.joblib",
               "Decision Tree": "decision_tree.joblib", "Random Forest": "random_forest.joblib",
               "XGBoost": "xgboost.joblib",
               "CatBoost": "catboost.cbm"}


def config():
    return json.loads((ROOT / "config/project.json").read_text(encoding="utf-8"))


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_raw():
    """Read the original CSV after checking its identity and columns."""
    if fingerprint(RAW_PATH) != config()["source_sha256"]:
        raise ValueError("The original CSV has changed. Check it before continuing.")
    raw = pd.read_csv(RAW_PATH, low_memory=False)
    raw.columns = raw.columns.str.strip()
    if raw.columns.duplicated().any() or set(raw.columns) != set(SOURCE_COLUMNS) or raw.empty:
        raise ValueError("Source schema is not the expected 13-column dataset.")
    return raw[SOURCE_COLUMNS].copy()


def prepare_data(raw):
    """Apply the fixed cleaning rules and add age, BMI, and split metadata."""
    numeric = raw.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    cleaned = numeric.copy()
    for column, allowed in CODES.items():
        cleaned.loc[numeric[column].notna() & ~numeric[column].isin(allowed), column] = np.nan
    for column in ["age", "height", "weight", "ap_hi", "ap_lo"]:
        cleaned.loc[numeric[column] <= 0, column] = np.nan
    # Both pressures are masked because the incorrect reading cannot be identified.
    inconsistent = (numeric.ap_hi > 0) & (numeric.ap_lo > 0) & (numeric.ap_lo >= numeric.ap_hi)
    cleaned.loc[inconsistent, ["ap_hi", "ap_lo"]] = np.nan
    invalid_id = numeric.id.isna() | (numeric.id < 0) | (numeric.id % 1 != 0)
    cleaned.loc[invalid_id, "id"] = np.nan
    # Screening bounds reflect project assumptions rather than clinical reference ranges.
    for column in ["ap_hi", "ap_lo"]:
        cleaned.loc[numeric[column] > 300, column] = np.nan
    for column, lower, upper in [("height", 120, 220), ("weight", 30, 300)]:
        cleaned.loc[numeric[column].notna() & ~numeric[column].between(lower, upper), column] = np.nan
    valid_label = numeric.cardio.isin([0, 1])
    cleaned = cleaned.loc[valid_label].copy()
    before, after = numeric.loc[valid_label, SOURCE_FEATURES], cleaned[SOURCE_FEATURES]
    changed = ~(before.eq(after) | (before.isna() & after.isna()))
    cleaned["age_years"] = cleaned.age / 365.25
    cleaned["bmi"] = cleaned.weight / (cleaned.height / 100) ** 2
    cleaned.insert(0, "source_row", cleaned.index.to_numpy())
    cleaned["profile_group"] = cleaned.groupby(SOURCE_FEATURES, dropna=False, sort=False).ngroup().astype(int)
    for column in [*CODES, "cardio"]:
        cleaned[column] = cleaned[column].astype("Int64")
    audit = {"source_rows": len(raw), "prepared_rows": len(cleaned),
             "invalid_target_rows": int((~valid_label).sum()),
             "predictor_changed_rows": int(changed.any(axis=1).sum()),
             "masked_source_fields": {c: int(n) for c, n in changed.sum().items()},
             "prepared_missingness": {c: int(n) for c, n in cleaned.isna().sum().items()}}
    return cleaned, audit


def prepare_dataset():
    """Check that cleaning still reproduces the saved prepared data."""
    cleaned, audit = prepare_data(read_raw())
    if PREPARED_PATH.exists():
        existing = pd.read_csv(PREPARED_PATH)
        pd.testing.assert_frame_equal(existing, cleaned.reset_index(drop=True), check_dtype=False,
                                      check_exact=False, rtol=1e-12, atol=1e-12)
        # Preserving the CSV bytes retains the recorded dataset fingerprint.
    else:
        PREPARED_PATH.parent.mkdir(parents=True, exist_ok=True)
        cleaned.to_csv(PREPARED_PATH, index=False, lineterminator="\r\n")
    (PREPARED_PATH.parent / "preparation_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return cleaned, audit


def load_prepared():
    if fingerprint(PREPARED_PATH) != config()["prepared_sha256"]:
        raise ValueError("Prepared dataset fingerprint differs from the fixed project dataset.")
    return pd.read_csv(PREPARED_PATH)


def split_data(prepared):
    """Restore the recorded split and verify that profile groups do not overlap."""
    split = json.loads((ROOT / "data/split_manifest.json").read_text(encoding="utf-8"))
    mask = prepared.source_row.isin(split["heldout_source_rows"])
    train, test = prepared.loc[~mask].reset_index(drop=True), prepared.loc[mask].reset_index(drop=True)
    if len(train) != split["training_rows"] or len(test) != split["heldout_rows"]:
        raise ValueError("Original source-row split counts do not match.")
    if set(train.profile_group) & set(test.profile_group):
        raise ValueError("Matching prepared profiles cross the original train/test boundary.")
    return train, test


def make_preprocessor(scale):
    """Fit missing-value handling and encoding within each training fold."""
    continuous_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        continuous_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("continuous", Pipeline(continuous_steps), CONTINUOUS),
        ("ordinal", SimpleImputer(strategy="most_frequent"), ORDINAL),
        ("binary", SimpleImputer(strategy="most_frequent"), BINARY),
        ("gender", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                             ("encode", OneHotEncoder(handle_unknown="ignore"))]), ["gender"]),
    ], remainder="drop", verbose_feature_names_out=False)


def make_model(name):
    """Construct a classifier with the fixed project settings."""
    seed = config()["random_seed"]
    if name == "CatBoost":
        return CatBoostClassifier(**config()["catboost_parameters"], cat_features=CATEGORICAL,
                                  loss_function="Logloss", verbose=False, allow_writing_files=False, thread_count=4)
    if name == "Logistic Regression":
        estimator = LogisticRegression(C=1, max_iter=2000, random_state=seed)
    elif name == "Decision Tree":
        estimator = DecisionTreeClassifier(max_depth=8, min_samples_leaf=100, random_state=seed)
    elif name == "Random Forest":
        estimator = RandomForestClassifier(n_estimators=600, max_features="sqrt",
                                           min_samples_leaf=20, n_jobs=1, random_state=seed)
    elif name == "XGBoost":
        estimator = XGBClassifier(n_estimators=500, max_depth=3, learning_rate=0.03,
                                  subsample=0.8, colsample_bytree=0.8, min_child_weight=1,
                                  reg_alpha=0, reg_lambda=5, objective="binary:logistic",
                                  eval_metric="auc", tree_method="hist", n_jobs=4,
                                  random_state=seed, verbosity=0)
    else:
        raise ValueError(f"Unknown model: {name}")
    return Pipeline([("preprocess", make_preprocessor(name == "Logistic Regression")), ("model", estimator)])


def model_inputs(prepared, name):
    """Select X and express CatBoost's category codes as strings."""
    X = prepared[FEATURES].copy()
    if name == "CatBoost":
        for column in CATEGORICAL:
            X[column] = X[column].map(lambda value: "missing" if pd.isna(value) else str(int(value)))
    return X


def calculate_metrics(y, probability, threshold=.5):
    """Calculate metrics with class 1 positive and p >= threshold predicting class 1."""
    predicted = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    precision, recall, f1, support = precision_recall_fscore_support(
        y, predicted, labels=[0, 1], zero_division=0
    )
    macro = precision_recall_fscore_support(y, predicted, average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(y, predicted, average="weighted", zero_division=0)
    metrics = {
        "roc_auc": float(roc_auc_score(y, probability)),
        "average_precision": float(average_precision_score(y, probability)),
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted)),
        "specificity": float(tn / (tn + fp)),
        "f1": float(f1_score(y, predicted)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    for label, values in enumerate(zip(precision, recall, f1, support)):
        p, r, score, count = values
        metrics.update({f"class_{label}_precision": float(p), f"class_{label}_recall": float(r),
                        f"class_{label}_f1": float(score), f"class_{label}_support": int(count)})
    for average, values in [("macro_avg", macro), ("weighted_avg", weighted)]:
        p, r, score, _ = values
        metrics.update({f"{average}_precision": float(p), f"{average}_recall": float(r),
                        f"{average}_f1": float(score)})
    return metrics


def load_selected():
    """Load the selected CatBoost after checking the saved model file."""
    manifest = json.loads((MODELS / "selected_model.json").read_text(encoding="utf-8"))
    path = MODELS / manifest["model_file"]
    if fingerprint(path) != manifest["model_sha256"]:
        raise ValueError("Selected model fingerprint differs from its manifest.")
    model = CatBoostClassifier()
    model.load_model(str(path))
    return model


def predict(prepared, threshold=None):
    """Return class-1 probabilities and predicted labels for prepared records."""
    threshold = config()["threshold"] if threshold is None else threshold
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")
    probability = load_selected().predict_proba(model_inputs(prepared, "CatBoost"))[:, 1]
    return pd.DataFrame({"probability_cardio_1": probability,
                         "predicted_cardio": (probability >= threshold).astype(int)}, index=prepared.index)


def run_comparison(retrain_selected=False):
    """Repeat the fixed comparison using the same folds and test records."""
    settings = config()
    prepared = load_prepared()
    train, test = split_data(prepared)
    cv = StratifiedGroupKFold(n_splits=settings["cv_folds"], shuffle=True, random_state=settings["random_seed"])
    folds = list(cv.split(train[FEATURES], train.cardio, groups=train.profile_group))
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    frozen = {"created_utc": datetime.now(timezone.utc).isoformat(), "models": MODEL_NAMES,
              "catboost_parameters": settings["catboost_parameters"], "threshold": settings["threshold"],
              "logistic_parameters": {"C": 1, "max_iter": 2000},
              "decision_tree_parameters": {"max_depth": 8, "min_samples_leaf": 100},
              "random_forest_parameters": {"n_estimators": 600, "max_features": "sqrt",
                                           "min_samples_leaf": 20},
              "xgboost_parameters": {"n_estimators": 500, "max_depth": 3,
                                     "learning_rate": 0.03, "subsample": 0.8,
                                     "colsample_bytree": 0.8, "reg_lambda": 5},
              "training_rows": len(train), "test_rows": len(test), "cv_folds": settings["cv_folds"], "seed": settings["random_seed"],
              "prepared_sha256": fingerprint(PREPARED_PATH), "source_sha256": fingerprint(RAW_PATH),
              "test_set_previously_consulted": True,
              "scope": "Fixed five-model course comparison after prior exploratory selection; no new independent validation.",
              "versions": {p: version(p) for p in ["catboost", "xgboost", "scikit-learn", "numpy", "pandas", "joblib"]}}
    (RESULTS / "comparison_protocol.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    cv_rows, test_rows = [], []
    predictions = pd.DataFrame({"source_row": test.source_row, "actual": test.cardio})
    y_train = train["cardio"].astype(int)
    y_test = test["cardio"].astype(int)
    for name in MODEL_NAMES:
        print(f"Five-fold comparison: {name}", flush=True)
        X_train = model_inputs(train, name)
        X_test = model_inputs(test, name)
        for fold, (train_index, valid_index) in enumerate(folds, 1):
            if set(train.iloc[train_index].profile_group) & set(train.iloc[valid_index].profile_group):
                raise ValueError("Profile group crosses a validation fold.")
            model = make_model(name)
            with threadpool_limits(limits=4):
                model.fit(X_train.iloc[train_index], y_train.iloc[train_index])
                probability = model.predict_proba(X_train.iloc[valid_index])[:, 1]
            fold_row = {"model": name, "fold": fold,
                        **calculate_metrics(y_train.iloc[valid_index], probability)}
            cv_rows.append(fold_row)
        if name == "CatBoost" and not retrain_selected and (MODELS / "catboost.cbm").exists():
            model = load_selected()
        else:
            model = make_model(name)
            with threadpool_limits(limits=4):
                model.fit(X_train, y_train)
            if name == "CatBoost":
                model.save_model(str(MODELS / MODEL_FILES[name]))
            else:
                joblib.dump(model, MODELS / MODEL_FILES[name])
        probability = model.predict_proba(X_test)[:, 1]
        scores = calculate_metrics(y_test, probability)
        test_rows.append({"model": name, "threshold": .5, **scores})
        predictions[name] = np.asarray(probability, dtype=np.float64)
        if name == "CatBoost":
            parameters = model.get_all_params()
            (MODELS / "catboost_parameters.json").write_text(json.dumps(parameters, indent=2), encoding="utf-8")
            importance = pd.DataFrame({"feature": FEATURES, "prediction_values_change": model.get_feature_importance()}).sort_values("prediction_values_change", ascending=False)
            importance.to_csv(RESULTS / "feature_importance.csv", index=False)
        print(f"  Test ROC-AUC {scores['roc_auc']:.5f}, accuracy {scores['accuracy']:.5f}", flush=True)
    cv_frame = pd.DataFrame(cv_rows)
    cv_frame.to_csv(RESULTS / "cv_fold_metrics.csv", index=False)
    metric_names = [name for name in cv_frame.columns if name not in {
        "model", "fold", "tn", "fp", "fn", "tp", "class_0_support", "class_1_support",
    }]
    summaries = []
    for name in MODEL_NAMES:
        frame = cv_frame.loc[cv_frame.model == name]
        row = {"model": name}
        for metric in metric_names:
            row[f"mean_{metric}"] = float(frame[metric].mean())
            row[f"std_{metric}"] = float(frame[metric].std(ddof=1))
        summaries.append(row)
    pd.DataFrame(summaries).to_csv(RESULTS / "comparison_cv.csv", index=False)
    pd.DataFrame(test_rows).to_csv(RESULTS / "comparison_test.csv", index=False)
    predictions.to_csv(RESULTS / "test_predictions.csv", index=False)
    finalize_outputs()
    return pd.DataFrame(summaries), pd.DataFrame(test_rows)


def finalize_outputs():
    """Save the model details, threshold table, and plots from recorded outputs."""
    predictions = pd.read_csv(RESULTS / "test_predictions.csv")
    test_results = pd.read_csv(RESULTS / "comparison_test.csv")
    protocol = json.loads((RESULTS / "comparison_protocol.json").read_text(encoding="utf-8"))
    logistic = joblib.load(MODELS / MODEL_FILES["Logistic Regression"])
    tree = joblib.load(MODELS / MODEL_FILES["Decision Tree"])
    details = {
        "Logistic Regression": {"intercept": float(logistic.named_steps['model'].intercept_[0]),
                                 "coefficients": dict(zip(logistic.named_steps['preprocess'].get_feature_names_out(), logistic.named_steps['model'].coef_[0].tolist()))},
        "Decision Tree": {"actual_depth": int(tree.named_steps['model'].get_depth()),
                          "leaves": int(tree.named_steps['model'].get_n_leaves())},
    }
    (RESULTS / "baseline_details.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    selected = {"model": "CatBoost", "model_file": "catboost.cbm", "model_sha256": fingerprint(MODELS / "catboost.cbm"),
                "parameters": config()["catboost_parameters"], "features": FEATURES,
                "categorical_features": CATEGORICAL, "threshold": .5,
                "training_rows": protocol["training_rows"], "prepared_sha256": fingerprint(PREPARED_PATH),
                "selection_basis": "Best mean training-fold ROC-AUC among the five fixed models.",
                "test_scope": protocol["scope"]}
    (MODELS / "selected_model.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    make_figures(predictions, test_results)


def make_figures(predictions, test_results):
    figures = RESULTS / "figures"
    figures.mkdir(exist_ok=True)
    colors = ["#7d8597", "#dc6e54", "#8c6bb1", "#4d908e", "#0b7285"]
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, color in zip(MODEL_NAMES, colors):
        fpr, tpr, _ = roc_curve(predictions.actual, predictions[name])
        auc = float(test_results.loc[test_results.model == name, "roc_auc"].iloc[0])
        ax.plot(fpr, tpr, color=color, label=f"{name}: AUC {auc:.4f}")
    ax.plot([0, 1], [0, 1], "--", color="#b0b5bd", linewidth=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Same original test records: follow-up comparison", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(figures / "roc_comparison.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(len(MODEL_NAMES), 1, figsize=(7, 13))
    for ax, name in zip(axes, MODEL_NAMES):
        actual = predictions.actual.to_numpy()
        predicted = (predictions[name].to_numpy() >= .5).astype(int)
        matrix = confusion_matrix(predicted, actual, labels=[1, 0])
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=6000)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{matrix[i,j]:,}", ha="center", va="center", color="white" if matrix[i,j] > 3000 else "#14213d", fontsize=12)
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Positive", "Negative"],
               yticklabels=["Positive", "Negative"], xlabel="Actual", ylabel="Predicted", title=name)
    fig.suptitle("Predicted vs actual at threshold 0.5 (positive class = 1)")
    fig.tight_layout()
    fig.savefig(figures / "confusion_matrices.png", dpi=160)
    plt.close(fig)
