"""Export the selected CatBoost model and aggregate results for the browser demo.

Needs the prepared data, fitted model and test predictions, so run it after
`run_project.py --reproduce`. It writes no individual dataset records.
"""
import itertools
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cardio_project import pipeline

DEMO_DATA = ROOT / "demo/data"
FIXTURE = ROOT / "tests/fixtures/parity.json"
LEVELS = {"gender": ["1", "2"], "smoke": ["0", "1"], "alco": ["0", "1"], "active": ["0", "1"]}


def read_trees(model):
    """Return CatBoost's trees and the hash stored for each one-hot feature."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.json"
        model.save_model(str(path), format="json")
        exported = json.loads(path.read_text(encoding="utf-8"))
    scale, bias = exported["scale_and_bias"]
    if scale != 1 or bias != [0]:
        raise ValueError("The demo expects an unscaled model.")
    floats = exported["features_info"]["float_features"]
    categories = exported["features_info"]["categorical_features"]
    if any(len(item["values"]) != 1 for item in categories):
        raise ValueError("The demo expects one one-hot value for each category feature.")
    return exported["oblivious_trees"], floats, categories


def compact_trees(trees, floats, categories, hot):
    """Write each split as [feature index, border] or [feature index, category]."""
    compact = []
    for tree in trees:
        splits = []
        for split in tree["splits"]:
            if split["split_type"] == "FloatFeature":
                index = floats[split["float_feature_index"]]["flat_feature_index"]
                splits.append([index, split["border"]])
            elif split["split_type"] == "OneHotFeature":
                feature = categories[split["cat_feature_index"]]
                splits.append([feature["flat_feature_index"], hot[feature["feature_id"]]])
            else:
                raise ValueError(f"Unsupported split: {split['split_type']}")
        compact.append([splits, tree["leaf_values"]])
    return compact


def evaluate(trees, inputs):
    """Repeat the browser calculation in NumPy."""
    columns = [inputs[name].to_numpy(dtype=object if name in LEVELS else np.float32)
               for name in pipeline.FEATURES]
    total = np.zeros(len(inputs))
    for splits, leaves in trees:
        leaf = np.zeros(len(inputs), dtype=int)
        for bit, (index, rule) in enumerate(splits):
            passed = columns[index] == rule if isinstance(rule, str) else columns[index] > rule
            leaf |= passed.astype(int) << bit
        total += np.asarray(leaves)[leaf]
    return 1 / (1 + np.exp(-total))


def made_up_records(count=400):
    """Generate random records, including missing measurements, for the browser test."""
    random = np.random.default_rng(42)
    records = pd.DataFrame({
        "age_years": random.integers(30, 65, count).astype(float),
        "height": random.integers(130, 205, count).astype(float),
        "weight": random.integers(40, 160, count).astype(float),
        "ap_hi": random.integers(85, 220, count).astype(float),
        "ap_lo": random.integers(45, 130, count).astype(float),
    })
    records.loc[random.random(count) < .05, ["ap_hi", "ap_lo"]] = np.nan
    records["bmi"] = records.weight / (records.height / 100) ** 2
    for name in pipeline.ORDINAL:
        records[name] = random.integers(1, 4, count).astype(float)
    for name, values in LEVELS.items():
        records[name] = random.choice([int(v) for v in values], count)
    return records[pipeline.FEATURES]


def export_model(model, test):
    """Find each one-hot category, then check every held-out prediction."""
    trees, floats, categories = read_trees(model)
    inputs = pipeline.model_inputs(made_up_records(), "CatBoost")
    expected = model.predict_proba(inputs)[:, 1]
    matches = []
    for values in itertools.product(*LEVELS.values()):
        candidate = compact_trees(trees, floats, categories, dict(zip(LEVELS, values)))
        if np.allclose(evaluate(candidate, inputs), expected, rtol=0, atol=1e-12):
            matches.append(candidate)
    if len(matches) != 1:
        raise ValueError("Could not identify the one-hot categories.")
    held_out = pipeline.model_inputs(test, "CatBoost")
    if not np.allclose(evaluate(matches[0], held_out), model.predict_proba(held_out)[:, 1], rtol=0, atol=1e-12):
        raise ValueError("The exported model differs from CatBoost on the test records.")
    rows = inputs.astype(object).where(inputs.notna(), None).values.tolist()
    fixture = {"note": "Randomly generated records, not dataset rows.",
               "features": pipeline.FEATURES, "rows": rows, "expected": expected.tolist()}
    return {"features": pipeline.FEATURES, "trees": matches[0]}, fixture


def flip_effect(model, test, name):
    """Compare predictions with one yes/no answer set to no and then yes."""
    probabilities = []
    for value in (0, 1):
        changed = test.copy()
        changed[name] = value
        probabilities.append(model.predict_proba(pipeline.model_inputs(changed, "CatBoost"))[:, 1])
    difference = probabilities[1] - probabilities[0]
    return {"share_lower": float((difference < 0).mean()), "mean_change": float(difference.mean())}


def export_results(model, train, test):
    predictions = pd.read_csv(pipeline.RESULTS / "test_predictions.csv")
    scores = pd.read_csv(pipeline.RESULTS / "comparison_test.csv").set_index("model")
    validation = pd.read_csv(pipeline.RESULTS / "comparison_cv.csv").set_index("model")
    actual, selected = predictions.actual.to_numpy(), predictions["CatBoost"].to_numpy()
    grid = np.linspace(0, 1, 101)
    models = []
    for name in pipeline.MODEL_NAMES:
        fpr, tpr, _ = roc_curve(actual, predictions[name])
        models.append({"name": name, "cv_auc": float(validation.mean_roc_auc[name]),
                       "test_auc": float(scores.roc_auc[name]), "accuracy": float(scores.accuracy[name]),
                       "tpr": [round(float(value), 4) for value in np.interp(grid, fpr, tpr)]})
    thresholds = []
    for step in range(101):
        flagged = selected >= step / 100
        thresholds.append([int((flagged & (actual == 1)).sum()), int((flagged & (actual == 0)).sum())])
    bins = np.minimum((selected * 10).astype(int), 9)
    calibration = [[int((bins == index).sum()), int(actual[bins == index].sum())] for index in range(10)]
    measured = ["age_years", "height", "weight", "ap_hi", "ap_lo"]
    return {
        "training_rows": len(train), "test_rows": len(test),
        "positives": int((actual == 1).sum()), "negatives": int((actual == 0).sum()),
        "models": models,
        # For cut-offs 0.00 to 1.00: [positives flagged, negatives flagged].
        "thresholds": thresholds,
        # For each tenth of predicted probability: [records, positive records].
        "calibration": calibration,
        "effects": {name: flip_effect(model, test, name) for name in pipeline.BINARY},
        "label_rate": {name: {str(value): float(train.loc[train[name] == value, "cardio"].mean())
                              for value in (0, 1)} for name in pipeline.BINARY},
        # Middle 98% of training values, used to mark where the data is thin.
        "common_range": {name: [round(float(value), 1) for value in train[name].quantile([.01, .99])]
                         for name in measured},
    }


def write_script(path, variable, content):
    """Use a script instead of JSON so the page also opens straight from disk."""
    body = json.dumps(content, separators=(",", ":"), allow_nan=False)
    path.write_text(f"// Generated by scripts/export_demo.py. Do not edit.\nglobalThis.{variable} = {body};\n",
                    encoding="utf-8", newline="\n")


def main():
    train, test = pipeline.split_data(pipeline.load_prepared())
    model = pipeline.load_selected()
    exported, fixture = export_model(model, test)
    DEMO_DATA.mkdir(parents=True, exist_ok=True)
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    write_script(DEMO_DATA / "model.js", "CARDIO_MODEL", exported)
    write_script(DEMO_DATA / "results.js", "CARDIO_RESULTS", export_results(model, train, test))
    FIXTURE.write_text(json.dumps(fixture, separators=(",", ":"), allow_nan=False) + "\n",
                       encoding="utf-8", newline="\n")
    print(f"Exported {len(exported['trees'])} trees; all {len(test):,} test predictions match CatBoost.")


if __name__ == "__main__":
    main()
