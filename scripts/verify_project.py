"""Check final data, results, saved models, notebook outputs, and local links."""
import hashlib
import json
from pathlib import Path
import re
import sys

import joblib
import nbformat
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cardio_project import pipeline


def verify(include_archive=False):
    raw = pipeline.read_raw()
    prepared = pipeline.load_prepared()
    reconstructed, audit = pipeline.prepare_data(raw)
    pd.testing.assert_frame_equal(prepared, reconstructed.reset_index(drop=True), check_dtype=False,
                                  check_exact=False, rtol=1e-12, atol=1e-12)
    assert len(prepared) == 70000 and prepared.source_row.is_unique and audit["predictor_changed_rows"] == 1348
    train, test = pipeline.split_data(prepared)
    assert (len(train), len(test)) == (55999, 14001)
    assert not set(pipeline.FEATURES) & {"id", "source_row", "profile_group", "cardio", "age"}
    predictions = pd.read_csv(ROOT / "results/test_predictions.csv")
    assert len(predictions) == 14001 and predictions.source_row.is_unique
    aligned = test.set_index("source_row").loc[predictions.source_row]
    assert np.array_equal(aligned.cardio, predictions.actual)
    scores = pd.read_csv(ROOT / "results/comparison_test.csv")
    assert scores.model.tolist() == pipeline.MODEL_NAMES
    for _, row in scores.iterrows():
        probability = predictions[row.model].to_numpy()
        assert np.isfinite(probability).all() and ((probability >= 0) & (probability <= 1)).all()
        matrix = pipeline.confusion_matrix((probability >= row.threshold).astype(int), predictions.actual, labels=[1, 0])
        assert matrix.tolist() == [[row.tp, row.fp], [row.fn, row.tn]]
        for metric, value in pipeline.calculate_metrics(predictions.actual, probability, row.threshold).items():
            assert abs(value - row[metric]) < 1e-12, (row.model, metric)
        # Saved-model probabilities must match the recorded test predictions.
        if row.model == "CatBoost":
            model = pipeline.load_selected()
            assert model.tree_count_ == 400
            actual_params = model.get_all_params()
            assert actual_params["grow_policy"] == "SymmetricTree" and actual_params["boosting_type"] == "Plain"
            assert actual_params["one_hot_max_size"] == 2 and actual_params["nan_mode"] == "Min"
        else:
            model = joblib.load(ROOT / "models" / pipeline.MODEL_FILES[row.model])
            if row.model == "Random Forest":
                assert model.named_steps["model"].n_estimators == 600
            if row.model == "XGBoost":
                assert model.named_steps["model"].n_estimators == 500
        sample = aligned.head(64)
        loaded = model.predict_proba(pipeline.model_inputs(sample, row.model))[:, 1]
        assert np.allclose(loaded, probability[:64], rtol=0, atol=1e-14)
    cv = pd.read_csv(ROOT / "results/comparison_cv.csv")
    folds = pd.read_csv(ROOT / "results/cv_fold_metrics.csv")
    assert len(folds) == 25 and len(cv) == 5
    for _, row in cv.iterrows():
        frame = folds.loc[folds.model == row.model]
        assert frame.fold.nunique() == 5
        score_metrics = [name for name in frame.columns if name not in {
            "model", "fold", "tn", "fp", "fn", "tp", "class_0_support", "class_1_support",
        }]
        for metric in score_metrics:
            assert abs(frame[metric].mean() - row["mean_" + metric]) < 1e-12
            assert abs(frame[metric].std(ddof=1) - row["std_" + metric]) < 1e-12
    importance = pd.read_csv(ROOT / "results/feature_importance.csv")
    assert set(importance.feature) == set(pipeline.FEATURES) and abs(importance.prediction_values_change.sum() - 100) < 1e-8
    notebooks = []
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        for cell in notebook.cells:
            if cell.cell_type == "code":
                assert cell.execution_count is not None
                assert not any(output.output_type == "error" for output in cell.outputs)
        notebooks.append(path.name)
    assert len(notebooks) == 2
    for name in ["roc_comparison.png", "confusion_matrices.png"]:
        assert (ROOT / "results/figures" / name).stat().st_size > 1000
    for path in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
        for target in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            if target.startswith(("http:", "https:", "#")):
                continue
            assert (path.parent / target.split("#")[0]).exists(), (path.name, target)
    if include_archive:
        inventory = json.loads((ROOT / "archive/MOVED_FILES.json").read_text(encoding="utf-8-sig"))
        for record in inventory:
            path = ROOT / record["Archived"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == record["SHA256"]
        print(f"Archive verified: {len(inventory)} moved files retain their original fingerprints.")
    print("Verified raw/prepared data, original split, all five model interfaces, every test metric, CV summaries, and notebook outputs.")
    return {"status": "pass", "training_rows": len(train), "test_rows": len(test), "models": pipeline.MODEL_NAMES, "notebooks": notebooks}


if __name__ == "__main__":
    verify(include_archive="--archive" in sys.argv)
