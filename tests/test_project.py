"""Checks that run without the Kaggle data or fitted models."""
import json
from pathlib import Path
import sys
import unittest

import nbformat
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cardio_project import pipeline


def raw_records(**changes):
    record = {"id": 1, "age": 18262.5, "gender": 1, "height": 160, "weight": 64, "ap_hi": 120,
              "ap_lo": 80, "cholesterol": 1, "gluc": 1, "smoke": 0, "alco": 0, "active": 1, "cardio": 0}
    return pd.DataFrame([{**record, **changes}])[pipeline.SOURCE_COLUMNS]


class Cleaning(unittest.TestCase):
    def clean(self, **changes):
        return pipeline.prepare_data(raw_records(**changes))[0]

    def test_adds_age_and_bmi(self):
        row = self.clean().iloc[0]
        self.assertAlmostEqual(row.age_years, 50)
        self.assertAlmostEqual(row.bmi, 25)

    def test_masks_both_pressures_when_they_are_inconsistent(self):
        self.assertTrue(self.clean(ap_hi=80, ap_lo=120)[["ap_hi", "ap_lo"]].isna().all(axis=None))

    def test_masks_impossible_height_and_bmi(self):
        self.assertTrue(self.clean(height=55)[["height", "bmi"]].isna().all(axis=None))

    def test_drops_invalid_labels(self):
        self.assertEqual(len(self.clean(cardio=2)), 0)


class SavedNotebooks(unittest.TestCase):
    def test_outputs_are_saved_without_dataset_rows(self):
        for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
            cells = [cell for cell in nbformat.read(path, as_version=4).cells if cell.cell_type == "code"]
            self.assertTrue(any(cell.outputs for cell in cells), path.name)
            for cell in cells:
                for output in cell.outputs:
                    heading = output.get("data", {}).get("text/html", "").partition("</thead>")[0]
                    for name in pipeline.SOURCE_COLUMNS + pipeline.FEATURES:
                        self.assertNotIn(f"<th>{name}</th>", heading, path.name)


class SavedResults(unittest.TestCase):
    def setUp(self):
        self.scores = pd.read_csv(ROOT / "results/comparison_test.csv")
        text = (ROOT / "demo/data/results.js").read_text(encoding="utf-8")
        self.demo = json.loads(text[text.index("{"):].rstrip().rstrip(";"))

    def test_metrics_agree_with_confusion_counts(self):
        s = self.scores
        np.testing.assert_allclose(s.accuracy, (s.tp + s.tn) / (s.tp + s.tn + s.fp + s.fn))
        np.testing.assert_allclose(s.recall, s.tp / (s.tp + s.fn))

    def test_demo_shows_the_saved_scores(self):
        self.assertEqual([m["name"] for m in self.demo["models"]], self.scores.model.tolist())
        np.testing.assert_allclose([m["test_auc"] for m in self.demo["models"]], self.scores.roc_auc)
        selected = self.scores.set_index("model").loc["CatBoost"]
        self.assertEqual(self.demo["thresholds"][50], [selected.tp, selected.fp])


if __name__ == "__main__":
    unittest.main()
