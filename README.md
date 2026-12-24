# Cardiovascular disease label prediction

Fill in an examination record in your browser to see what a CatBoost classifier predicts and where it goes wrong.

[![CI](https://github.com/aliomar139/cardiovascular-disease-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/aliomar139/cardiovascular-disease-prediction/actions/workflows/ci.yml)

**[Try the demo](https://aliomar139.github.io/cardiovascular-disease-prediction/)**. It runs inside the page, so nothing you enter is sent anywhere.

[![Demo page with an examination form on the left and a predicted probability of 58.9% on the right](docs/images/demo.png)](https://aliomar139.github.io/cardiovascular-disease-prediction/)

This is a course project, not medical advice. The model has no clinical validation. Marking someone as a smoker usually *lowers* the prediction. That is a pattern in this dataset, not a health finding, and the demo explains it.

## About the project

I built this for a machine learning course at Lebanese University. It compares five classifiers on 70,000 records from the [Cardiovascular Disease dataset on Kaggle](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset). Each classifier uses 12 examination and lifestyle fields to predict the dataset's existing `cardio` label. All five share a fixed split of 55,999 training and 14,001 test records, with five validation folds that keep identical records together.

## Read the results

| Classifier | Mean validation ROC-AUC | Test ROC-AUC | Test accuracy |
| --- | ---: | ---: | ---: |
| Logistic regression | 0.78770 | 0.78917 | 0.72723 |
| Decision tree | 0.78986 | 0.79306 | 0.72745 |
| Random forest | 0.79589 | 0.79843 | 0.73323 |
| XGBoost | 0.79722 | 0.79956 | 0.73538 |
| CatBoost | 0.80196 | 0.80415 | 0.73888 |

CatBoost scored highest on all three measures, but only 0.015 above logistic regression in test ROC-AUC. The [test metrics](results/comparison_test.csv) include per-class scores and confusion matrix counts. The [ROC plot](results/figures/roc_comparison.png) shows all five curves. I used the same test split in earlier experiments, so these scores are not an independent validation.

## Run locally

Use Python 3.12. From the repository root in PowerShell, create an environment and view the saved comparison.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/run_project.py
```

On macOS or Linux, use `.venv/bin/python` in place of the Windows interpreter path.

To use the demo offline, open `demo/index.html` in a browser. It needs no server or build step.

## Run the tests

These need no dataset or fitted model. The browser tests need Node.js 24.

```powershell
.\.venv\Scripts\python.exe -m unittest discover tests
node --test tests/predict.test.js
```

The browser tests check the JavaScript predictions against CatBoost in Python on 400 randomly generated records.

## Reproduce training

1. Download the Kaggle dataset linked above and extract `cardio_train.csv` into the repository root.
2. Run the import, fixed model comparison, and notebook build.

```powershell
.\.venv\Scripts\python.exe scripts/import_dataset.py cardio_train.csv
.\.venv\Scripts\python.exe scripts/run_project.py --reproduce --retrain-selected
.\.venv\Scripts\python.exe scripts/build_notebooks.py
.\.venv\Scripts\python.exe scripts/verify_project.py
.\.venv\Scripts\python.exe scripts/export_demo.py
```

The importer converts the separator and weight formatting, then verifies the exact course CSV checksum. Training writes prepared data to `data/processed/`, model files to `models/`, and metrics to `results/`. The notebook build runs both notebooks and saves them with their results. Tables of individual records are left out of the saved copies. The last command exports the CatBoost trees and aggregate results to `demo/data/`, after checking all 14,001 test predictions. The downloaded data, prepared records, per-row predictions, and fitted models stay local.

## Find your way around

- [Demo page](demo/index.html) is plain HTML, CSS and JavaScript. [predict.js](demo/predict.js) evaluates the CatBoost trees.
- [Data preparation notebook](notebooks/01_data_preparation.ipynb) documents cleaning, the age and BMI features, and the preparation audit.
- [Model comparison notebook](notebooks/02_project_report.ipynb) walks through fitting, probability prediction, and evaluation for each classifier.
- [Shared Python pipeline](src/cardio_project/pipeline.py) contains the data preparation, train/test split, estimators, and metrics used by the scripts.
- [HTML presentation](deliverables/Cardiovascular_Disease_Prediction_Slides.html) can be opened directly in a browser. Run `python scripts/build_presentation.py` in the project environment to generate an editable PowerPoint.
- [Study guide](docs/STUDY_GUIDE.md) explains the choices and limits of the comparison. [Model explanations](docs/MODEL_EXPLANATIONS.md) covers each classifier.

To change something, start with [CONTRIBUTING.md](CONTRIBUTING.md). Releases are listed in the [changelog](CHANGELOG.md).

## License

The code is under the [MIT License](LICENSE). The dataset is not included and is not covered by it. Kaggle lists the dataset's license as unknown.
