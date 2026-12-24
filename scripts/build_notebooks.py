"""Generate and execute the data preparation and model comparison notebooks."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cardio_project import pipeline

SETUP = """from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display

ROOT = next(path for path in [Path.cwd(), *Path.cwd().parents]
            if (path / 'src/cardio_project/pipeline.py').exists())
sys.path.insert(0, str(ROOT / 'src'))
from cardio_project import pipeline
"""


def markdown(text):
    return nbformat.v4.new_markdown_cell(text.strip())


def code(text):
    cell = nbformat.v4.new_code_cell(text.strip())
    if "roc_comparison.png" in text:
        cell.metadata["alt"] = "ROC curves comparing five classifiers on the original test split."
    elif "confusion_matrices.png" in text:
        cell.metadata["alt"] = "Confusion matrices with predicted classes in rows and actual classes in columns for five classifiers."
    elif "fig, axes" in text:
        cell.metadata["alt"] = "Recorded target counts and the prepared age distribution."
    return cell


def shows_dataset_rows(output):
    """Detect a table with a dataset field among its column headings."""
    heading = output.get("data", {}).get("text/html", "").partition("</thead>")[0]
    return any(f"<th>{name}</th>" in heading for name in pipeline.SOURCE_COLUMNS + pipeline.FEATURES)


def hide_dataset_rows(notebook):
    """Leave previews of individual records out of the saved notebooks."""
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        kept = [output for output in cell.outputs if not shows_dataset_rows(output)]
        if len(kept) == len(cell.outputs):
            continue
        message = "Individual dataset rows are not saved here. Run the notebook to see them.\n"
        cell.outputs = [*kept, nbformat.v4.new_output("stream", name="stdout", text=message)]


def execute(cells, path):
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12.10"},
    })
    client = NotebookClient(notebook, timeout=180, kernel_name="python3",
                            resources={"metadata": {"path": str(ROOT)}})
    (ROOT / ".build").mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT / ".build") as runtime:
        manager = client.create_kernel_manager()
        # The kernel interpreter must match the environment running this script.
        manager.kernel_spec.argv[0] = sys.executable
        manager.connection_file = str(Path(runtime) / "kernel.json")
        client.execute()
    nbformat.validate(notebook)
    hide_dataset_rows(notebook)
    nbformat.write(notebook, path)
    print(f"Saved: {path.relative_to(ROOT)}")


def preparation_notebook():
    return [
        markdown("""# 1. Data preparation

The preparation workflow covers data inspection, cleaning, and verification.

The source has 70,000 records and 13 columns; `cardio` is the prediction target. The local files do not document the source population or the meanings of the gender codes."""),
        markdown("## 1. Import the libraries"), code(SETUP),
        markdown("""## 2. Load the dataset

`read_raw()` reads `data/raw/cardio.csv` and checks its contents and column names."""),
        code("df = pipeline.read_raw()\ndf.head()"),
        markdown("""## 3. Inspect the data

Dataset dimensions, column types, summary statistics, missing values, and target counts describe the data before cleaning."""),
        code("df.shape"), code("df.info()"), code("df.describe().T"),
        code("df.isna().sum()"), code("df['cardio'].value_counts().sort_index()"),
        markdown("The source has no explicit nulls. The largest pressure readings expose measurement values that require cleaning."),
        code("df.nlargest(5, 'ap_hi')[['id', 'ap_hi', 'ap_lo', 'cardio']]"),
        markdown("""## 4. Clean the predictor values

Cleaning uses a copy of the source data. Unexpected text and infinite values become missing."""),
        code("""numeric = df.apply(pd.to_numeric, errors='coerce')
numeric = numeric.replace([np.inf, -np.inf], np.nan)
df_clean = numeric.copy()"""),
        markdown("""Invalid codes and non-positive measurements become missing. Both pressure readings become missing when positive diastolic pressure is at least systolic pressure, because the incorrect field cannot be identified."""),
        code("""for column, allowed in pipeline.CODES.items():
    invalid_code = numeric[column].notna() & ~numeric[column].isin(allowed)
    df_clean.loc[invalid_code, column] = np.nan

for column in ['age', 'height', 'weight', 'ap_hi', 'ap_lo']:
    df_clean.loc[numeric[column] <= 0, column] = np.nan

invalid_pair = (
    (numeric['ap_hi'] > 0)
    & (numeric['ap_lo'] > 0)
    & (numeric['ap_lo'] >= numeric['ap_hi'])
)
df_clean.loc[invalid_pair, ['ap_hi', 'ap_lo']] = np.nan"""),
        markdown("""Screening retains pressures at most 300 mmHg, heights from 120 to 220 cm, and weights from 30 to 300 kg. These limits reflect project assumptions rather than clinical reference ranges. Only rows with valid target labels remain."""),
        code("""for column in ['ap_hi', 'ap_lo']:
    df_clean.loc[numeric[column] > 300, column] = np.nan

for column, lower, upper in [('height', 120, 220), ('weight', 30, 300)]:
    outside_range = numeric[column].notna() & ~numeric[column].between(lower, upper)
    df_clean.loc[outside_range, column] = np.nan

invalid_id = numeric['id'].isna() | (numeric['id'] < 0) | (numeric['id'] % 1 != 0)
df_clean.loc[invalid_id, 'id'] = np.nan
df_clean = df_clean.loc[numeric['cardio'].isin([0, 1])].copy()"""),
        markdown("Age in years and BMI provide derived predictors. Source row numbers and profile groups support split verification."),
        code("""df_clean['age_years'] = df_clean['age'] / 365.25
df_clean['bmi'] = df_clean['weight'] / (df_clean['height'] / 100) ** 2
df_clean.insert(0, 'source_row', df_clean.index.to_numpy())
df_clean['profile_group'] = df_clean.groupby(
    pipeline.SOURCE_FEATURES, dropna=False, sort=False
).ngroup().astype(int)

for column in [*pipeline.CODES, 'cardio']:
    df_clean[column] = df_clean[column].astype('Int64')

df_clean.head()"""),
        markdown("""## 5. Check and save the result

An equality check verifies that the notebook's cleaning steps match the shared Python implementation before export."""),
        code("""expected, audit = pipeline.prepare_data(df)
pd.testing.assert_frame_equal(df_clean, expected)
pipeline.prepare_dataset()

print('Rows retained:', len(df_clean))
print('Rows with changed predictors:', audit['predictor_changed_rows'])
df_clean[pipeline.FEATURES].isna().sum()"""),
        markdown("All 70,000 rows remain; predictor measurements change in 1,348 rows. Imputation and scaling happen during model training."),
        code("""fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
df['cardio'].value_counts().sort_index().plot.bar(ax=axes[0], color=['#7d8597', '#0b7285'])
axes[0].set(title='Recorded target counts', xlabel='cardio', ylabel='Records')
df_clean['age_years'].hist(bins=25, ax=axes[1], color='#0b7285')
axes[1].set(title='Age after preparation', xlabel='Years', ylabel='Records')
fig.tight_layout()
display(fig)
plt.close(fig)"""),
        markdown("Model fitting and evaluation are documented in `02_project_report.ipynb`."),
    ]


def report_notebook():
    cells = [
        markdown("""# 2. Build, train, and evaluate the classifiers

Logistic Regression, Decision Tree, Random Forest, XGBoost, and CatBoost predict the recorded `cardio` label. The workflow covers input and target definition, the recorded split, model fitting, predictions, and evaluation.

Model settings remain fixed throughout this comparison. Execution repeats evaluation on the existing test records without parameter tuning."""),
        markdown("## 1. Import the libraries"),
        code(SETUP + """
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits
"""),
        markdown("## 2. Load the prepared dataset"),
        code("df = pipeline.load_prepared()\ndf.head()"),
        markdown("""## 3. Define X and y

`X` contains the 12 predictors; `y` contains the label. ID and split metadata remain outside the model. Age in years replaces the redundant age-in-days column."""),
        code("""X = df[pipeline.FEATURES]
y = df['cardio'].astype(int)

print('X shape:', X.shape)
print('y shape:', y.shape)
X.head()"""),
        markdown("""## 4. Use the saved train/test split

The saved source-row split assigns the same records to training and testing for every model. Matching prepared profiles remain in one partition. These groups do not establish patient identity."""),
        code("""train, test = pipeline.split_data(df)
X_train = train[pipeline.FEATURES]
X_test = test[pipeline.FEATURES]
y_train = train['cardio'].astype(int)
y_test = test['cardio'].astype(int)

print('Training records:', len(X_train))
print('Test records:', len(X_test))
assert not set(train['profile_group']) & set(test['profile_group'])"""),
        markdown("""## 5. Prepare inputs inside each model pipeline

The shared pipeline imputes missing values and one-hot encodes gender. Logistic Regression standardizes continuous inputs. Tree models do not use scaling.

The pipeline learns these transformations during `fit(X_train, y_train)`. Prediction applies the fitted transformations. Cross-validation follows the same rule within each training fold."""),
    ]
    examples = [
        ("6. Logistic Regression", "lr", "Logistic Regression",
         "Logistic Regression learns a weighted sum of the prepared inputs and applies the sigmoid. C=1 controls the strength of L2 regularization.",
         """model_lr = Pipeline([
    ('preprocess', pipeline.make_preprocessor(scale=True)),
    ('model', LogisticRegression(C=1, max_iter=2000, random_state=42)),
])""", "X_train", "X_test"),
        ("7. Decision Tree", "tree", "Decision Tree",
         "The tree learns feature-threshold questions that reduce Gini impurity. A leaf's positive fraction gives its class-1 score. Depth 8 and at least 100 training rows per leaf restrict small partitions.",
         """model_tree = Pipeline([
    ('preprocess', pipeline.make_preprocessor(scale=False)),
    ('model', DecisionTreeClassifier(max_depth=8, min_samples_leaf=100, random_state=42)),
])""", "X_train", "X_test"),
        ("8. Random Forest", "forest", "Random Forest",
         "Random Forest averages predictions from many trees trained on bootstrap samples and random feature subsets. Each tree is limited to 20 records per leaf.",
         """model_forest = Pipeline([
    ('preprocess', pipeline.make_preprocessor(scale=False)),
    ('model', RandomForestClassifier(
        n_estimators=600, max_features='sqrt', min_samples_leaf=20,
        n_jobs=1, random_state=42,
    )),
])""", "X_train", "X_test"),
        ("9. XGBoost", "xgb", "XGBoost",
         "XGBoost adds trees in sequence. Each tree reduces the current loss using gradient information. This saved fit uses 500 depth-3 trees and a 0.03 learning rate.",
         """model_xgb = Pipeline([
    ('preprocess', pipeline.make_preprocessor(scale=False)),
    ('model', XGBClassifier(
        n_estimators=500, max_depth=3, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=1,
        reg_alpha=0, reg_lambda=5, objective='binary:logistic',
        eval_metric='auc', tree_method='hist', n_jobs=4,
        random_state=42, verbosity=0,
    )),
])""", "X_train", "X_test"),
        ("11. CatBoost", "cat", "CatBoost",
         "CatBoost adds trees in sequence. Each tree corrects the current raw score, and the learning rate shrinks its update. The sigmoid converts the final score to a class-1 score. This fit uses symmetric trees and Plain boosting. Its binary categories use internal one-hot handling, while numeric missing values use native CatBoost handling.",
         """X_train_cat = pipeline.model_inputs(train, 'CatBoost')
X_test_cat = pipeline.model_inputs(test, 'CatBoost')

model_cat = CatBoostClassifier(
    iterations=400,
    depth=5,
    learning_rate=0.05,
    l2_leaf_reg=5,
    random_strength=1,
    random_seed=42,
    cat_features=pipeline.CATEGORICAL,
    loss_function='Logloss',
    thread_count=4,
    verbose=False,
    allow_writing_files=False,
)""", "X_train_cat", "X_test_cat"),
    ]
    for title, short, name, explanation, constructor, X_fit, X_score in examples:
        cells.extend([
            markdown(f"## {title}\n\n{explanation}"), code(constructor),
            code(f"""# Match the thread limit used for the saved comparison.
with threadpool_limits(limits=4):
    model_{short}.fit({X_fit}, y_train)
print('{name} fitted on', len(y_train), 'training records.')"""),
            code(f"""probability_{short} = model_{short}.predict_proba({X_score})[:, 1]
y_pred_{short} = (probability_{short} >= 0.5).astype(int)

matrix = confusion_matrix(y_pred_{short}, y_test, labels=[1, 0])
display(pd.DataFrame(matrix, index=['Predicted positive', 'Predicted negative'],
                     columns=['Actual positive', 'Actual negative']))
print(classification_report(y_test, y_pred_{short}, labels=[0, 1], zero_division=0))"""),
        ])
    cells.extend([
        markdown("""## 12. Compare the results

Every model predicts class 1 at `p >= 0.5`, including ties. Applying this rule to `predict_proba` gives all models the same decision threshold. Tree leaves with a positive fraction of exactly 0.5 therefore predict class 1."""),
        code("""probabilities = {
    'Logistic Regression': probability_lr,
    'Decision Tree': probability_tree,
    'Random Forest': probability_forest,
    'XGBoost': probability_xgb,
    'CatBoost': probability_cat,
}
scores = pd.DataFrame([
    {'model': name, **pipeline.calculate_metrics(y_test, probability)}
    for name, probability in probabilities.items()
])
score_columns = [
    'roc_auc', 'average_precision', 'accuracy',
    'class_0_precision', 'class_0_recall', 'class_0_f1',
    'class_1_precision', 'class_1_recall', 'class_1_f1',
    'macro_avg_precision', 'macro_avg_recall', 'macro_avg_f1',
    'weighted_avg_precision', 'weighted_avg_recall', 'weighted_avg_f1',
]
scores[['model', *score_columns]].style.format(precision=5).highlight_max(
    subset=score_columns, axis=0, props='font-weight: bold;'
)"""),
        markdown("""The per-model reports above show precision, recall, F1, and support for each class, plus macro and weighted averages. Here class 0 is the negative label and class 1 is the positive label. Class 1 recall is positive-class recall; class 0 recall is specificity. Macro averages weight both classes equally, while weighted averages account for class support. Bold values mark the highest score in each column."""),
        code("""recorded = pd.read_csv(ROOT / 'results/test_predictions.csv')
assert np.array_equal(recorded['source_row'], test['source_row'])
for name, probability in probabilities.items():
    np.testing.assert_allclose(probability, recorded[name], rtol=0, atol=1e-14)
print('These fits reproduce the recorded predictions for all five models.')"""),
        markdown("""## 13. Read the validation results and plots

The saved five-fold comparison uses identical training folds for all five models, with preprocessing fitted inside each fold. This notebook fits each model on the full training partition. The `--reproduce` option repeats the five-fold run."""),
        code("""cv = pd.read_csv(ROOT / 'results/comparison_cv.csv')
cv_columns = ['mean_roc_auc', 'mean_average_precision', 'mean_accuracy'] + [
    f'mean_{name}' for name in score_columns[3:]
]
cv[['model', *cv_columns]].style.format(precision=5).highlight_max(
    subset=cv_columns, axis=0, props='font-weight: bold;'
)"""),
        code("display(Image(filename=str(ROOT / 'results/figures/roc_comparison.png')))"),
        code("display(Image(filename=str(ROOT / 'results/figures/confusion_matrices.png')))"),
        markdown("""## 14. Model choice and limits

CatBoost is the selected model because it had the strongest saved training-fold ROC-AUC and test ROC-AUC in this comparison. The original test split had been consulted in earlier experiments, so its results are follow-up comparisons, not independent validation.

The model predicts the supplied examination label. The source population and gender-code meanings are undocumented locally. Screening limits are project assumptions, and matching profiles do not establish patient identity. The project has no clinical or external validation."""),
    ])
    return cells


if __name__ == "__main__":
    target = ROOT / "notebooks"
    target.mkdir(exist_ok=True)
    execute(preparation_notebook(), target / "01_data_preparation.ipynb")
    execute(report_notebook(), target / "02_project_report.ipynb")
