# Study guide: the pipeline and five models

## One-minute summary

The project predicts the dataset's supplied binary `cardio` label. We clean questionable measurements, derive age in years and BMI, preserve the saved split, then compare five classifiers on the same training folds. CatBoost had the highest mean training-fold ROC-AUC and test ROC-AUC. The test split was used in earlier experiments, so its score is a follow-up result rather than independent validation.

## Follow one record through the project

1. Read the original 70,000-row CSV and check its expected columns.
2. Mask invalid codes, non-positive measurements, inconsistent blood-pressure pairs, and values outside the stated project screening limits.
3. Derive age in years and BMI. Keep the source row and profile group for split checking; leave them out of model inputs.
4. Fit preprocessing and each model on training records. Validate with five stratified group folds.
5. Compare `predict_proba` scores at threshold 0.5.

All labels are valid, so every row remains. The cleaning rules change one or more predictors in 1,348 rows. Screening bounds are project assumptions, not clinical reference ranges. Matching feature profiles stay in one partition, but profile matching does not prove patient identity.

## What each model learns

| Model | What it learns | Settings used |
|---|---|---|
| Logistic Regression | A weighted sum of inputs passed through a sigmoid | `C=1`; continuous inputs standardized |
| Decision Tree | A sequence of feature-threshold questions | Maximum depth 8; minimum 100 rows per leaf |
| Random Forest | An average of many trees trained on bootstrap samples and random feature subsets | 600 trees; `max_features='sqrt'`; minimum 20 rows per leaf |
| XGBoost | Trees added in sequence using gradient information | 500 depth-3 trees; learning rate 0.03; row and column subsampling |
| CatBoost | Trees added one after another to correct the current score | 400 trees; depth 5; learning rate 0.05; L2 leaf regularization 5 |

Logistic Regression needs scaled numeric inputs because input magnitudes affect its optimization and regularization. Tree splits use thresholds, so Decision Tree, Random Forest, XGBoost, and CatBoost do not need scaling. Imputation and gender encoding fit within each training fold.

CatBoost handles its categorical inputs internally and uses native numeric missing-value handling. This saved fit uses symmetric trees and Plain boosting. Its binary categorical fields use one-hot handling at the configured limit of two. Cholesterol and glucose remain ordinal numeric codes.

## Read the scores

ROC-AUC measures how well scores rank positive records above negative records across thresholds. Accuracy measures the share of correct labels at the chosen threshold. They answer different questions.

## Test metrics by class

P/R/F1 means precision, recall, and F1 in that order. Class 0 is the negative label; class 1 is the positive label. Bold numbers are the highest value for that measure among the five models.

| Model | ROC-AUC | Avg. precision | Accuracy | Class 0 P/R/F1 | Class 1 P/R/F1 | Macro avg P/R/F1 | Weighted avg P/R/F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.78917 | 0.77103 | 0.72723 | 0.707 / 0.778 / 0.740 | 0.752 / 0.677 / 0.713 | 0.730 / 0.727 / 0.727 | 0.730 / 0.727 / 0.727 |
| Decision Tree | 0.79306 | 0.77139 | 0.72745 | 0.701 / **0.793** / 0.744 | **0.762** / 0.662 / 0.708 | 0.731 / 0.727 / 0.726 | 0.731 / 0.727 / 0.726 |
| Random Forest | 0.79843 | 0.78800 | 0.73323 | 0.718 / 0.769 / 0.743 | 0.751 / 0.697 / 0.723 | 0.734 / 0.733 / 0.733 | 0.734 / 0.733 / 0.733 |
| XGBoost | 0.79956 | 0.78436 | 0.73538 | 0.718 / 0.777 / 0.746 | 0.757 / 0.694 / 0.724 | 0.737 / 0.735 / 0.735 | 0.737 / 0.735 / 0.735 |
| CatBoost | **0.80415** | **0.78990** | **0.73888** | **0.722** / 0.776 / **0.748** | 0.758 / **0.701** / **0.729** | **0.740** / **0.739** / **0.738** | **0.740** / **0.739** / **0.739** |

The complete report also includes support for each class and the confusion-matrix counts. Class 1 recall is general positive-class recall; class 0 recall is specificity. Macro averages give both classes equal weight, while weighted averages account for class support. See [test metrics](../results/comparison_test.csv), [five-fold metrics](../results/comparison_cv.csv), and the executed [model comparison notebook](../notebooks/02_project_report.ipynb).

At threshold 0.5, CatBoost leads on ROC-AUC, accuracy, recall, and F1. Decision Tree leads on precision and specificity. A model can lead on some measures and trail on others because each metric counts errors differently.

## Limitations

The source population and gender-code meanings are undocumented in the local files. The screening limits are project assumptions. The test split was consulted in earlier experiments, and no independent dataset or clinical validation was used. The demo compares predicted and observed rates in ten score bands, but only on that same test split. Feature importance describes fitted predictions; it does not show that a feature causes the label.

## Suggested reading order

Start with the cleaning and saved split, then Logistic Regression and the single Decision Tree. Random Forest averages many trees, while XGBoost and CatBoost add them sequentially. [Model explanations](MODEL_EXPLANATIONS.md) covers each one in detail.
