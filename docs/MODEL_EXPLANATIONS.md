# Model explanations for the cardio project

This guide explains the five classifiers used in the project, their actual settings, how to describe them, and the questions that may come up in a presentation.

## The task in one minute

The project uses supervised binary classification. Each example contains 12 examination and lifestyle fields, and the target is the dataset's supplied `cardio` label: 0 or 1. A model learns patterns between the fields and labels in training data, then produces a score for class 1 on new rows.

The project does not predict a future cardiovascular event or make a diagnosis. It predicts the supplied label in this dataset.

The same saved train/test split is used for all five models. Model comparisons also use five stratified, group-aware folds on the training data. At the final threshold of 0.5, a score at least 0.5 is classified as class 1. The test split was consulted in earlier experiments, so its results are follow-up comparisons rather than an untouched independent validation.

## A few terms first

- **Feature:** an input field supplied to a model.
- **Target or label:** the value the model is asked to predict, here `cardio`.
- **Fit or training:** adjusting a model using examples with known labels.
- **Probability score:** the model's estimated score for class 1. It is useful for ranking examples; it is not automatically a clinically calibrated risk.
- **Threshold:** the cutoff used to turn a score into a class. This project uses 0.5.
- **Overfitting:** learning details specific to the training examples that do not carry over to new examples.
- **Regularization:** a constraint or penalty that discourages an unnecessarily complex fit.

## At a glance

| Model | Basic idea | Project settings |
|---|---|---|
| Logistic Regression | Weighted sum of inputs, converted to a score from 0 to 1 | `C=1`, `max_iter=2000`; continuous fields standardized |
| Decision Tree | A learned sequence of questions about feature values | `max_depth=8`, `min_samples_leaf=100` |
| Random Forest | Combines predictions from many randomized trees | `n_estimators=600`, `max_features="sqrt"`, `min_samples_leaf=20` |
| XGBoost | Adds shallow trees in sequence to correct earlier predictions | `n_estimators=500`, `max_depth=3`, `learning_rate=0.03`, row and column sampling `0.8` |
| CatBoost | Boosted trees with built-in categorical and numeric missing-value handling | `iterations=400`, `depth=5`, `learning_rate=0.05`, `l2_leaf_reg=5` |

The exact model construction is in `src/cardio_project/pipeline.py`; project-wide and CatBoost settings are in `config/project.json`.

## 1. Logistic Regression

### How it works

Logistic Regression multiplies each input by a learned weight, adds the weighted values and an intercept, and passes the result through a sigmoid function. The sigmoid maps any real-valued result to a number between 0 and 1. The result is used as the score for class 1.

In simplified form:

`score = sigmoid(weighted sum of input values + intercept)`

If the score is 0.72, the project predicts class 1 because 0.72 is above the 0.5 threshold. A score is not necessarily a well-calibrated medical probability.

### Project settings and their meaning

- `C=1`: controls the strength of L2 regularization. In scikit-learn, smaller `C` means stronger regularization. Regularization discourages very large coefficients.
- `max_iter=2000`: allows the fitting algorithm up to 2,000 iterations to converge.
- `random_state=42`: fixes randomness where applicable for reproducibility.
- Continuous fields are standardized after median imputation. Standardization puts numeric fields on comparable scales.
- Ordinal and binary fields are filled with their most frequent training value. Gender is filled and one-hot encoded. These preprocessing steps are fit inside each training fold.

### What it can and cannot learn

It is a useful baseline and its weights give a relatively direct view of how inputs relate to the model's score. The basic model assumes a linear relationship between the inputs and the log-odds of class 1. It can miss nonlinear patterns or interactions unless those are represented in the input features.

### Short oral explanation

> Logistic Regression learns a weight for each input, adds them together, and uses a sigmoid to produce a class 1 score. We standardize its continuous inputs because their scales affect coefficient fitting and regularization.

## 2. Decision Tree

### How it works

A Decision Tree repeatedly chooses a feature and a cutoff that split the training examples into groups. It keeps splitting until it reaches a stopping rule. To predict a row, it follows the answers to those learned questions to a leaf. The leaf's training examples determine the class score.

You can picture it as a flowchart: answer one question, follow a branch, answer another, and reach an outcome.

### Project settings and their meaning

- `max_depth=8`: limits the longest path of questions to eight levels.
- `min_samples_leaf=100`: requires at least 100 training examples in each leaf.
- `random_state=42`: fixes randomness where applicable.
- The same missing-value handling and gender encoding used for the other non-CatBoost models are applied. Inputs are not standardized because tree splits depend on ordering and cutoffs, not the unit of measurement.

### What it can and cannot learn

A tree can represent nonlinear cutoffs and combinations of features, and its decisions can be inspected as rules. A single tree can be unstable: small changes to training data may produce different splits. Deep trees can overfit, which is why this project limits depth and leaf size.

### Short oral explanation

> A Decision Tree learns a flowchart of feature questions. Each row follows the branches to a leaf, where the model gets its class score. We cap the depth at eight and require 100 rows per leaf to limit overly specific rules.

## 3. Random Forest

### How it works

A Random Forest trains many Decision Trees. Each tree receives a bootstrap sample: a random sample of training rows drawn with replacement. At each split, it considers a random subset of the features. The forest combines the trees' scores to produce its final class score.

The random samples and feature subsets make the trees differ. Combining many different trees usually makes the result less dependent on any one tree's quirks.

### Project settings and their meaning

- `n_estimators=600`: trains 600 trees.
- `max_features="sqrt"`: at each split, considers a randomly selected subset of features sized according to the square root of the available feature count.
- `min_samples_leaf=20`: each leaf must contain at least 20 training rows.
- `n_jobs=1`: uses one job for fitting.
- `random_state=42`: makes the randomized training repeatable.
- Inputs are imputed and gender is one-hot encoded, but features are not standardized.

### What it can and cannot learn

It can capture nonlinear patterns and interactions without depending on a single tree. It is usually harder to explain than one tree, and fitting or storing hundreds of trees costs more. Feature importance can describe how the fitted forest used inputs, but it does not establish causation.

### Short oral explanation

> Random Forest trains many trees on randomized samples and feature subsets, then combines their scores. Averaging across trees makes the result less dependent on one particular tree.

## 4. XGBoost

### How it works

XGBoost is a gradient-boosted tree model. It starts with an initial prediction and adds trees one at a time. Each new tree is trained to improve the current predictions, using gradients of the loss to determine useful corrections. The learning rate controls how much each new tree changes the combined model.

This is different from Random Forest: Random Forest trees are trained as a collection and combined; boosting adds trees sequentially, with later trees responding to the current model's errors.

### Project settings and their meaning

- `n_estimators=500`: adds up to 500 trees.
- `max_depth=3`: limits each tree to depth three, keeping individual corrections shallow.
- `learning_rate=0.03`: scales down each tree's contribution, so the model updates gradually.
- `subsample=0.8`: each tree uses a random 80% sample of training rows.
- `colsample_bytree=0.8`: each tree uses a random 80% sample of features.
- `min_child_weight=1`: sets a lower bound on the amount of training weight needed in a child node.
- `reg_alpha=0`: no L1 penalty is applied.
- `reg_lambda=5`: applies L2 regularization to tree weights.
- `objective="binary:logistic"`: fits a binary classifier that outputs class 1 scores.
- `eval_metric="auc"`: uses AUC as the evaluation metric specified to XGBoost.
- `tree_method="hist"`: uses XGBoost's histogram-based tree construction method.
- `n_jobs=4`, `random_state=42`, `verbosity=0`: use up to four jobs, a fixed random seed, and quiet output.
- Inputs are imputed and gender is one-hot encoded; features are not standardized.

### What it can and cannot learn

Boosting can build complex patterns through many small corrections. Its depth, learning rate, sampling, and regularization settings help control how strongly it fits the training data. It is less transparent than a small tree, and many interacting settings make it harder to explain.

### Short oral explanation

> XGBoost adds shallow trees one after another. Each tree adjusts the current predictions using gradient information. Our low learning rate makes each adjustment small, while row and feature sampling add variation between trees.

## 5. CatBoost

### How it works

CatBoost is also a gradient-boosted tree model. It adds trees sequentially to improve the current class scores. It has built-in methods for categorical features and numeric missing values. In this project, CatBoost receives categorical fields directly, with category codes converted to strings; its numeric missing-value handling is native.

CatBoost uses symmetric, or oblivious, trees in this saved model. In a symmetric tree, the same split condition is used at each level across the branches. This gives the tree a regular structure.

### Project settings and their meaning

- `iterations=400`: builds 400 boosting iterations/trees.
- `depth=5`: sets tree depth to five.
- `learning_rate=0.05`: scales the contribution of each new tree.
- `l2_leaf_reg=5`: applies L2 regularization to leaf values.
- `random_strength=1`: adds randomness to split scoring during training.
- `random_seed=42`: fixes the random seed.
- `loss_function="Logloss"`: optimizes binary log loss.
- `cat_features`: tells CatBoost which fields are categorical.
- `verbose=False`, `allow_writing_files=False`, `thread_count=4`: suppresses training output, prevents auxiliary file writing, and limits training to four threads.
- The saved fit uses Plain boosting and symmetric trees. Binary categorical fields use one-hot handling at the configured limit of two. Cholesterol and glucose stay ordinal numeric codes.

### What it can and cannot learn

It can learn nonlinear patterns and interactions, handle categorical inputs within the model, and handle numeric missing values natively. Its fitted behavior is still complex and does not prove that any input causes the label. The fact that it scored highest in this comparison does not establish medical usefulness.

### Short oral explanation

> CatBoost adds trees in sequence to improve earlier predictions. It can handle categorical fields and numeric missing values within the model. In our comparison it had the highest ROC-AUC, though the test set had already been consulted in earlier experiments.

## Histogram Gradient Boosting vs XGBoost

These names can sound like two completely different learning ideas. They are both gradient-boosted tree approaches. The main distinction is the implementation and the available controls.

### What “histogram” means

To choose a tree split, a model needs candidate cutoffs for feature values. A histogram-based method groups numeric values into a limited number of bins, then searches the bins for useful splits. This avoids repeatedly considering every distinct value, which can make training faster on larger datasets. Binning is an approximation: the chosen cutoff is among the bin boundaries, rather than every possible value.

### The important detail in this project

The project's XGBoost model sets `tree_method="hist"`. So the project already uses XGBoost's histogram-based tree construction. “Histogram Gradient Boosting” versus “XGBoost” is not a clean contrast between histogram methods and non-histogram methods here.

If someone means scikit-learn's `HistGradientBoostingClassifier`, then the comparison is between that specific scikit-learn implementation and XGBoost's implementation. Both build trees sequentially and can use histogram-based split finding. They differ in implementation, defaults, parameter names, supported features, and integration with the rest of their libraries. XGBoost has many explicit controls for regularization, sampling, and tree construction. Scikit-learn's estimator fits into the usual scikit-learn workflow. Neither is automatically better; performance and speed depend on the data, settings, and hardware.

### Short answer for a presentation

> Both are gradient-boosted tree methods. Histogram methods group numeric values into bins to speed up split search. Our XGBoost model already uses its histogram tree method, so the difference from scikit-learn's HistGradientBoostingClassifier is mainly the implementation and its settings, not the basic boosting idea.

The scikit-learn documentation describes histogram gradient boosting as using bins to find candidate splits and notes its speed advantage on larger datasets. XGBoost documents `tree_method="hist"` as its histogram-based approximate tree method. See the [scikit-learn ensemble guide](https://scikit-learn.org/stable/modules/ensemble.html) and [XGBoost tree parameters](https://xgboost.readthedocs.io/en/stable/parameter.html).

## Comparing the models

| Question | Logistic Regression | Decision Tree | Random Forest | XGBoost | CatBoost |
|---|---|---|---|---|---|
| Learns weights for a formula? | Yes | No | No | No | No |
| Uses tree splits? | No | Yes | Yes | Yes | Yes |
| Builds trees in sequence? | No | No | No | Yes | Yes |
| Handles categories internally in this project? | No | No | No | No | Yes |
| Main explanation challenge | What coefficients mean | Many branching rules | Hundreds of trees | Sequential corrections | Sequential corrections and category handling |

The comparison used the same data split and validation folds, so the scores are comparable within this experiment. CatBoost had the best test ROC-AUC (0.80415), average precision (0.78990), accuracy (0.73888), class 1 recall (0.701), and class 1 F1 (0.729) among the five. Decision Tree had the best class 1 precision (0.762) and class 0 recall, also called specificity (0.793). No model led on every metric.

ROC-AUC measures how well scores rank positive examples above negative ones across thresholds. Accuracy measures the fraction correctly classified at one chosen threshold, here 0.5. They measure different things.

## Common presentation questions

### Why compare these five models?

They provide different learning approaches: a weighted formula, one tree, a collection of trees, and two sequential boosting methods. Testing them on the same folds lets us compare these approaches on this dataset.

### Why scale only Logistic Regression?

The coefficient-based fitting and regularization are affected by input magnitudes. Tree splits depend on whether values fall above or below cutoffs, so standardizing the features is unnecessary for the tree models.

### What is the difference between Random Forest and boosting?

Random Forest trains many varied trees and combines their outputs. Boosting trains trees in sequence; each new tree adjusts the current model. XGBoost and CatBoost are boosting methods.

### Why use both cross-validation and a test set?

Cross-validation compares models across several training/validation folds. A separate test set can provide a final check after model choices are fixed. In this project, the test set was consulted during earlier experiments, so it is not a fully untouched final check.

### Is a score of 0.8 an 80% chance of disease?

No. Here, ROC-AUC of about 0.8 means the model ranks a randomly chosen positive example above a randomly chosen negative example about 80% of the time, subject to the metric's usual interpretation. It does not mean the model's individual scores are calibrated probabilities, and it does not establish clinical performance.

### Does feature importance show what causes cardiovascular disease?

No. It describes how a fitted model used the features for prediction. This project is observational prediction and does not establish causal relationships.

### What are the main limitations?

The source population and the meaning of the gender codes are undocumented in the local project files. The data screening limits are project assumptions rather than clinical reference ranges. The work has no independent dataset, clinical validation, or calibration study. The test set was used in earlier experiments.

## One-minute model summary to practise

> We compared five classifiers for the dataset's existing binary `cardio` label. Logistic Regression learns a weighted formula. A Decision Tree learns a flowchart of questions. Random Forest averages many randomized trees. XGBoost and CatBoost add trees sequentially to improve earlier predictions. We used the same split and five group-aware folds for comparison. CatBoost had the highest ROC-AUC in our recorded results, but the test split had been consulted earlier, and the project has no clinical validation.

## Where to check the project details

- Model and preprocessing construction: [`pipeline.py`](../src/cardio_project/pipeline.py)
- Project seed, split count, threshold, and CatBoost settings: [`project.json`](../config/project.json)
- Scores and broader pipeline context: [`STUDY_GUIDE.md`](STUDY_GUIDE.md)
- Practice questions: [`QUESTIONS_AND_ANSWERS.md`](QUESTIONS_AND_ANSWERS.md)
