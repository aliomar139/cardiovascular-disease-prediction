# Presentation Cheat Sheet: Concepts, Metrics, and Questions

Use the levels in order when studying. The examples and numbers come from this project.

> **Important wording:** Class 0 means the dataset's negative label; class 1 means its positive label. The project predicts the supplied `cardio` label. The files do not establish that each row represents a clinically confirmed healthy or sick patient, so do not present model errors as measured medical harm.

## Level 1: The Foundation — The Confusion Matrix

Every classification metric begins with four counts. In this project, **rows are predicted labels** and **columns are actual labels**.

| Predicted \\ Actual | Positive (1) | Negative (0) |
|---|---:|---:|
| **Positive (1)** | TP = 4,906 | FP = 1,566 |
| **Negative (0)** | FN = 2,090 | TN = 5,439 |

These are CatBoost's test-set counts at the 0.5 cutoff.

- **TP — True Positive:** predicted class 1; actual label is 1.
- **TN — True Negative:** predicted class 0; actual label is 0.
- **FP — False Positive:** predicted class 1; actual label is 0.
- **FN — False Negative:** predicted class 0; actual label is 1.

If this were used in a screening setting, an FP could lead to extra follow-up, while an FN could mean a positive label was missed. This project did not test real clinical consequences or patient outcomes.

**Quick check:** Each row total is a prediction count. Each column total is an actual-label count. There were 7,005 actual negatives and 6,996 actual positives in the test set.

## Level 2: Threshold-Dependent Metrics — At `p(class 1) >= 0.5`

The model estimates a probability. The project converts it into a class using 0.5: probability at least 0.5 predicts class 1; below 0.5 predicts class 0. The metrics below describe that particular cutoff.

### 1. Accuracy

**The question:** Out of all test records, what fraction did the model label correctly?

**Formula:** `(TP + TN) / (TP + TN + FP + FN)`

**CatBoost here:** `(4,906 + 5,439) / 14,001 = 73.89%`.

**What it tells us:** The share of all predictions that match the supplied labels.

**Limit:** Accuracy can hide poor performance on a rare class. Here the classes are nearly balanced, so it is useful, but we still inspect precision and recall for each class.

### 2. Recall / Sensitivity / True Positive Rate — Class 1

**The question:** Of the records whose actual label is positive, what share did the model predict positive?

**Formula:** `TP / (TP + FN)`

**CatBoost here:** `4,906 / (4,906 + 2,090) = 70.13%`.

**What it tells us:** How many positive labels the model finds. A lower recall means more false negatives. Recall is often called sensitivity when class 1 is the condition being screened for; here it refers only to the dataset label.

### 3. Specificity / True Negative Rate — Class 0 Recall

**The question:** Of the records whose actual label is negative, what share did the model predict negative?

**Formula:** `TN / (TN + FP)`

**CatBoost here:** `5,439 / (5,439 + 1,566) = 77.64%`.

**What it tells us:** How many negative labels the model correctly rejects. Decision Tree had the highest test specificity: **79.30%**.

### 4. Precision / Positive Predictive Value — Class 1

**The question:** Of the records the model predicted positive, what share actually have the positive label?

**Formula:** `TP / (TP + FP)`

**CatBoost here:** `4,906 / (4,906 + 1,566) = 75.80%`.

**What it tells us:** How reliable positive predictions were in this test set. Decision Tree had the highest class 1 precision: **76.15%**.

### 5. Negative Predictive Value (NPV) — Class 0 Precision

**The question:** Of the records the model predicted negative, what share actually have the negative label?

**Formula:** `TN / (TN + FN)`

**CatBoost here:** `5,439 / (5,439 + 2,090) = 72.24%`.

This is class 0 precision. It describes agreement with the negative label in this dataset; it is not a guarantee that a person is disease-free.

### 6. F1 Score — Class 1

**The question:** How does the model balance positive precision and positive recall?

**Formula:** `2 * (precision * recall) / (precision + recall)`

**CatBoost here:** **72.85%**.

F1 is a harmonic mean: it falls when either precision or recall is low. It is useful when both matter, but it does not include true negatives.

### 7. Macro Average vs. Weighted Average

The classification report calculates these for precision, recall, and F1.

- **Macro average:** calculate the score for class 0 and class 1, then average them equally: `(score_0 + score_1) / 2`.
- **Weighted average:** average the class scores after weighting each by its support, or number of actual records in that class.

The test supports are 7,005 for class 0 and 6,996 for class 1. Since these are nearly equal, macro and weighted averages are very close. CatBoost's macro F1 is **73.85%**; weighted F1 is also about **73.85%**.

### 8. Support

**Support** is the number of actual examples for each class. It is not a score. Here the test set contains 7,005 class 0 records and 6,996 class 1 records.

### What changes when the threshold changes?

Lowering the threshold makes the model predict class 1 more often. That usually finds more positive labels, while also creating more false positives. Raising it usually reduces false positives but can miss more positive labels. The project's 0.5 cutoff is a fixed comparison choice, not a threshold selected for a clinical purpose.

## Level 3: Threshold-Independent Ranking Metrics

These use the model's probabilities over many possible cutoffs, rather than relying on one chosen cutoff.

### 1. ROC-AUC

**What it measures:** How well the model ranks positive-labeled records above negative-labeled records across thresholds.

**Intuition:** Select one class 1 record and one class 0 record at random. ROC-AUC is approximately the chance that the model gives the class 1 record the higher score (with ties conventionally counted as half).

- `0.5` is about random ranking.
- `1.0` is perfect ranking on the evaluated records.
- **CatBoost here:** mean training CV ROC-AUC **0.80196**; test ROC-AUC **0.80415**.

ROC-AUC of 0.80415 does **not** mean 80.4% accuracy. It describes ranking across thresholds, not correct classes at 0.5.

### 2. Average Precision

**What it summarizes:** Precision as recall increases across probability thresholds. It focuses on performance for the positive class and complements ROC-AUC.

**CatBoost here:** test average precision **0.78990**, the highest among the five final models.

The project's `average_precision` score summarizes the precision-recall curve; it is not the same as class 1 precision at 0.5, which is 75.80%.

## Level 4: The Data and Evaluation Design

### What did we have before modeling?

- 70,000 records and 13 original columns, including an ID and the target.
- A binary target called `cardio`; 35,021 rows are class 0 and 34,979 are class 1.
- 12 prepared predictors: age in years, height, weight, systolic and diastolic pressure, BMI, cholesterol, glucose, gender, smoking, alcohol use, and activity.
- All target labels were valid. Cleaning changed or masked one or more predictors in 1,348 rows; it did not remove rows.

### Why did the split have 55,999 training rows and 14,001 test rows?

The saved split keeps identical prepared feature profiles together. It assigns groups as whole units so matching profiles do not cross the train/test boundary. Group sizes cannot always be divided to land on exact row counts, so this split is one row away from 56,000/14,000. The total remains 70,000.

The training portion uses five-fold stratified group cross-validation. It rotates which training groups are held out for validation while keeping matching profiles together.

**Why the counts are not exactly 80/20:** an ordinary row-wise split could make 56,000/14,000 exactly. This split moves profile groups as whole units. The group boundaries produced 55,999/14,001 instead, a one-row difference from the exact split.

### What happened during cleaning?

The pipeline checks category codes, masks non-positive measurements and inconsistent pressure pairs, and applies project screening bounds to pressure, height, and weight. These are project rules, not medical standards. Age is changed from days to years; BMI is derived as `weight_kg / height_m ** 2`. All valid-label rows remain. Missing continuous fields are imputed with the median; other fields use the most frequent value. These steps are fit inside each training fold to avoid learning preprocessing values from validation records.

### How one record moves through the project

1. **Read:** check the raw file and its expected columns.
2. **Prepare:** clean values, derive age and BMI, and assign profile groups.
3. **Split:** restore the saved train/test assignment; keep the test data out of the training folds.
4. **Fit:** train preprocessing and classifier on a training fold.
5. **Validate:** score on the fold left out of fitting; repeat for five folds.
6. **Compare:** use mean fold scores to compare the fixed models.
7. **Evaluate:** calculate follow-up metrics on the saved test split at 0.5.

`X` means the input features; `y` means the target label. `fit` learns the model from examples. `predict_proba` returns class probabilities. Applying a threshold to those probabilities produces predicted class labels.

### What is data leakage?

Leakage happens when information from validation or test data influences training or model selection. The project fits imputation and preprocessing within training folds and keeps matching profiles grouped. However, the test split was consulted in earlier experiments, so it is not independent confirmation. State this limitation openly.

## Level 5: The Five Models — The Idea and Our Context

### Logistic Regression — The weighted-score baseline

It gives each input a learned weight, adds the weighted inputs into a score, then converts the score into a probability with a sigmoid. It gives us a relatively simple baseline. It is called “regression,” but the sigmoid and cutoff make this a classification model.

**Our settings:** `C=1` controls inverse regularization strength; `max_iter=2000` is the optimizer's iteration limit. Continuous inputs are standardized because feature scale affects coefficient fitting.

### Decision Tree — A sequence of questions

It learns feature thresholds such as “is systolic pressure above this value?” and follows branches until it reaches a class prediction. It can capture nonlinear patterns and is easier to inspect than an ensemble.

**Our settings:** `max_depth=8` limits the length of rule paths; `min_samples_leaf=100` requires a substantial number of training rows in each final leaf. These limits reduce overfitting.

### Random Forest — Many independent trees averaged together

It trains trees using different row samples and feature subsets, then averages their predictions. Averaging makes the result less dependent on the quirks of one tree.

**Our settings:** `n_estimators=600` is the number of trees; `max_features="sqrt"` randomizes the features considered at each split; `min_samples_leaf=20` prevents very small leaves.

### XGBoost — Trees that correct the current model

It adds trees one by one. Each new tree uses gradient information from the loss to improve the current predictions. It works well as a structured-data model and can learn feature interactions.

**Our settings:** `n_estimators=500` trees, `max_depth=3`, `learning_rate=0.03`, `subsample=0.8`, `colsample_bytree=0.8`, `min_child_weight=1`, and `reg_lambda=5`. The shallow trees and regularization limit complexity; row and feature sampling add variation.

**What is the total weight of an XGBoost node?** Rows contribute Hessian weights to the loss calculation. A node's total weight is the sum of those values for rows in that node. `min_child_weight=1` sets the minimum sum required to create a child. It is not simply a minimum patient count.

### CatBoost — Sequential trees with built-in category handling

It also adds trees in sequence. It can process categorical fields within the model, which is useful for fields such as gender and the binary lifestyle codes.

**Our settings:** `iterations=400` trees, `depth=5`, `learning_rate=0.05`, `l2_leaf_reg=5`, `random_strength=1`, and `random_seed=42`. Learning rate controls each tree's step size; L2 regularization limits large leaf corrections; random strength adds controlled randomness to split selection.

The model treats gender, smoking, alcohol use, and activity as categorical. Cholesterol and glucose remain ordinal numeric codes. The fitted model uses symmetric trees and Plain boosting.

Its configured `one_hot_max_size=2` permits one-hot handling for categorical fields with at most two values. CatBoost also has native handling for missing numeric values in this saved fit.

### The key model distinction

- A **single tree** learns a sequence of rules.
- A **Random Forest** averages many trees built largely independently (bagging).
- **XGBoost and CatBoost** build trees in sequence, with later trees improving the current ensemble (boosting).

## Level 6: Tuning and Model Choice

Settings are selected using validation folds from the training data. In the project search records, four Random Forest settings and four XGBoost settings were compared with five-fold group CV. A broader search screened 24 candidates with three-fold group CV, then checked leading candidates with five-fold group CV.

For CatBoost, a selected 400-iteration, depth-5 candidate scored **0.80200** mean confirmation CV ROC-AUC. A 700-iteration, depth-5 candidate with extra pressure features scored **0.80208**, a difference of about **0.00008**. The predeclared choice rule allowed a candidate within 0.0005 of the top AUC and chose the simpler eligible one, using `iterations * 2 ** depth` as a complexity estimate. The 400-tree choice uses about 43% fewer trees. That is a practical complexity choice, not proof the scores are statistically identical.

The final five-model comparison reports CatBoost mean CV ROC-AUC of **0.80196**. The 0.80200 value above is from the separate tuning confirmation run.

### Why was the neural network dropped?

An earlier neural-network run had mean CV ROC-AUC **0.78211**, below the final tree ensembles. It converged in only two of five folds before its 250-iteration limit; its earlier test ROC-AUC was 0.78848. It was dropped based on those project results. This does not mean neural networks are always unsuitable for tabular data.

Other tested alternatives included LightGBM, HistGradientBoosting, Extra Trees, and spline Logistic Regression. SVM and KNN could be tested in a later comparison, but are not part of this final five-model result.

### Why choose CatBoost?

It had the highest mean training-fold ROC-AUC and the highest recorded test ROC-AUC among the five final models. Its test lead over XGBoost was small. Decision Tree had better class 1 precision and specificity, so “best” depends on which error or metric matters.

### Full test-set comparison

P/R/F1 means precision, recall, and F1. Class 0 is the negative label; class 1 is the positive label. Values below are rounded from the saved test results.

| Model | ROC-AUC | Avg. precision | Accuracy | Class 0 P/R/F1 | Class 1 P/R/F1 | Macro P/R/F1 | Weighted P/R/F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.78917 | 0.77103 | 72.72% | 0.707 / 0.778 / 0.740 | 0.752 / 0.677 / 0.713 | 0.730 / 0.727 / 0.727 | 0.730 / 0.727 / 0.727 |
| Decision Tree | 0.79306 | 0.77139 | 72.74% | 0.701 / **0.793** / 0.744 | **0.762** / 0.662 / 0.708 | 0.731 / 0.727 / 0.726 | 0.731 / 0.727 / 0.726 |
| Random Forest | 0.79843 | 0.78800 | 73.32% | 0.718 / 0.769 / 0.743 | 0.751 / 0.697 / 0.723 | 0.734 / 0.733 / 0.733 | 0.734 / 0.733 / 0.733 |
| XGBoost | 0.79956 | 0.78436 | 73.54% | 0.718 / 0.777 / 0.746 | 0.757 / 0.694 / 0.724 | 0.737 / 0.735 / 0.735 | 0.737 / 0.735 / 0.735 |
| CatBoost | **0.80415** | **0.78990** | **73.89%** | **0.722** / 0.776 / **0.748** | 0.758 / **0.701 / 0.729** | **0.740 / 0.739 / 0.738** | **0.740 / 0.739 / 0.739** |

## Level 7: Concepts You May Be Asked to Explain

- **Supervised learning:** learn a pattern from examples that already have target labels. Here, each row has measurements and a recorded 0/1 `cardio` label.
- **Feature vs. label:** a feature is an input used to make a prediction; the label is the answer the model learns to predict. The target, ID, source-row, and profile-group fields are not predictors.
- **Classification vs. regression:** classification predicts a category; regression predicts a numeric amount. Logistic Regression is a classification method here because its output is used as a class probability.
- **Hyperparameter vs. learned parameter:** a hyperparameter is a setting chosen before fitting, such as tree depth. A learned parameter is estimated from training records, such as a logistic coefficient or tree split.
- **Overfitting:** the model learns details specific to training rows and performs worse on new rows. Tree depth and leaf-size limits, regularization, subsampling, and validation help reveal or reduce it.
- **Underfitting:** the model is too simple to capture useful structure, so it performs poorly on both training and validation data.
- **Generalization:** how well a fitted model works on records that did not train it. Cross-validation estimates this on training data; external data is stronger evidence.
- **Stratification:** keep class proportions reasonably similar across folds. **Grouping:** keep matching profiles in the same fold. This project uses stratified group folds.
- **Preprocessing leakage:** if imputation or scaling is fit using validation records, information crosses the evaluation boundary. The project fits these steps within each training fold.
- **Regularization:** a penalty that discourages overly large or complex model choices. Logistic `C` controls inverse penalty strength; XGBoost `reg_lambda` and CatBoost `l2_leaf_reg` penalize leaf scores.
- **Feature importance:** a summary of how much fitted predictions depend on each feature under a model-specific method. It is not a causal effect or a clinical risk contribution.
- **Calibration:** whether predictions stated as probabilities match observed frequencies. A model can rank well without having calibrated probabilities; this project did not run a calibration study.
- **Random seed:** a fixed starting value for randomized steps, helping make runs more repeatable. It does not remove every difference caused by software versions or hardware.

## Level 8: Likely Questions from Dr. Kanaan

### “What does your project predict?”

It predicts the dataset's existing binary `cardio` label from the prepared examination and lifestyle fields. It does not predict a future event or diagnose a person.

### “What is supervised learning in your project?”

The training records contain both input fields and known 0/1 labels. Each model learns a relationship from those examples and then estimates the label for held-out records.

### “Why remove the ID from the inputs?”

An ID identifies a row; it is not a measurement intended to describe the record. Letting the model use it could teach arbitrary ID patterns rather than useful relationships.

### “Why clean data if there were no invalid labels?”

The labels were valid, but some predictor values were impossible, inconsistent, or outside project screening bounds. We masked suspect predictors and retained every valid-label row.

### “What is imputation, and why not delete rows with missing measurements?”

Imputation fills a missing input using a rule learned from training data. It lets the model use the other available fields while keeping records; the imputation rule is fit within each training fold.

### “Why convert age and calculate BMI?”

Age in years is easier to interpret than days. BMI combines weight and height into one familiar derived measurement. Both transformations use information already in the record.

### “Why use cross-validation and a test split?”

Cross-validation compares models across several validation folds within training data. A separate test split gives a follow-up estimate on held-out records. In this project the test was previously consulted, which weakens its independence.

### “What is the difference between a fold and the test set?”

A fold is a rotating validation portion of the training data used during model comparison. The test set is a separate saved partition. It should not be used to choose settings; earlier use means these results are not fresh independent evidence.

### What do the mean and standard deviation across folds tell you?

The mean summarizes typical validation performance across the five folds. The standard deviation shows how much the score varied between folds. Five folds give a useful comparison, but do not prove that a small score difference is statistically significant.

### “Why group identical profiles together?”

If matching profiles appear on both sides, evaluation could reward the model for seeing the same input pattern during training. Grouping reduces that risk, although it does not prove rows belong to the same person.

### “Why scale only Logistic Regression?”

Its coefficients and regularization depend on feature magnitudes. Trees compare values with split thresholds, so standardizing inputs is usually unnecessary for them.

### Why encode gender differently from cholesterol and glucose?

For most models, gender is one-hot encoded because its numeric code does not represent an amount. Cholesterol and glucose stay as ordered 1-to-3 codes. That preserves their order but treats their numeric spacing as meaningful; one-hot alternatives could be compared in future work.

### Why not use class weights or oversample the positive class?

The two classes are almost exactly balanced, so the final comparison uses no class weighting or resampling. We still report each class's metrics because balance does not make every type of error equally important.

### “What is the difference between bagging and boosting?”

Bagging builds varied models largely independently and averages them; Random Forest does this with trees. Boosting adds trees sequentially so later trees improve the current model; XGBoost and CatBoost do this.

### “What does the learning rate do?”

It controls how much each boosting tree changes the ensemble. A smaller learning rate makes updates more gradual and often requires more trees.

### “What does tree depth do?”

Depth limits the number of decisions along a path. Deeper trees can capture more detailed patterns but can also fit noise; the XGBoost depth is 3 and CatBoost depth is 5.

### “Why include both XGBoost and CatBoost?”

Both boost trees, but use different implementations and category-handling approaches. Comparing both shows whether the result depends on a particular boosting method.

### “Why these five models?”

They represent a simple linear baseline, one decision tree, a bagged tree ensemble, and two boosted tree methods. This gives us meaningful differences in learning strategy while comparing on the same folds.

### What are features and what is the target?

Features are the 12 prepared inputs, such as age, blood pressure, and lifestyle fields. The target is the recorded `cardio` label that the model learns to predict.

### “Why not use accuracy as the only metric?”

Accuracy hides which class was predicted incorrectly. Recall, specificity, precision, F1, and the confusion matrix show different parts of that error pattern.

### “Was the test set untouched?”

No. It was consulted during earlier experiments. We disclose that and call the scores follow-up comparisons, not independent validation. A fresh external test set would provide stronger evidence.

### “Is CatBoost significantly better?”

We did not run a statistical significance test, and its AUC lead is small. I would say it ranked first in this comparison, not that it is proven significantly better.

### “What does feature importance mean?”

For this CatBoost fit, systolic pressure scored 41.7%, age 20.6%, and cholesterol 11.9% of PredictionValuesChange importance. These values describe how the fitted model uses features; they do not show causation.

### “Does high importance mean the feature causes the label?”

No. Importance describes how the fitted model used the feature to make predictions. It does not establish cause and effect; related features can also share or shift importance.

### “Why report average precision as well as ROC-AUC?”

ROC-AUC summarizes positive-versus-negative ranking using true-positive and false-positive rates. Average precision summarizes precision as recall increases and focuses on the positive class. They emphasize different aspects of ranking.

### Does a high ROC-AUC mean the probabilities are accurate?

No. ROC-AUC measures ranking. Calibration asks whether predicted probabilities match observed frequencies. This project did not evaluate calibration, so we cannot claim the probabilities are reliable individual-risk estimates.

### “Why are average precision and precision different?”

Precision at 0.5 uses one threshold and equals TP divided by predicted positives. Average precision summarizes precision across many thresholds. CatBoost's values are 75.80% and 0.78990, respectively.

### “Why do class 0 recall and class 1 recall have different names?”

Class 1 recall is the positive-class recall, also called sensitivity. Class 0 recall measures how many actual negatives were correctly identified, so it is specificity.

### “Are the probabilities reliable enough to use as individual risk?”

We did not test probability calibration, external validity, or clinical utility. The probabilities are model outputs for this dataset and should not be presented as individual medical risk.

### “Why not use SVM, KNN, or every available model?”

They are possible alternatives, but the final comparison focused on five methods that cover a baseline, a single tree, bagging, and boosting. Any additional method should use the same split and validation process before comparison.

### Could you use this model for screening now?

The project does not establish that. The source population and coding are not fully documented, the test set was previously consulted, and no independent or clinical validation was done. Screening would require a defined use, an external evaluation, and a threshold chosen for its error costs.

### “What are the main limitations?”

The source population and gender-code meanings are undocumented in the local files. The cleaning bounds are project assumptions. The test set was previously consulted, and there is no external dataset, clinical validation, or calibration study.

### “What would you do next?”

Test on a new dataset with documented population and coding, choose a threshold based on a defined use and error costs, check calibration and group-level performance, and review whether the cleaning rules suit that dataset.

## Level 9: The One-Minute Review

1. We predict the dataset's existing label, not a future disease event.
2. There are 70,000 rows, nearly balanced classes, and 12 prepared predictors.
3. We keep matching profiles together, so the saved split is 55,999/14,001 rather than exactly 56,000/14,000.
4. Logistic Regression is the weighted-score baseline; a tree asks rules; Random Forest averages trees; boosting adds corrective trees in sequence.
5. CatBoost led on mean CV ROC-AUC (0.80196) and follow-up test ROC-AUC (0.80415), but the lead was small.
6. At 0.5, CatBoost recall was 70.13%, specificity 77.64%, and accuracy 73.89%.
7. The test set had been consulted before, so these scores are not independent validation.

> **Closing line:** CatBoost ranked first in our fixed comparison, but the result measures agreement with this dataset's labels, not clinical prediction.
