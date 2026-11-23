# Questions to practise

**What does the model predict?**

The supplied binary `cardio` label in the dataset. The project does not predict a future event or make a diagnosis.

**Why clean the data if there are no empty cells?**

Some recorded measurements are invalid or inconsistent. We mask those predictor values and keep all rows with valid labels.

**Why keep matching profiles in one split?**

Identical prepared feature profiles could otherwise occur in training and evaluation. Grouping them limits that form of leakage. It does not confirm patient identity.

**Why compare these five models?**

Logistic Regression gives a simple weighted-score baseline. Decision Tree shows one set of learned rules. Random Forest averages many trees. XGBoost and CatBoost add trees sequentially.

**Why scale only Logistic Regression?**

Scaling helps its coefficient-based optimization and regularization. Trees split on feature thresholds and do not need standardized inputs.

**What did XGBoost add?**

XGBoost scored a test ROC-AUC of 0.79956.

**Why choose CatBoost?**

It had the highest mean training-fold ROC-AUC and test ROC-AUC in the fixed comparison. Decision Tree had higher precision and specificity, so CatBoost does not lead on every metric.

**What are class 0 recall and class 1 recall?**

Class 1 recall is the share of positive labels correctly found. Class 0 recall is specificity: the share of negative labels correctly rejected. Macro averages weight both classes equally; weighted averages account for how many examples each class has.

**What is the difference between ROC-AUC and accuracy?**

ROC-AUC measures how well scores rank positive records above negative records over possible thresholds. Accuracy measures the share of correct labels at the chosen threshold. CatBoost's test ROC-AUC is 0.80415; its accuracy at 0.5 is 73.89%.

**Was the test split independent?**

No. It was consulted during earlier experiments. We report these scores as follow-up comparisons and do not use them as independent validation.

**What are the main limitations?**

The source population and gender-code meanings are undocumented locally. Screening limits are project assumptions. No independent dataset, clinical validation, or calibration study was used.
