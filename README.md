# Credit card fraud detection

Coursework at the Financial University. I compared three classifiers and two ways to select features on a dataset where fraud is 0.17% of transactions.

Stack: Python, pandas, scikit-learn, imbalanced-learn, seaborn.

## Data

284,807 card transactions, 492 of them fraudulent. `V1` to `V28` are PCA components, `Time` is seconds since the first transaction, `Amount` is the transaction amount and `Class` is the target (1 for fraud).

The file is too large for GitHub (about 150 MB). Download [creditcard.csv](https://drive.google.com/file/d/1lbySE6i78fZfALr5b06IuyGat0favsSJ/view?usp=sharing) and put it next to the notebook.

## What I did

1. Selected features in two ways: 10 features by correlation with the target and 20 by ANOVA F-score.
2. Balanced the classes with undersampling to a 1:10 ratio, then SMOTE to 1:2.
3. Trained logistic regression, SVM and random forest on both feature sets.

## Results

| Model | Features | CV score (ROC-AUC) | Test ROC-AUC | F1 (fraud) |
|---|---|---|---|---|
| Logistic regression | ANOVA | 98.73% | 98.52% | 93% |
| SVM | ANOVA | 98.51% | 98.20% | 92% |
| Random forest | ANOVA | 98.28% | 98.21% | 92% |
| Logistic regression | correlation | 98.30% | 97.96% | 92% |
| SVM | correlation | 98.28% | 97.90% | 92% |
| Random forest | correlation | 98.01% | 97.67% | 92% |

Logistic regression on the ANOVA features scored best, but the models are close.

## What I would change now

I balanced the data before splitting it into train and test. The test set therefore contains synthetic SMOTE samples and far more fraud than real data, so these scores are too optimistic. The right order is to split first, resample only the training part and measure precision and recall on the original class ratio.

The notebook is in Russian.
