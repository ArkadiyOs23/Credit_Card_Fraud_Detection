# Credit card fraud detection

Fraud is rare: 492 of 284,807 card transactions in this dataset, or 0.17%. I compared two ways to pick features and three models to see which one finds the most fraud without blocking normal customers.

Stack: Python, pandas, scikit-learn, imbalanced-learn, matplotlib.

## Results

Logistic regression on 20 features came first. On the test sample it found 90.4% of fraud and raised a false alarm on 0.7% of normal transactions.

![Confusion matrix of the best model](images/04_confusion_matrix.png)

| Features | Model | CV ROC-AUC | Test ROC-AUC | F1 (fraud) | Fraud found | False alarms |
|---|---|---|---|---|---|---|
| ANOVA, 20 | Logistic regression | 0.984 | 0.985 | 0.943 | 90.4% | 0.7% |
| ANOVA, 20 | Linear SVM | 0.982 | 0.984 | 0.934 | 88.4% | 0.5% |
| ANOVA, 20 | Random forest | 0.981 | 0.986 | 0.931 | 87.6% | 0.3% |
| Correlation, 10 | Logistic regression | 0.983 | 0.986 | 0.928 | 88.0% | 0.8% |
| Correlation, 10 | Linear SVM | 0.981 | 0.985 | 0.928 | 87.4% | 0.5% |
| Correlation, 10 | Random forest | 0.981 | 0.982 | 0.925 | 86.4% | 0.2% |

The models are close, so the choice depends on what costs more. Logistic regression finds more fraud and is easy to explain. Random forest on 10 features makes fewer false alarms, which helps if every alarm goes to a person or blocks a card.

Ten features do almost as well as twenty. V17, V14 and V12 carry the strongest signal in both methods.

![ROC curves of three models](images/03_roc.png)

## How it works

1. Pick features. One set has the 10 features with the highest correlation with fraud, the other has the 20 with the highest ANOVA score.
2. Balance the classes. I undersample normal transactions, then add synthetic fraud rows with SMOTE. The sample has 4,920 normal and 2,460 fraud rows.
3. Split it 80/20 and train logistic regression, a linear SVM and a random forest.
4. Compare them with cross-validation (10 folds, 3 repeats), ROC-AUC, F1 and the confusion matrix. I don't rely on accuracy, because a model that never finds fraud would score 99.83% on the original data.

![Correlation of each feature with fraud](images/01_correlation.png)

## Limitations

- I balanced the data before the split, so the test sample has synthetic rows too. The scores are good for comparing models, but they are optimistic for real traffic.
- Real traffic has far fewer frauds per normal transaction. A 0.7% false alarm rate on all 284,315 normal transactions would mean about 2,000 false alarms in two days, against about 440 frauds found. The threshold needs tuning on unbalanced data before real use.
- Sampling is random, so the scores change a little between runs. In 20 repeats the test ROC-AUC of the best model stayed between 0.980 and 0.992.
- The data covers two days, and the features are anonymized, so I can't explain fraud patterns in business terms.

## Files

```
notebooks/fraud_detection.ipynb   full analysis with charts
images/                           charts
requirements.txt                  package versions
```

## How to run

```bash
git clone https://github.com/ArkadiyOs23/Credit_Card_Fraud_Detection.git
cd Credit_Card_Fraud_Detection
pip install -r requirements.txt
```

Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), put it in a new `data` folder and open the notebook:

```bash
jupyter notebook notebooks/fraud_detection.ipynb
```

## Data

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) by the Machine Learning Group of ULB: transactions by European cardholders in September 2013. The file is about 150 MB, so it is not in the repository.
