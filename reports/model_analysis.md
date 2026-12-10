# Traditional Machine Learning Model Analysis

## 1. Experiment overview

This experiment compares four traditional machine-learning classifiers for binary text classification on Sheet A of the BharatFakeNewsKosh dataset.

- Dataset size: 26,232 records
- Label distribution: 15,913 `True` and 10,319 `False`
- Input text: English-translated statement/claim concatenated with English-translated news body
- Target mapping: `False = 0`, `True = 1`
- Grouping: normalized statements are used as groups so repeated statements remain in the same fold.
- Validation: 5-fold `StratifiedGroupKFold`, with shuffling and random state 42.
- Text features: TF-IDF, unigram and bigram features, `min_df=3`, `max_df=0.95`, `max_features=30000`, and sublinear term frequency.

The TF-IDF vectorizer is fitted inside each fold's pipeline, so vocabulary and feature weights are learned from that fold's training data only.

## 2. Models compared

| Model | Configuration |
|---|---|
| Logistic Regression | `max_iter=1000`, `C=1.0` |
| Multinomial Naive Bayes | `alpha=0.5` |
| Random Forest | `n_estimators=100`, `random_state=42`, `n_jobs=-1` |
| Linear SVM | `C=1.0` |

## 3. Five-fold cross-validation results

The table reports the mean scores across the five group-aware folds. Precision, recall and F1 Score are the standard positive-class (label `True`) metrics. Macro F1 gives equal weight to both classes, while balanced accuracy averages recall across the two classes.

| Model | Accuracy | Precision | Recall | F1 Score | F1 Std | Macro F1 | Balanced Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Linear SVM | 0.5602 | 0.6233 | 0.6950 | 0.6572 | 0.0071 | **0.5218** | **0.5236** |
| Logistic Regression | 0.6009 | 0.6211 | 0.8774 | 0.7273 | 0.0057 | 0.4916 | 0.5260 |
| Random Forest | **0.6141** | 0.6225 | 0.9245 | **0.7440** | 0.0024 | 0.4801 | 0.5300 |
| Multinomial Naive Bayes | 0.6033 | 0.6164 | 0.9167 | 0.7371 | 0.0043 | 0.4647 | 0.5184 |

## 4. Interpretation

- **Linear SVM has the highest Macro F1 (0.5218)** among the four models, so it is the strongest of these candidates when both classes are considered equally.
- Random Forest has the highest accuracy (0.6141) and positive-class F1 (0.7440), but those metrics hide a substantial difference in performance between the classes.
- Logistic Regression, Random Forest and Naive Bayes have high recall for the `True` class, but their performance on the `False` class is much weaker.
- The small F1 standard deviations indicate that the positive-class F1 score varied relatively little across the five folds. They do not mean that the models perform equally well on both classes.

### Random Forest out-of-fold diagnostic

The notebook also combines Random Forest predictions for records held out from each of the five folds:

| Actual class | Predicted False | Predicted True |
|---|---:|---:|
| False | 1,398 | 8,921 |
| True | 1,203 | 14,710 |

The resulting classification report shows:

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| False | 0.54 | 0.14 | 0.22 |
| True | 0.62 | 0.92 | 0.74 |

Random Forest strongly favors predicting `True`, which explains why its accuracy and positive-class F1 are higher while its Macro F1 is lower. This is why accuracy alone is not sufficient for selecting a model on this dataset.

## 5. Selected traditional ML model

The notebook sorts the cross-validation comparison by Macro F1 and selects **Linear SVM**. It then constructs a fresh TF-IDF + SVM pipeline and fits it on the complete dataset.

The saved pipeline should include both the TF-IDF vectorizer and classifier, allowing raw text to be passed to the pipeline at inference time.

## 6. Important evaluation note

These are five-fold cross-validation results from the traditional ML experiment. They should not be directly compared with the DistilBERT or BiLSTM held-out test scores as if they came from the same evaluation split. The evaluation procedures differ.

## 7. Limitations

- The experiment learns the dataset's labels and patterns; it does not independently establish whether a real-world claim is true or false.
- Performance may be affected by translated text quality, dataset coverage, class imbalance and differences between training data and new inputs.
- The results describe this dataset and evaluation setup; they do not guarantee performance on unseen news sources or current events.
