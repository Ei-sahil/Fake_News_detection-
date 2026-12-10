# Fake News Detection — NLP & Machine Learning

A research/educational project that explores news-text classification using traditional machine-learning models, a BiLSTM with attention, and a fine-tuned DistilBERT model. A Streamlit application provides an interactive demo powered by DistilBERT.

## Live application

**[Open the Fake News Detection app](https://bdeqqin76tsv2qhhty4cdu.streamlit.app/)**

The app accepts a statement/claim and an optional related news body, then displays the model's predicted dataset label and class scores.

## Current deployed model

The Streamlit app downloads its model and tokenizer from Hugging Face:

- Model: [bharat-fake-news-distilbert](https://huggingface.co/adadafadadsasd/bharat-fake-news-distilbert)
- Base architecture: DistilBERT
- Maximum sequence length: 256 tokens
- Decision threshold for class `True`: 0.59
- Label mapping: `0 = False`, `1 = True`

The input is created by concatenating the statement/claim and optional news body, following the training preprocessing.

## Traditional machine-learning experiments

Four TF-IDF-based classifiers were evaluated using five-fold `StratifiedGroupKFold` cross-validation:

- Logistic Regression
- Multinomial Naive Bayes
- Random Forest
- Linear SVM

The folds keep repeated/normalized statements together to reduce data leakage. Linear SVM achieved the highest Macro F1 (0.5218) in this comparison. Random Forest achieved the highest accuracy (0.6141), but its class-wise results show a strong bias toward the `True` label.

**[Read the traditional ML model analysis](reports/model_analysis.md)** for the evaluation setup, full comparison table, Random Forest diagnostics and interpretation.

## Other model exploration

The project also includes a BiLSTM model with a custom attention layer and a fine-tuned DistilBERT classifier. The currently deployed Streamlit demo uses DistilBERT.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Important limitation

This application predicts labels and patterns learned from the BharatFakeNewsKosh dataset. It does **not** independently fact-check claims or establish objective truth. Model scores are not calibrated probabilities, and predictions may be unreliable for text that differs from the training data.

The dataset is not included in this repository. Please follow its terms, licensing and attribution requirements when using or redistributing it.
