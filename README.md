# Fake News Detection

A Streamlit application for text classification using a fine-tuned DistilBERT model.

## Model

The application downloads the trained model and tokenizer from Hugging Face:

- Model: [adadafadadsasd/bharat-fake-news-distilbert](https://huggingface.co/adadafadadsasd/bharat-fake-news-distilbert)
- Maximum sequence length: 256 tokens
- Decision threshold for class `True`: 0.59
- Class mapping: `0 = False`, `1 = True`

The input text is formed by concatenating the statement/claim and optional news body, matching the training preprocessing.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Important limitation

This is a research/educational text-classification prototype. It predicts labels learned from the BharatFakeNewsKosh dataset; it does not independently fact-check claims or establish objective truth. The displayed model scores are not calibrated probabilities.

The dataset itself is not included in this repository. Check and follow the dataset's terms and attribution requirements when using or redistributing it.
