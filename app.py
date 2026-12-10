import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_ID = "adadafadadsasd/bharat-fake-news-distilbert"
MAX_LEN = 256
THRESHOLD = 0.59

st.set_page_config(
    page_title="Fake News Detector",
    page_icon="🔎",
    layout="centered",
)

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    model.eval()
    return tokenizer, model

st.title("🔎 Fake News Detector")
st.write(
    "A text-classification demo using a fine-tuned DistilBERT model "
    "trained on translated claim and news-body text."
)
st.info(
    "This application predicts a label learned from the BharatFakeNewsKosh "
    "training data. It does not independently verify claims or establish "
    "whether a statement is factually true."
)

with st.spinner("Loading model... This may take a few minutes on first launch."):
    try:
        tokenizer, model = load_model()
    except Exception as exc:
        st.error("The model could not be loaded from Hugging Face.")
        st.exception(exc)
        st.stop()

st.success("Model is ready.")

st.subheader("Enter news information")
statement = st.text_area(
    "Statement / claim",
    placeholder="Enter the claim or headline...",
    height=120,
)
news_body = st.text_area(
    "News body (optional)",
    placeholder="Paste the related news article...",
    height=180,
)

if st.button("Analyse news", type="primary", use_container_width=True):
    if not statement.strip() and not news_body.strip():
        st.warning("Enter a statement or news body first.")
    else:
        combined_text = statement.strip() + " " + news_body.strip()
        encoded = tokenizer(
            combined_text,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_LEN,
        )

        with torch.inference_mode():
            logits = model(**encoded).logits
            probabilities = torch.softmax(logits, dim=1)[0]

        false_score = float(probabilities[0])
        true_score = float(probabilities[1])
        predicted_label = 1 if true_score >= THRESHOLD else 0
        predicted_score = true_score if predicted_label == 1 else false_score

        st.divider()
        st.subheader("Prediction")
        if predicted_label == 1:
            st.success("Predicted dataset label: TRUE")
        else:
            st.error("Predicted dataset label: FALSE")

        st.metric("Score for predicted label", f"{predicted_score * 100:.1f}%")
        st.caption(
            f"Decision threshold for TRUE: {THRESHOLD:.2f}. "
            "Scores are model outputs, not calibrated probabilities."
        )

        st.write("Class scores")
        left, right = st.columns(2)
        with left:
            st.metric("False", f"{false_score * 100:.1f}%")
            st.progress(false_score)
        with right:
            st.metric("True", f"{true_score * 100:.1f}%")
            st.progress(true_score)

st.caption(
    "Research/educational prototype. Performance depends on the input "
    "language, wording, and similarity to the training data."
)
