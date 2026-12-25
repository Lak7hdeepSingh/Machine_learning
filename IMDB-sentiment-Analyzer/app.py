
import streamlit as st
import torch
import torch.nn as nn
import joblib
import re
import numpy as np

# Model architecture
class RNN(nn.Module):

    def __init__(self, input_size, hidden_size=128):
        super().__init__()

        self.hidden_size = hidden_size

        self.rnn = nn.RNN(
            input_size,
            hidden_size,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):

        h0 = x.new_zeros(1, x.size(0), self.hidden_size)

        out, _ = self.rnn(x, h0)

        out = self.fc(out[:, -1, :])

        return out.squeeze(-1)


# Load saved files
@st.cache_resource
def load_model():

    vectorizer = joblib.load("tfidf_vectorizer.pkl")

    model = RNN(input_size=5000)

    model.load_state_dict(
        torch.load("sentiment_model.pth", map_location="cpu")
    )

    model.eval()

    return model, vectorizer


model, vectorizer = load_model()


# Same preprocessing used during training
def clean_review(text):

    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# Predict sentiment
def predict_sentiment(review):

    cleaned = clean_review(review)

    features = vectorizer.transform([cleaned])
    features = features.astype(np.float32).toarray()

    tensor = torch.tensor(features).unsqueeze(1)

    with torch.no_grad():

        output = model(tensor)

        probability = torch.sigmoid(output).item()

    sentiment = "Positive" if probability >= 0.5 else "Negative"

    confidence = max(probability, 1 - probability) * 100

    return sentiment, confidence


# Interface
st.set_page_config(
    page_title="CineSense",
    page_icon="🎬",
    layout="centered"
)

st.title("🎬 CineSense")
st.subheader("AI Movie Review Sentiment Analyzer")

st.write(
    "Write a movie review and let our neural network "
    "predict whether it expresses a positive or negative sentiment."
)

review = st.text_area(
    "Your movie review",
    placeholder="I absolutely loved this movie...",
    height=180
)

if st.button("Analyze Review", use_container_width=True):

    if not review.strip():

        st.warning("Please enter a review first.")

    else:

        sentiment, confidence = predict_sentiment(review)

        st.divider()

        if sentiment == "Positive":

            st.success("😊 Positive Review")

        else:

            st.error("😞 Negative Review")

        st.metric("Model confidence", f"{confidence:.2f}%")

        st.caption(
            "Confidence is the model's predicted probability "
            "for the selected class, not a guarantee of correctness."
        )