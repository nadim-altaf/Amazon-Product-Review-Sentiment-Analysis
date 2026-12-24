"""Web demo: streamlit run app.py"""
import re

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

URL = "https://raw.githubusercontent.com/pycaret/pycaret/master/datasets/amazon.csv"


def clean_text(text):
    text = str(text).lower().replace("’", "'")
    text = re.sub(r"<.*?>|http\S+", " ", text)
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return " ".join(text.split())


@st.cache_resource(show_spinner="Training the model...")
def load_model():
    """Train once with the settings chosen in the notebook."""
    df = pd.read_csv(URL).dropna()
    df["clean"] = df["reviewText"].apply(clean_text)
    df = df[df["clean"] != ""].drop_duplicates(subset="clean")
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True),
        LinearSVC(C=0.5, class_weight="balanced"),
    )
    return model.fit(df["clean"], df["Positive"])


st.title("Amazon Review Sentiment Analyzer")
model = load_model()
review = st.text_area("Type or paste a product review in English")

if st.button("Analyze"):
    cleaned = clean_text(review)
    if not cleaned or model[0].transform([cleaned]).nnz == 0:
        st.warning("Please enter a review with some recognisable English words.")
    elif model.predict([cleaned])[0] == 1:
        st.success("Positive review")
    else:
        st.error("Negative review")
