import re, json, joblib
import numpy as np
import streamlit as st
import pandas as pd

st.set_page_config(page_title="Movie Review Sentiment", page_icon="🎬", layout="centered")

LABELS = {0: "Negative", 1: "Somewhat Negative", 2: "Neutral", 3: "Somewhat Positive", 4: "Positive"}
EMOJI = {0: "😡", 1: "🙁", 2: "😐", 3: "🙂", 4: "😍"}
STOP = set("""a an the and or but if while of at by for with about against between into through
during before after above below to from up down in out on off over under again further then once
here there when where why how all any both each few more most other some such own same so than
too very s t can will just don should now i me my myself we our ours you your he him his she her
it its they them their what which who whom this that these those am is are was were be been being
have has had having do does did doing""".split()) - {"not", "no", "nor", "never", "n't", "nt"}

def clean_text(text):
    text = str(text).lower().replace("-lrb-", " ").replace("-rrb-", " ")
    text = re.sub(r"n't", " not", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return " ".join(t for t in text.split() if t not in STOP)

@st.cache_resource
def load():
    return (joblib.load("models/best_model.pkl"),
            joblib.load("models/tfidf_vectorizer.pkl"),
            json.load(open("models/meta.json")))

model, vec, meta = load()

st.title("🎬 Movie Review Sentiment Classifier")
st.caption(f"Multiclass NLP model ({meta['best_model']} + TF-IDF) trained on the Rotten Tomatoes "
           "movie review dataset. Classes: Negative · Somewhat Negative · Neutral · Somewhat Positive · Positive")

examples = {
    "— choose an example —": "",
    "Very positive": "A brilliant, moving and beautifully acted film. I loved every minute of it.",
    "Somewhat positive": "A mostly enjoyable movie with some good performances.",
    "Neutral": "The film follows a family during a summer in a small town.",
    "Somewhat negative": "It has a few nice moments but the plot drags and feels predictable.",
    "Very negative": "A dull, lifeless mess that is not funny and not worth watching.",
}
choice = st.selectbox("Try an example", list(examples.keys()))
text = st.text_area("Enter a movie review or sentence:", value=examples[choice], height=130,
                    placeholder="Type or paste a review here...")

if st.button("Predict sentiment", type="primary"):
    if not text.strip():
        st.warning("Please enter some text first.")
    else:
        X = vec.transform([clean_text(text)])
        proba = model.predict_proba(X)[0]
        pred = int(model.classes_[np.argmax(proba)])
        st.subheader(f"Prediction: {EMOJI[pred]} {LABELS[pred]}")
        st.metric("Confidence", f"{proba.max()*100:.1f}%")
        df = pd.DataFrame({"Class": [LABELS[int(c)] for c in model.classes_], "Probability": proba})
        st.bar_chart(df.set_index("Class"))
        st.dataframe(df.assign(Probability=(df.Probability * 100).round(2).astype(str) + " %"),
                     hide_index=True, width="stretch")
        if proba.max() < 0.45:
            st.info("The model is not very sure about this text - short or mixed-opinion text is hard to classify.")

with st.expander("About this project"):
    st.write("**Dataset:** Kaggle – Sentiment Analysis on Movie Reviews (156,060 phrases, 5 classes).  \n"
             "**Pipeline:** cleaning → TF-IDF (1–2 grams) → best model by macro-F1.  \n"
             "**Models compared:** Multinomial Naive Bayes, Logistic Regression, Linear SVM.")
