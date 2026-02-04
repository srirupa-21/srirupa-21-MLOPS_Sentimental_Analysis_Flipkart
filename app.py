import streamlit as st
import joblib
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="🧠",
    layout="centered"
)

# -------------------- CUSTOM CSS --------------------
st.markdown("""
<style>
    /* Entire page background */
    body {
        background-color: #dbeafe;
    }

    /* Main content area (NO white) */
    .main {
        background-color: #e0f2fe;
        padding: 25px;
        border-radius: 14px;
    }

    h1 {
        color: #0f172a;
        text-align: center;
        font-weight: 700;
    }

    p {
        color: #1e293b;
        text-align: center;
        font-size: 16px;
    }

    textarea {
        background-color: #bfdbfe !important;
        color: #020617 !important;
        border-radius: 8px !important;
        border: 1px solid #60a5fa !important;
    }

    div.stButton > button {
        background-color: #2563eb;
        color: #f8fafc;
        font-weight: 600;
        border-radius: 8px;
        width: 100%;
        height: 45px;
        margin-top: 12px;
    }

    div.stButton > button:hover {
        background-color: #1d4ed8;
    }
</style>
""", unsafe_allow_html=True)

# -------------------- NLTK SETUP --------------------
nltk.download('stopwords')
nltk.download('wordnet')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# -------------------- LOAD MODEL --------------------
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# -------------------- TEXT PREPROCESSING --------------------
def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return " ".join(words)

# -------------------- UI --------------------
st.title("Product Review Sentiment Analysis")
st.write("Enter a product review to predict its sentiment")

review = st.text_area(
    "Review Text",
    placeholder="Type your product review here..."
)

# -------------------- PREDICTION --------------------
if st.button("Predict Sentiment"):
    if review.strip() == "":
        st.warning("Please enter a review")
    else:
        cleaned = preprocess(review)
        vectorized = vectorizer.transform([cleaned])
        prediction = model.predict(vectorized)[0]

        if prediction == 1:
            st.success("Positive Review")
        else:
            st.error("Negative Review")

if __name__ == "__main__":
    pass
