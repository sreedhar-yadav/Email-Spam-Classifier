
import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Email Spam Detector", page_icon="📧")

st.title("📧 Intelligent Email Spam Classifier")
st.write("Enter an email message to check whether it is Spam or Ham.")

@st.cache_resource
def train_model():
    data = pd.read_csv("emails.csv")
    data = data.dropna(subset=["text", "label"])

    X = data["text"].astype(str)
    y = data["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", max_features=5000)),
        ("classifier", MultinomialNB())
    ])

    model.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test))

    return model, accuracy

model, accuracy = train_model()

st.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

email_text = st.text_area("Enter your email message:", height=180)

if st.button("Check Email"):
    if email_text.strip():
        prediction = model.predict([email_text])[0]
        probabilities = model.predict_proba([email_text])[0]
        confidence = max(probabilities) * 100

        if prediction == "spam":
            st.error("🚨 SPAM EMAIL DETECTED")
        else:
            st.success("✅ HAM (LEGITIMATE EMAIL)")

        st.write(f"Prediction confidence: {confidence:.2f}%")
    else:
        st.warning("Please enter an email message.")

import streamlit as st

st.title("Intelligent Email Spam Classifier")
st.subheader("Welcome!")
st.success("Streamlit is working successfully!")
st.write("This is my email spam detection project.")
