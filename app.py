import streamlit as st
import joblib

# Load model
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.set_page_config(page_title="Sentiment Analyzer", page_icon="🧠")

st.title("🛒 Amazon Review Sentiment Analyzer")
st.write("Type a review and see if it's positive or negative.")

user_input = st.text_area("Enter your review:")

if st.button("Predict"):
    if user_input.strip() != "":
        vec = vectorizer.transform([user_input])
        pred = model.predict(vec)[0]

        if pred == 1:
            st.success("Positive Review")
        else:
            st.error("Negative Review")
    else:
        st.warning("Please enter some text.")