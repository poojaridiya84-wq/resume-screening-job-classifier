import streamlit as st
import joblib
import re

st.set_page_config(
    page_title="Resume Screening",
    page_icon="📄"
)

st.title("📄 Resume Screening and Job Category Classifier")
st.write("Enter your resume text and I will predict the suitable job category.")

@st.cache_resource
def load_files():
    model = joblib.load("resume_model.pkl")
    tfidf = joblib.load("tfidf.pkl")
    return model, tfidf

model, tfidf = load_files()


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-zA-Z]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


resume = st.text_area(
    "Paste your resume here",
    placeholder="Enter your skills, education, experience and qualifications..."
)

if st.button("Predict Job Category"):

    if resume.strip() == "":
        st.warning("Please enter your resume first.")

    else:
        cleaned_resume = clean_text(resume)

        vec = tfidf.transform([cleaned_resume])

        category = str(model.predict(vec)[0])

        st.success(f"Predicted Job Category: {category.upper()}")
