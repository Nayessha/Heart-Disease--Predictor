import streamlit as st
import joblib
import numpy as np
from extraction import extract_features_from_pdf
from dotenv import load_dotenv
import os
load_dotenv()
import pickle



st.title("Heart Disease Risk Predictor")

st.warning(
    "This tool is for educational/demo purposes only and is **not a substitute "
    "for professional medical advice, diagnosis, or treatment**. Always consult "
    "a qualified physician."
)


@st.cache_resource
def load_model():
    model =  pickle.load(open('predictor.pkl', 'rb'))
   
    return model

model = load_model()


st.header("1. Patient Details")
age = st.number_input("Age", min_value=1, max_value=120, value=45)
sex = st.selectbox("Sex", options=["Male", "Female"])
sex_val = 1 if sex == "Male" else 0

cp_options = {
    "Typical angina": 0,
    "Atypical angina": 1,
    "Non-anginal pain": 2,
    "Asymptomatic": 3
}
cp_label = st.selectbox("Chest Pain Type", options=list(cp_options.keys()))
cp_val = cp_options[cp_label]


st.header("2. Upload Medical Report (PDF)")
uploaded_pdf = st.file_uploader("Upload PDF report", type=["pdf"])


if st.button("Analyze", type="primary"):
    if uploaded_pdf is None:
        st.error("Please upload a PDF report first.")
        st.stop()

    with st.spinner("Extracting clinical values from PDF..."):
        try:
            pdf_bytes = uploaded_pdf.read()
            extracted = extract_features_from_pdf(pdf_bytes)
        except Exception as e:
            st.error(f"Extraction failed: {e}")
            st.stop()

    required_keys = ["trestbps", "chol", "fbs", "restecg", "thalach",
                      "exang", "oldpeak", "slope", "ca", "thal"]
    missing = [k for k in required_keys if extracted.get(k) is None]
    if missing:
        st.error(f"Could not extract these values from the PDF: {missing}. "
                  f"Please check the report or enter them manually.")
        st.json(extracted)
        st.stop()

    st.success("Extraction complete. Review values below:")
    st.json(extracted)

    
    features = np.array([[
        age,
        sex_val,
        cp_val,
        extracted["trestbps"],
        extracted["chol"],
        extracted["fbs"],
        extracted["restecg"],
        extracted["thalach"],
        extracted["exang"],
        extracted["oldpeak"],
        extracted["slope"],
        extracted["ca"],
        extracted["thal"]
    ]])

    
    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1]


    st.header("3. Result")
    
    if prediction == 1:
        st.markdown(f"<p style='color:red; font-size:20px;'>Heart Disease Detected ({probability:.1%} confidence)</p>", unsafe_allow_html=True)
    else:
        st.markdown(f"<p style='color:green; font-size:20px;'>No Heart Disease Detected ({(1-probability):.1%} confidence)</p>", unsafe_allow_html=True)