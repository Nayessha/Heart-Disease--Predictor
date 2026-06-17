# Heart Disease Risk Predictor

A Streamlit web app that predicts heart disease risk by combining manually entered patient details with clinical values automatically extracted from an uploaded PDF medical report using an LLM, then feeding all 13 features into a trained logistic regression model.

> Disclaimer: This project is for educational purposes only. It is not a medical device and must not be used for actual diagnosis. Always consult a qualified physician.

## How it works

1. The user enters three details directly in the app: age, sex, and chest pain type.
2. The user uploads a PDF medical report.
3. Text is extracted from the PDF and sent to an LLM (via the Groq API), which pulls out 10 clinical values: resting blood pressure, cholesterol, fasting blood sugar, rest ECG, maximum heart rate, exercise induced angina, oldpeak, slope, CA, and thal.
4. All 13 features (3 manual + 10 extracted) are assembled into a single array in the exact order the model was trained on.
5. The array is passed to a pre-trained logistic regression model, which outputs a prediction and confidence score.
6. The result is displayed in the app, color-coded for quick readability.

## Tech stack

- Frontend: Streamlit
- Feature extraction: Groq API (Llama 3.3 70B) + `pypdf` for text extraction
- Model: Logistic regression (scikit-learn), loaded from a pickled `.pkl` file
- Config: `python-dotenv` for API key management

## Project structure

```
heart-disease-predictor/
 app.py              # Streamlit frontend and prediction logic
 extraction.py        # PDF text extraction + LLM feature extraction
 predictor.pkl         # Trained logistic regression model
 .env                  # API keys (not committed)
 .gitignore

```

## Setup

1. Clone the repo and create a virtual environment:
   ```
   git clone <your-repo-url>
   cd heart-disease-predictor
   python -m venv venv
   venv\Scripts\activate      # Windows
   source venv/bin/activate    # macOS/Linux
   ```

2. Get a free Groq API key from [console.groq.com/keys](https://console.groq.com/keys).

3. Create a `.env` file in the project root:
   
   GROQ_API_KEY=your_key_here
   

5. Run the app:
   streamlit run app.py
   


## Limitations

- Only works with text-based PDFs; scanned/image-only PDFs will fail extraction since no OCR step is included.
- LLM extraction accuracy depends on how clearly the source PDF labels each value; ambiguous or missing fields may return null and block prediction.
- The model's accuracy is bounded by its original training data and is not a substitute for clinical judgment.

## License

For educational use only.

