from dotenv import load_dotenv
import os

env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
load_dotenv(dotenv_path=env_path)

from groq import Groq
from pypdf import PdfReader
import json
import io

client = Groq(api_key=os.environ["GROQ_API_KEY"])

EXTRACTION_PROMPT = """You are a medical data extraction assistant. You will be given the 
raw text of a medical report. Extract exactly these 10 values and return ONLY a JSON object, 
no other text, no markdown formatting, no code fences:

{
  "trestbps": <resting blood pressure in mm Hg, integer>,
  "chol": <serum cholesterol in mg/dl, integer>,
  "fbs": <1 if fasting blood sugar > 120 mg/dl, else 0>,
  "restecg": <0 = normal, 1 = ST-T wave abnormality, 2 = left ventricular hypertrophy>,
  "thalach": <maximum heart rate achieved, integer>,
  "exang": <1 if exercise induced angina present, else 0>,
  "oldpeak": <ST depression induced by exercise relative to rest, float>,
  "slope": <0 = upsloping, 1 = flat, 2 = downsloping>,
  "ca": <number of major vessels colored by fluoroscopy, 0-3>,
  "thal": <0 = normal, 1 = fixed defect, 2 = reversible defect>
}

If a value is genuinely not found in the document, use null for that field. 
Do not guess or hallucinate values. Return ONLY the JSON object, nothing else.

Report text:
"""


def extract_text_from_pdf(pdf_bytes):
    reader = PdfReader(io.BytesIO(pdf_bytes))
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text.strip()


def extract_features_from_pdf(pdf_bytes):
    pdf_text = extract_text_from_pdf(pdf_bytes)

    if not pdf_text:
        raise ValueError(
            "No text could be extracted from this PDF. It may be a scanned "
            "image-based PDF without selectable text."
        )

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "user", "content": EXTRACTION_PROMPT + pdf_text}
        ],
        temperature=0
    )

    raw_text = response.choices[0].message.content.strip()
    raw_text = raw_text.replace("```json", "").replace("```", "").strip()

    return json.loads(raw_text)