import os
import joblib
from flask import Flask, request, render_template
from pdf_parser import extract_text_from_pdf
from sklearn.metrics.pairwise import cosine_similarity


# Load model & vectorizer
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "..", "model")

vectorizer = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "..", "templates"),
    static_folder=os.path.join(BASE_DIR, "..", "static")
)

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    job_text = request.form.get("job_text", "")
    resume_file = request.files.get("resume_pdf")

    if not resume_file.filename.lower().endswith(".pdf"):
        return render_template(
            "index.html",
            error="Only PDF files are supported."
        )

    # Extract resume text from PDF
    resume_text = extract_text_from_pdf(resume_file)

    resume_vec = vectorizer.transform([resume_text])
    job_vec = vectorizer.transform([job_text])

    ats_score = cosine_similarity(resume_vec, job_vec)[0][0]

    if ats_score >= 0.5:
        verdict = "Strong Fit"
    elif ats_score >= 0.3:
        verdict = "Possible Fit"
    else:
        verdict = "Weak Fit"


    return render_template(
        "index.html",
        ats_score=round(float(ats_score), 3),
        verdict=verdict,
        job_text=job_text
    )

if __name__ == "__main__":
    app.run(debug=True)
