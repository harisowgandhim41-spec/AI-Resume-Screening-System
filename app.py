from flask import Flask, render_template, request
import os
import PyPDF2

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# Extract text from PDF
def extract_text_from_pdf(pdf_path):

    text = ""

    with open(pdf_path, "rb") as file:

        reader = PyPDF2.PdfReader(file)

        for page in reader.pages:
            text += page.extract_text()

    return text


# Calculate similarity score
def calculate_similarity(resume_text, job_description):

    documents = [resume_text, job_description]

    tfidf = TfidfVectorizer()

    tfidf_matrix = tfidf.fit_transform(documents)

    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])

    return round(similarity[0][0] * 100, 2)


@app.route("/", methods=["GET", "POST"])
def home():

    score = None

    if request.method == "POST":

        uploaded_file = request.files["resume"]

        job_description = request.form["job_description"]

        if uploaded_file:

            filepath = os.path.join(
                app.config["UPLOAD_FOLDER"],
                uploaded_file.filename
            )

            uploaded_file.save(filepath)

            resume_text = extract_text_from_pdf(filepath)

            score = calculate_similarity(
                resume_text,
                job_description
            )

    return render_template("index.html", score=score)


if __name__ == "__main__":
    app.run(debug=True)