from flask import Flask, render_template, request, send_file
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize
import io

# -------------------------------------------------
# SAFE NLTK RESOURCE DOWNLOAD (Python 3.14 FIX)
# -------------------------------------------------
def download_nltk_resources():
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt")

    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab")

    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords")

download_nltk_resources()
# -------------------------------------------------

app = Flask(__name__)

# -------------------------------------------------
# TEXT SUMMARIZATION FUNCTION
# -------------------------------------------------
def summarize_text(text, num_sentences):
    sentences = sent_tokenize(text)
    words = word_tokenize(text.lower())

    if not sentences:
        return "Not enough content to summarize."

    stop_words = set(stopwords.words("english"))
    word_frequencies = {}

    for word in words:
        if word.isalnum() and word not in stop_words:
            word_frequencies[word] = word_frequencies.get(word, 0) + 1

    if not word_frequencies:
        return "Not enough content to summarize."

    max_freq = max(word_frequencies.values())
    for word in word_frequencies:
        word_frequencies[word] /= max_freq

    sentence_scores = {}
    for sentence in sentences:
        for word in word_tokenize(sentence.lower()):
            if word in word_frequencies:
                sentence_scores[sentence] = sentence_scores.get(sentence, 0) + word_frequencies[word]

    summary_sentences = sorted(
        sentence_scores,
        key=sentence_scores.get,
        reverse=True
    )[:num_sentences]

    return " ".join(summary_sentences)

# -------------------------------------------------
# MAIN PAGE ROUTE
# -------------------------------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    summary = ""
    original_text = ""
    sentence_count = 3
    confidence = 0

    if request.method == "POST":
        original_text = request.form.get("text", "")
        sentence_count = int(request.form.get("sentence_count", 3))

        summary = summarize_text(original_text, sentence_count)

        total_sentences = len(sent_tokenize(original_text))
        if total_sentences > 0:
            confidence = min(100, int((sentence_count / total_sentences) * 100))

    return render_template(
        "index.html",
        summary=summary,
        original_text=original_text,
        sentence_count=sentence_count,
        confidence=confidence
    )

# -------------------------------------------------
# DOWNLOAD SUMMARY ROUTE
# -------------------------------------------------
@app.route("/download", methods=["POST"])
def download_summary():
    summary_text = request.form.get("summary", "")

    buffer = io.BytesIO()
    buffer.write(summary_text.encode("utf-8"))
    buffer.seek(0)

    return send_file(
        buffer,
        as_attachment=True,
        download_name="summary.txt",
        mimetype="text/plain"
    )

# -------------------------------------------------
# RUN APP
# -------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
