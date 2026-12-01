
from flask import Flask, request, render_template_string
from pathlib import Path
import subprocess
import sys
import re
import uuid
import os

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "uploads"
UPLOAD_FOLDER.mkdir(exist_ok=True)

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">

    <title>CoughCare | AI Cough Analysis</title>

    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css"
          rel="stylesheet">

    <link href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.css"
          rel="stylesheet">

    <style>
        body {
            background: #f4f8fc;
            font-family: 'Segoe UI', sans-serif;
            color: #24364b;
        }

        .navbar {
            background: white;
            padding: 16px 0;
            box-shadow: 0 2px 12px rgba(0,0,0,0.04);
        }

        .brand {
            color: #1769aa;
            font-size: 25px;
            font-weight: 750;
        }

        .hero {
            background: linear-gradient(120deg, #e8f4ff, #f5faff);
            padding: 75px 20px 85px;
            text-align: center;
        }

        .hero h1 {
            font-size: clamp(32px, 5vw, 48px);
            font-weight: 750;
            color: #153e63;
        }

        .hero p {
            color: #64788c;
            max-width: 650px;
            margin: 18px auto;
            font-size: 17px;
        }

        .upload-card {
            background: white;
            max-width: 680px;
            margin: -35px auto 60px;
            padding: 35px;
            border-radius: 20px;
            box-shadow: 0 12px 40px rgba(31, 79, 120, 0.10);
            position: relative;
        }

        .upload-area {
            border: 2px dashed #a9cce9;
            background: #f7fbff;
            border-radius: 15px;
            padding: 35px 15px;
            text-align: center;
            cursor: pointer;
            transition: 0.3s;
        }

        .upload-area:hover {
            border-color: #287bb8;
            background: #edf7ff;
        }

        .upload-icon {
            font-size: 45px;
            color: #287bb8;
        }

        .upload-area h5 {
            font-weight: 650;
            margin-top: 12px;
        }

        .upload-area p {
            color: #7b8da0;
            font-size: 14px;
        }

        .file-input {
            display: none;
        }

        .btn-analyze {
            background: #176eae;
            color: white;
            padding: 13px;
            border-radius: 10px;
            font-weight: 600;
            border: none;
            transition: 0.3s;
        }

        .btn-analyze:hover {
            background: #105787;
            color: white;
            transform: translateY(-2px);
        }

        .btn-analyze:disabled {
            opacity: 0.7;
            cursor: wait;
        }

        .result-card {
            max-width: 680px;
            margin: -35px auto 60px;
            background: white;
            padding: 30px;
            border-radius: 18px;
            box-shadow: 0 8px 30px rgba(31,79,120,0.08);
        }

        .result-icon {
            font-size: 45px;
        }

        .healthy {
            color: #198754;
        }

        .symptomatic {
            color: #d97706;
        }

        .score-box {
            background: #f1f7fc;
            padding: 18px;
            border-radius: 12px;
        }

        .info-section {
            padding: 20px 20px 65px;
        }

        .info-card {
            background: white;
            padding: 25px;
            height: 100%;
            border-radius: 15px;
            box-shadow: 0 5px 20px rgba(0,0,0,0.04);
        }

        .info-card i {
            font-size: 30px;
            color: #287bb8;
        }

        footer {
            background: #153e63;
            color: white;
            padding: 25px;
            text-align: center;
        }

        .disclaimer {
            font-size: 13px;
            color: #74869a;
        }
    </style>
</head>

<body>

<!-- NAVBAR -->
<nav class="navbar">
    <div class="container">
        <a class="navbar-brand brand" href="/">
            <i class="bi bi-activity"></i> CoughCare
        </a>

        <span class="badge rounded-pill text-bg-light border p-2">
            <i class="bi bi-shield-check text-primary"></i>
            Experimental AI Project
        </span>
    </div>
</nav>

<!-- HERO SECTION -->
<section class="hero">
    <div class="container">
        <span class="badge rounded-pill text-bg-primary mb-3 p-2">
            AI-POWERED AUDIO ANALYSIS
        </span>

        <h1>Understand Your Cough<br>Through AI Analysis</h1>

        <p>
            Upload a cough recording and let our machine learning
            model analyze its audio features and generate an
            experimental classification result.
        </p>
    </div>
</section>

<!-- UPLOAD SECTION -->
<div class="container">

    <div class="upload-card">

        <div class="text-center mb-4">
            <h3 class="fw-bold">Analyze Cough Recording</h3>
            <p class="text-secondary">
                Upload an audio file to begin your analysis.
            </p>
        </div>

        <form method="POST" enctype="multipart/form-data"
              id="uploadForm">

            <label for="audioFile" class="upload-area d-block">

                <i class="bi bi-cloud-arrow-up upload-icon"></i>

                <h5>Choose your audio file</h5>

                <p class="mb-0">
                    Click here to browse your device
                </p>

                <p class="small mt-2">
                    Supported: WEBM, WAV, MP3, M4A, OGG
                </p>

                <p id="fileName" class="text-primary fw-semibold mt-3 mb-0">
                    No file selected
                </p>

            </label>

            <input type="file"
                   id="audioFile"
                   name="audio"
                   class="file-input"
                   accept=".webm,.wav,.mp3,.m4a,.ogg"
                   required>

            <button type="submit"
                    class="btn btn-analyze w-100 mt-4"
                    id="analyzeBtn">

                <i class="bi bi-soundwave me-2"></i>
                Analyze Cough
            </button>

        </form>

        <div class="text-center mt-3 disclaimer">
            <i class="bi bi-lock"></i>
            Uploaded audio is processed for this analysis
            and removed from the upload folder afterwards.
        </div>

    </div>

</div>

<!-- RESULT SECTION -->

<!-- RESULT SECTION -->
{% if prediction %}

<div class="container">
    <div class="result-card">

        <div class="text-center">
            <p class="text-secondary fw-semibold">
                YOUR COUGH ANALYSIS
            </p>

            {% if prediction == "HEALTHY" %}
                <i class="bi bi-check-circle-fill result-icon healthy"></i>
                <h2 class="healthy fw-bold mt-3">
                    Healthy Class
                </h2>
                <p class="text-secondary">
                    The model classified this recording in the healthy category.
                </p>
            {% else %}
                <i class="bi bi-exclamation-circle-fill result-icon symptomatic"></i>
                <h2 class="symptomatic fw-bold mt-3">
                    Symptomatic Class
                </h2>
                <p class="text-secondary">
                    The model classified this recording in the symptomatic category.
                </p>
            {% endif %}

            <div class="score-box mt-4">
                <p class="mb-1 text-secondary">
                    Symptomatic model score
                </p>
                <h3 class="fw-bold text-primary">{{ score }}</h3>
            </div>
        </div>

        <hr class="my-4">

        {% if prediction == "HEALTHY" %}

        <h4 class="fw-bold">
            <i class="bi bi-heart-pulse text-success"></i>
            General Respiratory Wellness Tips
        </h4>

        <p class="text-secondary">
            Your recording was classified as healthy by the experimental model.
            This does not rule out a respiratory problem.
        </p>

        <div class="mt-3">
            <p><i class="bi bi-check-circle-fill text-success me-2"></i>
                Drink enough water throughout the day.</p>

            <p><i class="bi bi-check-circle-fill text-success me-2"></i>
                Maintain good indoor ventilation.</p>

            <p><i class="bi bi-check-circle-fill text-success me-2"></i>
                Avoid smoking and exposure to dust.</p>

            <p><i class="bi bi-check-circle-fill text-success me-2"></i>
                Maintain good sleep and personal hygiene.</p>
        </div>

        {% else %}

        <h4 class="fw-bold">
            <i class="bi bi-clipboard2-pulse text-warning"></i>
            General Health Suggestions
        </h4>

        <p class="text-secondary">
            Your recording was classified as symptomatic by the experimental
            model. This is not a diagnosis.
        </p>

        <div class="mt-3">
            <p><i class="bi bi-check-circle-fill text-success me-2"></i>
                Drink sufficient water to stay hydrated.</p>

            <p><i class="bi bi-check-circle-fill text-success me-2"></i>
                Get adequate rest.</p>

            <p><i class="bi bi-check-circle-fill text-success me-2"></i>
                Avoid smoke, dust and other airway irritants.</p>

            <p><i class="bi bi-check-circle-fill text-success me-2"></i>
                Monitor your cough and any other symptoms.</p>

            <p><i class="bi bi-check-circle-fill text-success me-2"></i>
                Consult a healthcare professional if symptoms persist or worsen.</p>
        </div>

        {% endif %}

        <div class="alert alert-warning mt-4 mb-0">
            <strong>
                <i class="bi bi-exclamation-triangle"></i>
                Medical Disclaimer
            </strong>
            <p class="mb-0 mt-2 small">
                This application is an experimental academic machine-learning
                prototype, not a medical device. Its predictions may be incorrect.
                The suggestions are general wellness information, not treatment.
                Seek urgent medical attention for severe breathing difficulty,
                chest pain, blue or grey lips, or confusion.
            </p>
        </div>

    </div>
</div>

{% endif %}


<!-- ERROR MESSAGE -->
{% if error %}
<div class="container">
    <div class="alert alert-danger text-center">
        <i class="bi bi-exclamation-triangle"></i>
        {{ error }}
    </div>
</div>
{% endif %}

<!-- INFORMATION SECTION -->
<section class="info-section">
    <div class="container">

        <div class="text-center mb-4">
            <h3 class="fw-bold">How It Works</h3>
            <p class="text-secondary">
                A simple audio analysis workflow
            </p>
        </div>

        <div class="row g-4">

            <div class="col-md-4">
                <div class="info-card text-center">
                    <i class="bi bi-cloud-upload"></i>
                    <h5 class="fw-bold mt-3">Upload Audio</h5>
                    <p class="text-secondary mb-0">
                        Select a cough recording from your device.
                    </p>
                </div>
            </div>

            <div class="col-md-4">
                <div class="info-card text-center">
                    <i class="bi bi-soundwave"></i>
                    <h5 class="fw-bold mt-3">Audio Processing</h5>
                    <p class="text-secondary mb-0">
                        Extract important audio features from the recording.
                    </p>
                </div>
            </div>

            <div class="col-md-4">
                <div class="info-card text-center">
                    <i class="bi bi-cpu"></i>
                    <h5 class="fw-bold mt-3">AI Prediction</h5>
                    <p class="text-secondary mb-0">
                        The trained machine learning model generates a result.
                    </p>
                </div>
            </div>

        </div>
    </div>
</section>

<!-- FOOTER -->
<footer>
    <h5 class="fw-bold">CoughCare</h5>
    <p class="mb-1">
        AI-Based Cough Sound Analysis Application
    </p>
    <small>
        Academic Mini Project | Experimental Prototype
    </small>
</footer>

<script>
    const audioInput = document.getElementById("audioFile");
    const fileName = document.getElementById("fileName");
    const form = document.getElementById("uploadForm");
    const analyzeBtn = document.getElementById("analyzeBtn");

    audioInput.addEventListener("change", function() {
        if (this.files.length > 0) {
            fileName.textContent = this.files[0].name;
        } else {
            fileName.textContent = "No file selected";
        }
    });

    form.addEventListener("submit", function() {
        if (audioInput.files.length > 0) {
            analyzeBtn.disabled = true;
            analyzeBtn.innerHTML =
                '<span class="spinner-border spinner-border-sm me-2"></span>Analyzing Audio...';
        }
    });
</script>

</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    score = None
    error = None

    if request.method == "POST":

        audio = request.files.get("audio")

        if not audio or audio.filename == "":
            error = "Please select an audio file."

        else:

            extension = Path(audio.filename).suffix.lower()

            if extension not in [".webm", ".wav", ".mp3", ".m4a", ".ogg"]:
                error = "Unsupported audio format."

            else:

                file_path = UPLOAD_FOLDER / f"{uuid.uuid4()}{extension}"
                audio.save(file_path)

                try:

                    child_env = os.environ.copy()
                    child_env["PYTHONIOENCODING"] = "utf-8"

                    result = subprocess.run(
                        [sys.executable, str(BASE_DIR / "predict.py")],
                        input=str(file_path) + "\n",
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        env=child_env,
                        cwd=str(BASE_DIR),
                        timeout=1200
                    )

                    output = result.stdout + "\n" + result.stderr
                    print(output)

                    if result.returncode != 0:

                        error = "Prediction failed. Check the VS Code terminal."

                    else:

                        match = re.search(
                            r"Prediction:\s*(.+)", output
                        )

                        score_match = re.search(
                            r"Symptomatic model score:\s*([\d.]+\s*%)",
                            output
                        )

                        if match:
                            prediction = match.group(1).strip()
                            score = score_match.group(1) if score_match else "Unavailable"
                        else:
                            error = "Could not read prediction."

                except subprocess.TimeoutExpired:
                    error = "Audio analysis took too long."

                except Exception as e:
                    error = str(e)

                finally:
                    if file_path.exists():
                        file_path.unlink()

    return render_template_string(
        HTML,
        prediction=prediction,
        score=score,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True)
