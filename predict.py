
import subprocess
import tempfile
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import joblib
import imageio_ffmpeg

# ==========================================
# 1. LOAD SAVED MODEL
# ==========================================

print("Loading cough prediction model...")

bundle = joblib.load("cough_final_model.pkl")

model = bundle["model"]
selected_features = bundle["features"]
threshold = bundle["threshold"]

SAMPLE_RATE = 16000
ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

print("Model loaded successfully!")
print("Selected features:", len(selected_features))
print("Threshold:", threshold)


# ==========================================
# 2. FEATURE EXTRACTION
# Same as training code
# ==========================================

def extract_features(audio):

    features = {}

    if len(audio) < 4096:
        audio = np.pad(audio, (0, 4096 - len(audio)))

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=20,
        n_fft=512,
        hop_length=128
    )

    delta = librosa.feature.delta(mfcc, width=9)

    delta2 = librosa.feature.delta(
        mfcc,
        order=2,
        width=9
    )

    def add_statistics(name, values):

        means = np.mean(values, axis=1)
        stds = np.std(values, axis=1)

        for i, value in enumerate(means):
            features[f"{name}_mean_{i+1}"] = value

        for i, value in enumerate(stds):
            features[f"{name}_std_{i+1}"] = value

    add_statistics("mfcc", mfcc)
    add_statistics("delta", delta)
    add_statistics("delta2", delta2)

    contrast = librosa.feature.spectral_contrast(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=512,
        hop_length=128,
        n_bands=6
    )

    add_statistics("contrast", contrast)

    chroma = librosa.feature.chroma_stft(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=512,
        hop_length=128
    )

    add_statistics("chroma", chroma)

    extra_features = {
        "centroid": librosa.feature.spectral_centroid(
            y=audio,
            sr=SAMPLE_RATE,
            n_fft=512,
            hop_length=128
        ),
        "bandwidth": librosa.feature.spectral_bandwidth(
            y=audio,
            sr=SAMPLE_RATE,
            n_fft=512,
            hop_length=128
        ),
        "zcr": librosa.feature.zero_crossing_rate(
            audio,
            frame_length=512,
            hop_length=128
        ),
        "rms": librosa.feature.rms(
            y=audio,
            frame_length=512,
            hop_length=128
        ),
        "rolloff": librosa.feature.spectral_rolloff(
            y=audio,
            sr=SAMPLE_RATE,
            n_fft=512,
            hop_length=128
        )
    }

    for name, values in extra_features.items():
        features[f"{name}_mean"] = float(np.mean(values))
        features[f"{name}_std"] = float(np.std(values))

    return features


# ==========================================
# 3. GET AUDIO FILE
# ==========================================

audio_path = input(
    "\nEnter the full path of your cough audio file: "
).strip().strip('"')

audio_path = Path(audio_path)

if not audio_path.exists():
    raise FileNotFoundError("Audio file not found. Check the path.")

print("\nSelected file:", audio_path.name)


# ==========================================
# 4. CONVERT AUDIO TO WAV
# ==========================================

print("\nConverting audio...")

with tempfile.TemporaryDirectory() as temp_dir:

    temp_wav = Path(temp_dir) / "input_audio.wav"

    subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-i", str(audio_path),
            "-ac", "1",
            "-ar", str(SAMPLE_RATE),
            str(temp_wav)
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True
    )

    # ======================================
    # 5. PREPROCESS AUDIO
    # ======================================

    print("Preprocessing audio...")

    audio, sr = librosa.load(
        str(temp_wav),
        sr=SAMPLE_RATE,
        mono=True
    )

    if len(audio) == 0:
        raise ValueError("The audio file is empty.")

    audio, _ = librosa.effects.trim(
        audio,
        top_db=25
    )

    if len(audio) == 0:
        raise ValueError("No usable audio found after trimming.")

    audio = librosa.util.normalize(audio)

    if np.max(np.abs(audio)) < 1e-6:
        raise ValueError("The recording is silent.")

    # ======================================
    # 6. EXTRACT 168 FEATURES
    # ======================================

    print("Extracting audio features...")

    features = extract_features(audio)

    print("Features extracted:", len(features))

    if features["rms_mean"] < 0.001:
        raise ValueError(
            "Audio is too quiet for this model. Please try another recording."
        )

    # ======================================
    # 7. SELECT THE SAME 120 FEATURES
    # ======================================

    input_data = pd.DataFrame([features])

    input_data = input_data[selected_features]

    # ======================================
    # 8. PREDICT
    # ======================================

    print("\nGenerating prediction...")

    probabilities = model.predict_proba(input_data)[0]

    positive_index = list(model.classes_).index("symptomatic")

    symptomatic_score = probabilities[positive_index]

    if symptomatic_score >= threshold:
        prediction = "SYMPTOMATIC"
    else:
        prediction = "HEALTHY"

    # ======================================
    # 9. DISPLAY RESULT
    # ======================================

    print("\n====================================")
    print("COUGH SOUND ANALYSIS RESULT")
    print("====================================")

    print("Audio file:", audio_path.name)

    print("Prediction:", prediction)

    print(
        "Symptomatic model score:",
        round(symptomatic_score * 100, 2),
        "%"
    )

    print("Threshold:", threshold)

    print("====================================")

    print(
        "\nIMPORTANT: This is an experimental "
        "machine-learning prediction, not a medical diagnosis."
    )
