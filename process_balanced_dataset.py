
import json
import random
import subprocess
import tempfile
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import imageio_ffmpeg

# 1. Dataset location
DATASET_PATH = Path(
    r"C:\Users\SHREYA\Downloads\public_dataset_v3\coughvid_20211012"
)

TARGET_PER_CLASS = 1000
SAMPLE_RATE = 16000

LABELS = ["healthy", "symptomatic", "COVID-19"]

ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

# 2. Collect recordings by category
recordings = {
    "healthy": [],
    "symptomatic": [],
    "COVID-19": []
}

print("Scanning dataset...")

for json_file in DATASET_PATH.glob("*.json"):

    try:
        with open(json_file, "r", encoding="utf-8") as file:
            data = json.load(file)

        label = data.get("status")

        audio_file = json_file.with_suffix(".webm")

        if label in LABELS and audio_file.exists():
            recordings[label].append((json_file, audio_file))

    except Exception:
        continue

# 3. Shuffle recordings
random.seed(42)

for label in LABELS:
    random.shuffle(recordings[label])
    print(label, "available:", len(recordings[label]))

# 4. Extract additional audio features
def extract_features(audio):

    features = {}

    # Ensure enough audio samples
    if len(audio) < 4096:
        audio = np.pad(audio, (0, 4096 - len(audio)))

    # MFCC features
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=20,
        n_fft=512,
        hop_length=128
    )

    # First-order MFCC delta
    delta = librosa.feature.delta(mfcc, width=9)

    # Second-order MFCC delta
    delta2 = librosa.feature.delta(
        mfcc,
        order=2,
        width=9
    )

    # Store mean and standard deviation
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

    # Spectral contrast
    contrast = librosa.feature.spectral_contrast(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=512,
        hop_length=128,
        n_bands=6
    )

    add_statistics("contrast", contrast)

    # Chroma features
    chroma = librosa.feature.chroma_stft(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=512,
        hop_length=128
    )

    add_statistics("chroma", chroma)

    # Additional spectral features
    extra_features = {
        "centroid": librosa.feature.spectral_centroid(
            y=audio, sr=SAMPLE_RATE, n_fft=512, hop_length=128
        ),
        "bandwidth": librosa.feature.spectral_bandwidth(
            y=audio, sr=SAMPLE_RATE, n_fft=512, hop_length=128
        ),
        "zcr": librosa.feature.zero_crossing_rate(
            audio, frame_length=512, hop_length=128
        ),
        "rms": librosa.feature.rms(
            y=audio, frame_length=512, hop_length=128
        ),
        "rolloff": librosa.feature.spectral_rolloff(
            y=audio, sr=SAMPLE_RATE, n_fft=512, hop_length=128
        )
    }

    for name, values in extra_features.items():
        features[f"{name}_mean"] = float(np.mean(values))
        features[f"{name}_std"] = float(np.std(values))

    return features


# 5. Process recordings
all_rows = []

with tempfile.TemporaryDirectory() as temp_dir:

    temp_wav = Path(temp_dir) / "temp_audio.wav"

    for label in LABELS:

        successful = 0
        skipped = 0

        print("\nProcessing:", label)

        for json_file, audio_file in recordings[label]:

            if successful >= TARGET_PER_CLASS:
                break

            try:
                # Convert WebM to WAV
                subprocess.run(
                    [
                        ffmpeg_exe,
                        "-y",
                        "-i", str(audio_file),
                        "-ac", "1",
                        "-ar", str(SAMPLE_RATE),
                        str(temp_wav)
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=True
                )

                # Load audio
                audio, sr = librosa.load(
                    str(temp_wav),
                    sr=SAMPLE_RATE,
                    mono=True
                )

                if len(audio) == 0:
                    skipped += 1
                    continue

                # Remove silence at beginning and end
                audio, _ = librosa.effects.trim(
                    audio,
                    top_db=25
                )

                if len(audio) == 0:
                    skipped += 1
                    continue

                # Normalize audio
                audio = librosa.util.normalize(audio)

                if np.max(np.abs(audio)) < 1e-6:
                    skipped += 1
                    continue

                # Extract features
                features = extract_features(audio)

                row = {
                    "filename": audio_file.name,
                    "label": label
                }

                row.update(features)
                all_rows.append(row)

                successful += 1

                if successful % 100 == 0:
                    print(
                        label,
                        "processed:",
                        successful
                    )

            except Exception:
                skipped += 1
                continue

        print(label, "successful:", successful)
        print(label, "skipped:", skipped)

# 6. Save improved dataset
df = pd.DataFrame(all_rows)

df.to_csv(
    "cough_features_improved.csv",
    index=False
)

print("\n================================")
print("IMPROVED DATASET COMPLETED")
print("================================")

print("Total recordings:", len(df))
print("Total features:", len(df.columns) - 2)

print("\nLABEL DISTRIBUTION:")
print(df["label"].value_counts())

print("\nSaved file: cough_features_improved.csv")
