
import json
import csv
import subprocess
from pathlib import Path

import librosa
import numpy as np
import imageio_ffmpeg


# STEP 1: SETTINGS

DATASET_PATH = Path(
    r"C:\Users\SHREYA\Downloads\public_dataset_v3\coughvid_20211012"
)

ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

output_csv = "cough_features.csv"
temp_audio_file = "temp_audio.wav"

valid_labels = ["healthy", "symptomatic", "COVID-19"]

MAX_RECORDINGS = 200

processed_count = 0
skipped_count = 0


# STEP 2: FIND JSON FILES

json_files = list(DATASET_PATH.glob("*.json"))

print("Total JSON files found:", len(json_files))
print("Processing maximum 200 recordings...")


# STEP 3: CREATE CSV AND PROCESS AUDIO

with open(output_csv, "w", newline="", encoding="utf-8") as csvfile:

    writer = csv.writer(csvfile)

    headers = (
        ["filename", "label"]
        + [f"mfcc_mean_{i+1}" for i in range(13)]
        + [f"mfcc_std_{i+1}" for i in range(13)]
    )

    writer.writerow(headers)

    for json_file in json_files:

        if processed_count >= MAX_RECORDINGS:
            break

        try:

            with open(json_file, "r", encoding="utf-8") as f:
                metadata = json.load(f)

            label = metadata.get("status")

            if label not in valid_labels:
                skipped_count += 1
                continue

            audio_file = json_file.with_suffix(".webm")

            if not audio_file.exists():
                skipped_count += 1
                continue

            # Convert audio
            subprocess.run(
                [
                    ffmpeg,
                    "-i", str(audio_file),
                    "-ac", "1",
                    "-ar", "16000",
                    "-y",
                    temp_audio_file
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True
            )

            # Load audio
            audio, sample_rate = librosa.load(
                temp_audio_file,
                sr=16000,
                mono=True
            )

            # Remove silence
            audio, _ = librosa.effects.trim(
                audio,
                top_db=25
            )

            if len(audio) == 0:
                skipped_count += 1
                continue

            # Normalize
            audio = librosa.util.normalize(audio)

            # Extract MFCC
            mfcc = librosa.feature.mfcc(
                y=audio,
                sr=sample_rate,
                n_mfcc=13
            )

            # Calculate features
            mfcc_mean = np.mean(mfcc, axis=1)
            mfcc_std = np.std(mfcc, axis=1)

            features = np.concatenate(
                [mfcc_mean, mfcc_std]
            )

            # Save to CSV
            writer.writerow(
                [audio_file.name, label] + features.tolist()
            )

            processed_count += 1

            if processed_count % 10 == 0:
                print("Successfully processed:", processed_count)

        except Exception as e:

            skipped_count += 1
            print("Skipped:", json_file.name, str(e))


# STEP 4: FINAL RESULT

print("\nDATASET PROCESSING COMPLETED!")
print("Successfully processed:", processed_count)
print("Skipped recordings:", skipped_count)
print("Saved file:", output_csv)
