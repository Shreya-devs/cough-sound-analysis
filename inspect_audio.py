
import json
from pathlib import Path
import librosa
import librosa.display
import subprocess
import imageio_ffmpeg
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf


# STEP 1: LOAD DATASET

DATASET_PATH = Path(
    r"C:\Users\SHREYA\Downloads\public_dataset_v3\coughvid_20211012"
)

for json_file in DATASET_PATH.glob("*.json"):

    with open(json_file, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    if metadata.get("status") in ["healthy", "symptomatic", "COVID-19"]:

        audio_file = json_file.with_suffix(".webm")

        if audio_file.exists():
            break

else:
    raise FileNotFoundError("No labelled audio file found.")


print("Audio file:", audio_file.name)
print("Dataset label:", metadata["status"])


# STEP 2: CONVERT WEBM TO WAV

ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

output_file = "converted_audio.wav"

subprocess.run([
    ffmpeg,
    "-i", str(audio_file),
    "-ac", "1",
    "-ar", "44100",
    output_file,
    "-y"
], check=True)


# STEP 3: LOAD AUDIO

audio, sample_rate = librosa.load(
    output_file,
    sr=None,
    mono=True
)

print("Sample rate:", sample_rate, "Hz")
print("Duration:", round(len(audio) / sample_rate, 2), "seconds")
print("Audio samples:", len(audio))
print("Audio loaded successfully!")


# STEP 4: AUDIO PREPROCESSING

audio_trimmed, _ = librosa.effects.trim(
    audio,
    top_db=25
)

audio_normalized = librosa.util.normalize(
    audio_trimmed
)

audio_processed = librosa.resample(
    audio_normalized,
    orig_sr=sample_rate,
    target_sr=16000
)

audio = audio_processed
sample_rate = 16000

sf.write(
    "preprocessed_audio.wav",
    audio,
    sample_rate
)

print("Audio preprocessing completed!")
print("Processed sample rate:", sample_rate)
print("Processed duration:", round(len(audio) / sample_rate, 2), "seconds")
print("Preprocessed audio saved successfully!")


# STEP 5: MFCC FEATURE EXTRACTION

mfcc = librosa.feature.mfcc(
    y=audio,
    sr=sample_rate,
    n_mfcc=13
)

mfcc_features = np.mean(mfcc, axis=1)

np.save(
    "mfcc_features.npy",
    mfcc_features
)

print("MFCC feature extraction completed!")
print("MFCC shape:", mfcc.shape)
print("MFCC feature vector:", mfcc_features.shape)
print("MFCC features saved successfully!")


# STEP 6: WAVEFORM, SPECTROGRAM AND MFCC VISUALIZATION

fig, axes = plt.subplots(3, 1, figsize=(14, 13))


# WAVEFORM

librosa.display.waveshow(
    audio,
    sr=sample_rate,
    ax=axes[0]
)

axes[0].set_title("Preprocessed Cough Audio Waveform")
axes[0].set_xlabel("Time (seconds)")
axes[0].set_ylabel("Amplitude")


# SPECTROGRAM

D = librosa.stft(audio)

D_db = librosa.amplitude_to_db(
    abs(D),
    ref=np.max
)

img = librosa.display.specshow(
    D_db,
    sr=sample_rate,
    x_axis="time",
    y_axis="hz",
    ax=axes[1]
)

fig.colorbar(
    img,
    ax=axes[1],
    format="%+2.0f dB"
)

axes[1].set_title("Preprocessed Cough Audio Spectrogram")
axes[1].set_xlabel("Time (seconds)")
axes[1].set_ylabel("Frequency (Hz)")


# MFCC VISUALIZATION

librosa.display.specshow(
    mfcc,
    sr=sample_rate,
    x_axis="time",
    ax=axes[2]
)

axes[2].set_title("MFCC Features")
axes[2].set_xlabel("Time (seconds)")
axes[2].set_ylabel("MFCC Coefficients")


plt.tight_layout()
plt.show()
