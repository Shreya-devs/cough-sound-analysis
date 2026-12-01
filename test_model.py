
import librosa
import numpy as np
import joblib
import subprocess
import imageio_ffmpeg

# STEP 1: LOAD TRAINED MODEL
model = joblib.load("cough_classification_model.pkl")
print("Trained model loaded successfully!")

# STEP 2: SELECT AUDIO FILE
audio_file = input("Enter audio file path: ").strip()
audio_file = audio_file.strip('"').strip("'")

ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
output_file = "test_audio.wav"

# STEP 3: CONVERT AUDIO
subprocess.run(
    [
        ffmpeg,
        "-i", audio_file,
        "-ac", "1",
        "-ar", "16000",
        "-y",
        output_file
    ],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.PIPE,
    text=True,
    check=True
)

# STEP 4: LOAD AUDIO
audio, sample_rate = librosa.load(
    output_file,
    sr=16000,
    mono=True
)

# STEP 5: PREPROCESS AUDIO
audio, _ = librosa.effects.trim(audio, top_db=25)

if len(audio) == 0:
    raise ValueError("No usable audio found.")

audio = librosa.util.normalize(audio)

# STEP 6: EXTRACT MFCC FEATURES
mfcc = librosa.feature.mfcc(
    y=audio,
    sr=sample_rate,
    n_mfcc=13
)

mfcc_mean = np.mean(mfcc, axis=1)
mfcc_std = np.std(mfcc, axis=1)

features = np.concatenate([mfcc_mean, mfcc_std])
features = features.reshape(1, -1)

# STEP 7: PREDICT
prediction = model.predict(features)

print("\nPredicted category:", prediction[0])
print("\nAudio analysis completed!")
print("Note: Experimental output only, not a medical diagnosis.")
