
import json
from pathlib import Path
import librosa

# Audio file formats
AUDIO_EXTENSIONS = [
    ".wav", ".webm", ".ogg", ".mp3", ".m4a"
]

# Enter your extracted dataset folder
folder_path = input(
    "Enter the full path of your COUGHVID folder: "
).strip().strip('"')

dataset_folder = Path(folder_path)

if not dataset_folder.is_dir():
    print("Dataset folder not found. Check the path.")
    raise SystemExit

# Find JSON metadata files
json_files = list(dataset_folder.rglob("*.json"))

if not json_files:
    print("No JSON files found.")
    raise SystemExit

# Select one JSON file
json_file = json_files[0]

print("\nJSON file:", json_file.name)

# Read metadata
with open(json_file, "r", encoding="utf-8") as file:
    metadata = json.load(file)

print("\nAvailable metadata fields:")
print(list(metadata.keys()))

# Display useful fields only
print("\nSelected metadata:")
for key in [
    "status",
    "cough_detected",
    "respiratory_condition",
    "fever_muscle_pain"
]:
    print(f"{key}: {metadata.get(key, 'Not available')}")

# Find matching audio file
audio_file = None

for extension in AUDIO_EXTENSIONS:
    candidate = json_file.with_suffix(extension)

    if candidate.exists():
        audio_file = candidate
        break

if audio_file is None:
    print("\nNo audio file with the same filename was found.")
    raise SystemExit

print("\nMatching audio:", audio_file.name)

# Load cough audio
try:
    audio, sample_rate = librosa.load(
        str(audio_file),
        sr=None,
        mono=True
    )

    duration = len(audio) / sample_rate

    print("\nAudio successfully loaded!")
    print("Sampling rate:", sample_rate, "Hz")
    print("Duration:", round(duration, 2), "seconds")
    print("Audio samples:", len(audio))

except Exception as error:
    print("\nCould not load audio:", error)
    print("We may need to install FFmpeg for this audio format.")
