
import json
from pathlib import Path
from collections import Counter

folder = Path(
    r"C:\Users\SHREYA\Downloads\public_dataset_v3\coughvid_20211012"
)

extensions = [".webm", ".wav", ".ogg", ".mp3"]

label_counts = Counter()
missing_audio = 0
total_labelled = 0

for json_file in folder.rglob("*.json"):

    try:
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        status = data.get("status")

        if status not in ["healthy", "symptomatic", "COVID-19"]:
            continue

        total_labelled += 1

        audio_file = next(
            (
                json_file.with_suffix(ext)
                for ext in extensions
                if json_file.with_suffix(ext).exists()
            ),
            None
        )

        if audio_file is None:
            missing_audio += 1
            continue

        label_counts[status] += 1

    except (OSError, json.JSONDecodeError):
        continue

print("\n--- TRAINING DATA SUMMARY ---")
print("Labelled JSON files:", total_labelled)
print("Missing audio:", missing_audio)
print("Usable audio with labels:", sum(label_counts.values()))

print("\nClass distribution:")
for label, count in label_counts.items():
    print(label, ":", count)
