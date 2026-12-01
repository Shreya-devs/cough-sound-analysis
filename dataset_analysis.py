
import json
from pathlib import Path
from collections import Counter

# Dataset location
folder = Path(
    r"C:\Users\SHREYA\Downloads\public_dataset_v3\coughvid_20211012"
)

json_files = list(folder.rglob("*.json"))

print("Total JSON files:", len(json_files))

field_counts = Counter()
status_counts = Counter()
audio_count = 0

audio_extensions = [".webm", ".wav", ".ogg", ".mp3"]

for json_file in json_files:

    try:
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        field_counts.update(data.keys())

        if "status" in data:
            status_counts[str(data["status"])] += 1

        # Check matching audio
        for ext in audio_extensions:
            if json_file.with_suffix(ext).exists():
                audio_count += 1
                break

    except Exception as e:
        print("Error:", json_file.name, e)

print("\n--- DATASET SUMMARY ---")

print("\nAvailable metadata fields:")
for field, count in field_counts.most_common():
    print(field, ":", count)

print("\nHealth status labels:")
print(status_counts if status_counts else "No status labels found")

print("\nMatching audio recordings:", audio_count)
