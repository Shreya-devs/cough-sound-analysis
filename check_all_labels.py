
import json
from pathlib import Path
from collections import Counter

DATASET_PATH = Path(
    r"C:\Users\SHREYA\Downloads\public_dataset_v3\coughvid_20211012"
)

label_counts = Counter()
usable_counts = Counter()

for json_file in DATASET_PATH.glob("*.json"):

    try:
        with open(json_file, "r", encoding="utf-8") as file:
            data = json.load(file)

        label = data.get("status")

        if label in ["healthy", "symptomatic", "COVID-19"]:
            label_counts[label] += 1

            audio_file = json_file.with_suffix(".webm")

            if audio_file.exists():
                usable_counts[label] += 1

    except Exception:
        continue

print("\nCOMPLETE DATASET LABEL COUNTS")
print("--------------------------------")

for label in ["healthy", "symptomatic", "COVID-19"]:
    print(label, ":", label_counts[label])

print("\nRECORDINGS WITH AVAILABLE AUDIO")
print("--------------------------------")

for label in ["healthy", "symptomatic", "COVID-19"]:
    print(label, ":", usable_counts[label])

print("\nCHECK COMPLETED!")
