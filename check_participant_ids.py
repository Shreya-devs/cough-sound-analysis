
import json
from pathlib import Path
from collections import Counter

DATASET_PATH = Path(
    r"C:\Users\SHREYA\Downloads\public_dataset_v3\coughvid_20211012"
)

key_counts = Counter()
total_files = 0

print("Checking COUGHVID metadata...\n")

for json_file in DATASET_PATH.glob("*.json"):

    try:
        with open(json_file, "r", encoding="utf-8") as file:
            data = json.load(file)

        total_files += 1

        for key in data.keys():
            key_counts[key.lower()] += 1

    except Exception:
        continue

print("Total metadata files checked:", total_files)

print("\nALL METADATA FIELD NAMES:")

for key, count in sorted(key_counts.items()):
    print(f"{key}: {count}")

print("\nPOSSIBLE PARTICIPANT IDENTIFIER FIELDS:")

found = False

for key, count in sorted(key_counts.items()):

    if any(word in key for word in [
        "participant",
        "subject",
        "patient",
        "user",
        "person",
        "session"
    ]):
        print(f"{key}: found in {count} files")
        found = True

if not found:
    print("No obvious participant identifier field found.")

print("\nRecording identifier fields:")

for key, count in sorted(key_counts.items()):

    if "uuid" in key or key == "id":
        print(f"{key}: found in {count} files")

print("\nMetadata inspection completed!")
