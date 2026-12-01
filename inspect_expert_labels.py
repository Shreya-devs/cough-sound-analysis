
import json
from pathlib import Path
from collections import Counter

DATASET_PATH = Path(
    r"C:\Users\SHREYA\Downloads\public_dataset_v3\coughvid_20211012"
)

expert_counts = Counter()
expert_examples = {}

for json_file in DATASET_PATH.glob("*.json"):

    try:
        with open(json_file, "r", encoding="utf-8") as file:
            data = json.load(file)

        for key in [
            "expert_labels_1",
            "expert_labels_2",
            "expert_labels_3",
            "expert_labels_4"
        ]:

            value = data.get(key)

            if value is not None:

                text = str(value)

                expert_counts[key] += 1

                if key not in expert_examples:
                    expert_examples[key] = []

                if len(expert_examples[key]) < 3:
                    expert_examples[key].append(text)

    except Exception:
        continue

print("EXPERT LABEL COUNTS")
print("====================")

for key, count in expert_counts.items():
    print(key, ":", count)

print("\nEXPERT LABEL EXAMPLES")
print("====================")

for key, examples in expert_examples.items():

    print("\n", key)

    for example in examples:
        print(example)

print("\nInspection completed!")
