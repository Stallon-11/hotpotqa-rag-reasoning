
import json
import random
from pathlib import Path
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SPLITS = ROOT / "data" / "splits"

RAW.mkdir(parents=True, exist_ok=True)
SPLITS.mkdir(parents=True, exist_ok=True)

# Download HotpotQA Fullwiki datasets
print("Downloading HotpotQA Training Set...")
train = load_dataset(
    "hotpotqa/hotpot_qa",
    "fullwiki",
    split="train"
)

print("Downloading HotpotQA Fullwiki Dev Set...")
dev = load_dataset(
    "hotpotqa/hotpot_qa",
    "fullwiki",
    split="validation"
)

# Convert Hugging Face format into original HotpotQA JSON format
def convert(sample):
    context = sample["context"]
    facts = sample["supporting_facts"]

    return {
        "_id": sample["id"],
        "question": sample["question"],
        "answer": sample["answer"],
        "type": sample["type"],
        "level": sample["level"],
        "context": [
            [title, sentences]
            for title, sentences in zip(
                context["title"], context["sentences"]
            )
        ],
        "supporting_facts": [
            [title, sent_id]
            for title, sent_id in zip(
                facts["title"], facts["sent_id"]
            )
        ],
    }

# Create a NEW reproducible 200-question development subset
SEED = 2026
rng = random.Random(SEED)
indices = sorted(rng.sample(range(len(train)), 200))

development = [convert(train[i]) for i in indices]

with (SPLITS / "local_train_200.json").open("w", encoding="utf-8") as f:
    json.dump(development, f, ensure_ascii=False, indent=2)

# Keep the entire official Fullwiki Dev set for final evaluation
official_dev = [convert(sample) for sample in dev]

with (RAW / "hotpot_dev_fullwiki_v1.json").open("w", encoding="utf-8") as f:
    json.dump(official_dev, f, ensure_ascii=False)

print("\n========== DATA READY ==========")
print("Training dataset:", len(train))
print("Local development subset:", len(development))
print("Fullwiki Dev:", len(official_dev))
print("First question:", development[0]["question"])
print("Saved under:", ROOT / "data")
