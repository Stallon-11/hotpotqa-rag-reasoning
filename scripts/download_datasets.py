import json
from typing import Any, List
from pathlib import Path
from datasets import load_dataset
from src.config import PathConfig


def save_dataset(dataset: List[Any], file_path: Path) -> None:
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)
    print(f"SAVED DATASET TO {file_path.resolve()} ({len(dataset)} examples)")


def download_datasets() -> None:
    config_path = PathConfig()
    # Load the distractor configuration
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor")

    config_path.dataset_directory.mkdir(parents=True, exist_ok=True)

    # First 500 training examples (for the System 6 ablation experiments)
    train_subset = [dict(row) for row in ds["train"].select(range(500))]
    save_dataset(dataset=train_subset, file_path=config_path.ablation_file)

    # # First 500 training examples (for the System 6 ablation experiments)
    # train_subset = [dict(row) for row in ds["train"].select(range(10))]
    # save_dataset(dataset=train_subset, file_path=config_path.dev_file)

    # Full training split (needed to build the pooled Vector DB across train + validation)
    full_train_dataset = [dict(row) for row in ds["train"]]
    save_dataset(dataset=full_train_dataset, file_path=config_path.train_file)

    # Validation (Dev) split in distractor configuration
    dev_dataset = [dict(row) for row in ds["validation"]]
    save_dataset(dataset=dev_dataset, file_path=config_path.dev_file)


if __name__ == "__main__":
    download_datasets()