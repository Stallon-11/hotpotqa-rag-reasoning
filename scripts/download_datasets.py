import json
from typing import Any, List
from pathlib import Path
from datasets import load_dataset
from src.config import PathConfig


def save_dataset(dataset: List[Any], file_path: Path) -> None:
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)
    print(f"SAVED DATASET TO {file_path.resolve()}")


def main() -> None:
    config_path = PathConfig() 
    ds = load_dataset("hotpotqa/hotpot_qa", "fullwiki")

    config_path.dataset_directory.mkdir(parents=True, exist_ok=True)

    train_dataset = [dict(row) for row in ds["train"].select(range(500))]
    save_dataset(dataset=train_dataset, file_path=config_path.train_file)

    dev_full_dataset = [dict(row) for row in ds["validation"]]
    save_dataset(dataset=dev_full_dataset, file_path=config_path.huggingface_dev_file)


if __name__ == "__main__":
    main()