import json
from pathlib import Path
from src.config import PathConfig
from typing import Dict, List, Any

def read_dataset(filename: Path) -> Dict:
    with open(filename, "r", encoding="utf-8") as file:
        data = json.load(file)
        return data

def save_dataset(dataset: List[Any], file_path: Path) -> None:
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)
    print(f"SAVED DATASET TO {file_path.resolve()}")


def main() -> None:
    data_set_size = 500
    path_config = PathConfig()
    data = read_dataset(filename=path_config.dev_file)
    save_dataset(dataset=data[:data_set_size], file_path=path_config.ablation_file)




if __name__ == "__main__":
    main()
