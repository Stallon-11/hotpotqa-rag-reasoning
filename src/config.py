import os
from pathlib import Path
from dataclasses import dataclass

ROOT_DIRECTORY = Path(__file__).resolve().parent.parent

@dataclass
class PathConfig:
    dataset_directory: Path = ROOT_DIRECTORY / "dataset"
    output_directory: Path = ROOT_DIRECTORY / "outputs"

    train_file: Path = ROOT_DIRECTORY / "dataset" / "hotpot_train_v1.1.json"
    dev_file: Path = ROOT_DIRECTORY / "dataset" / "hotpot_dev_fullwiki_v1.json"
    predictions_file: Path = ROOT_DIRECTORY / "outputs" / "dev_predictions.json"

