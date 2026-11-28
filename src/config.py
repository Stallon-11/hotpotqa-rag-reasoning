import os
from pathlib import Path
from dataclasses import dataclass

ROOT_DIRECTORY = Path(__file__).resolve().parent.parent

@dataclass
class PathConfig:
    dataset_directory: Path = ROOT_DIRECTORY / "dataset"
    output_directory: Path = ROOT_DIRECTORY / "outputs"
    checkpoint_directory: Path = ROOT_DIRECTORY / "checkpoints" 

    train_file: Path = ROOT_DIRECTORY / "dataset" / "hotpot_train_v1.json"
    dev_file: Path = ROOT_DIRECTORY / "dataset" / "hotpot_dev_fullwiki_v1.json"
    huggingface_dev_file: Path = ROOT_DIRECTORY / "dataset" / "hotpot_dev_fullwiki_hg.json"
    predictions_file: Path = ROOT_DIRECTORY / "outputs" / "dev_predictions.json"

    meta_data_file: Path = ROOT_DIRECTORY / "checkpoints" / "metadata.json"

    mistral_3_3b_directory: str = "/kaggle/input/datasets/stallonfernandes/mistral-3-3b"
    

@dataclass
class VectorDBConfig:
    db_path: Path = ROOT_DIRECTORY / "chroma_db"
    collection_name: str = "hotpot_wiki"
    embedding_model: str = "all-MiniLM-L6-v2"
    batch_size: int = 500

@dataclass
class PipelineConfig:
    batch_size: int = 100

