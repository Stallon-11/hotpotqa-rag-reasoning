import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIRECTORY = Path(__file__).resolve().parent.parent


@dataclass
class PathConfig:
    # dataset_directory: Path = ROOT_DIRECTORY / "dataset"
    dataset_directory: Path = Path("/kaggle/input/datasets/stallonfernandes/hotpot-distractor-datatset")
    
    output_directory: Path = ROOT_DIRECTORY / "outputs"
    checkpoint_directory: Path = ROOT_DIRECTORY / "checkpoints"

    train_file: Path = dataset_directory / "hotpot_train_distractor_v1.json"
    dev_file: Path = dataset_directory / "hotpot_dev_distractor_v1.json"
    ablation_file: Path = dataset_directory / "hotpot_train_distractor_500_v1.json"

    # dev_file: Path = dataset_directory / "hotpot_dev_10.json"

    predictions_file: Path = ROOT_DIRECTORY / "outputs" / "dev_predictions.json"

    meta_data_file: Path = ROOT_DIRECTORY / "checkpoints" / "metadata.json"

    mistral_3_3b_instruct_directory: str = os.environ.get(
        "MISTRAL_MODEL_DIR",
        "/kaggle/input/datasets/stallonfernandes/ministral-3-3b-instruct-2512",
    )
    local_fast_instruct_model_directory: Path = Path("/tmp/ministral-3-3b-instruct-2512")

    mistral_3_3b_FT_directory: str = os.environ.get(
            "MISTRAL_MODEL_DIR",
            "/kaggle/input/datasets/stallonfernandes/ministral-3-3b-hotpotqa-bf16-90000",
        )
    local_fast_FT_model_directory: Path = Path("/tmp/ministral-3-3b-hotpotqa-bf16-90000")

    def get_metadata_file(self, system: int) -> Path:
        return self.checkpoint_directory / f"metadata_system_{system}.json"

    def get_predictions_file(self, system: int) -> Path:
        return self.output_directory / f"system_{system}.json"


@dataclass
class VectorDBConfig:
    db_path: Path = ROOT_DIRECTORY / "chroma_db"
    kaggle_db_path: Path = Path("/kaggle/input/datasets/stallonfernandes/hotpot-distractor-vector-db")
    collection_name: str = "hotpot_wiki"
    embedding_model: str = "all-MiniLM-L6-v2"
    batch_size: int = 500


@dataclass
class PipelineConfig:
    batch_size: int = 100