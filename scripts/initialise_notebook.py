import shutil
import kagglehub
from pathlib import Path
from src.config import PathConfig, VectorDBConfig
from scripts.download_datasets import download_datasets

def download_kaggle_dataset(dataset: str, target_dir: Path):
    print(f"Downloading {dataset} ...")

    # Downloads and extracts to kagglehub's cache without credentials
    cached_path = Path(kagglehub.dataset_download(dataset))

    # Copy to your chosen project directory
    target_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(cached_path, target_dir, dirs_exist_ok=True)

    print(f"Dataset ready at {target_dir.resolve()}")
    return target_dir

def main():
    path_config = PathConfig()
    db_config = VectorDBConfig()

    # [STEP 1]: DOWNLOAD DATASETS
    download_datasets()

    # [STEP 2]: DOWNLOAD COMPILED CHROMA DB
    download_kaggle_dataset(
        dataset="stallonfernandes/hotpot-distractor-vector-db",
        target_dir=db_config.db_path
    )

    # [STEP 3]: DOWNLOAD MINISTRAL 3 3B INSTRUCT
    download_kaggle_dataset(
            dataset="stallonfernandes/ministral-3-3b-instruct-2512",
            target_dir=path_config.local_fast_instruct_model_directory
        )

    # [STEP 3]: DOWNLOAD MINISTRAL 3 3B FINE-TUNED
    download_kaggle_dataset(
            dataset="stallonfernandes/ministral-3-3b-hotpotqa-bf16-90000",
            target_dir=path_config.local_fast_FT_model_directory
        )
    

if __name__ == "__main__":
    main()