from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import shutil
import kagglehub
from scripts.download_datasets import download_datasets
from src.config import PathConfig, VectorDBConfig


def download_kaggle_dataset(dataset: str, target_dir: Path) -> Path:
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

    # [STEP 2 & 3]: DOWNLOAD KAGGLE ARTIFACTS IN PARALLEL
    tasks = [
        (
            "stallonfernandes/hotpot-distractor-vector-db",
            db_config.db_path,
        ),
        (
            "stallonfernandes/ministral-3-3b-instruct-2512",
            path_config.local_fast_instruct_model_directory,
        ),
        (
            "stallonfernandes/ministral-3-3b-hotpotqa-bf16-90000",
            path_config.local_fast_FT_model_directory,
        ),
    ]

    with ThreadPoolExecutor(max_workers=len(tasks)) as executor:
        futures = {
            executor.submit(download_kaggle_dataset, dataset, target_dir): dataset
            for dataset, target_dir in tasks
        }
        for future in as_completed(futures):
            dataset = futures[future]
            # Raises any exception encountered in the worker thread
            future.result()
            print(f"Finished: {dataset}")


if __name__ == "__main__":
    main()