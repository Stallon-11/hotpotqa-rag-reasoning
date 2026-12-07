import shutil
from pathlib import Path
from src.config import PathConfig
from scripts.download_datasets import main as download_dataset_main


def stage_input_files(source_dir: str | Path, target_dir: str | Path) -> bool:
    src = Path(source_dir)
    target = Path(target_dir)

    if target.exists():
        return True

    if not src.exists():
        return False

    print(f"[STAGE] Copying from {src} to {target}...")
    target.parent.mkdir(parents=True, exist_ok=True)

    if src.is_dir():
        shutil.copytree(src, target)
    else:
        shutil.copy2(src, target)

    return target.exists()


def main() -> None:
    path_config = PathConfig()

    # Datasets
    datasets = [
        "/kaggle/input/datasets/stallonfernandes/hotpot-train-distractor-500-v1",
        "/kaggle/input/datasets/stallonfernandes/hotpot-train-distractor-v1",
        "/kaggle/input/datasets/stallonfernandes/hotpot-dev-distractor-v1",
    ]
    output_ds = [
        path_config.ablation_file,
        path_config.train_file,
        path_config.dev_file,
    ]

    assert len(datasets) == len(output_ds), "Dataset source/target count mismatch!"

    for src_dir, target_dir in zip(datasets, output_ds):
        if not stage_input_files(source_dir=src_dir, target_dir=target_dir):
            print("[STAGE] Kaggle dataset not found. Falling back to download script...")
            download_dataset_main()
            break

    # LLMs
    kaggle_llm_paths = [
        "/kaggle/input/datasets/stallonfernandes/ministral-3-3b-instruct-2512",
        "/kaggle/input/datasets/stallonfernandes/ministral-3-3b-hotpotqa-bf16-90000",
    ]
    output_llm_paths = [
        path_config.local_fast_instruct_model_directory,
        path_config.local_fast_FT_model_directory,
    ]

    assert len(kaggle_llm_paths) == len(output_llm_paths), "LLM source/target count mismatch!"

    for src_dir, target_dir in zip(kaggle_llm_paths, output_llm_paths):
        if not stage_input_files(source_dir=src_dir, target_dir=target_dir):
            print(f"STAGING FAILED! Please make sure that you imported: {src_dir}")


if __name__ == "__main__":
    main()