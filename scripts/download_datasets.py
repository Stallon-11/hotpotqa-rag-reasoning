from pathlib import Path
import urllib.error
import urllib.request


def initialise_dataset_folder() -> Path:
    root_folder_path = Path(__file__).resolve().parent.parent
    dataset_dir = root_folder_path / "datasets"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    return dataset_dir


def download_file(url: str, file_name: str, output_dir: Path) -> None:
    file_path = output_dir / file_name

    try:
        urllib.request.urlretrieve(url, str(file_path))
        print(f"[SUCCESS] | {file_name} downloaded.")
    except (urllib.error.URLError, OSError) as exc:
        print(f"[FAILED]  | {file_name} didn't download: {exc}")


if __name__ == "__main__":
    dataset_files = {
        "hotpot_dev_fullwiki_v1.json": "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_fullwiki_v1.json",
        "sample_dev_pred.json": "https://curtis.ml.cmu.edu/datasets/hotpot/sample_dev_pred.json",
    }

    dataset_dir = initialise_dataset_folder()

    for filename, file_url in dataset_files.items():
        download_file(
            file_name=filename,
            url=file_url,
            output_dir=dataset_dir,
        )