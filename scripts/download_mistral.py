from huggingface_hub import snapshot_download

from src.config import ROOT_DIRECTORY

# snapshot_download(
#     repo_id="mistralai/Ministral-3-3B-Base-2512",
#     local_dir= ROOT_DIRECTORY / "Ministral-3-3B-Base-2512",
# )

snapshot_download(
    repo_id="mistralai/Ministral-3-3B-Instruct-2512",
    local_dir=ROOT_DIRECTORY / "Ministral-3-3B-Instruct-2512",
)