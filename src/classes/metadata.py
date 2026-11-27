import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
from src.config import ROOT_DIRECTORY


class MetaData:
    def __init__(self) -> None:
        self.CHECK_POINT_DIRECTORY = ROOT_DIRECTORY / "checkpoints"
        self.META_DATA_PATH = self.CHECK_POINT_DIRECTORY / "metadata.json"
        self.CHECK_POINT_DIRECTORY.mkdir(parents=True, exist_ok=True)

        self._batch_size: int = 50
        self._batches: List[List[Dict[str, Any]]] = []
        self._completed_batches: List[int] = []

    def exists(self) -> bool:
        return self.META_DATA_PATH.exists()

    def load_metadata(self) -> None:
        with open(self.META_DATA_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)

        self._batch_size = data.get("batch_size", 100)
        self._batches = data.get("batches", [])
        self._completed_batches = data.get("completed_batches", [])

    def get_batch_size(self) -> int:
        return self._batch_size

    def set_batch_size(self, batch_size: int) -> None:
        self._batch_size = batch_size

    def get_batches(self) -> List[List[Dict[str, Any]]]:
        return self._batches

    def set_batches(self, batches: List[List[Dict[str, Any]]]) -> None:
        self._batches = batches

    def is_batch_completed(self, batch_idx: int) -> bool:
        cp_path = self.CHECK_POINT_DIRECTORY / f"checkpoint_{batch_idx}.json"
        return batch_idx in self._completed_batches and cp_path.exists()

    def save_batch_checkpoint(self, batch_idx: int, results: List[Dict[str, Any]]) -> None:
        cp_path = self.CHECK_POINT_DIRECTORY / f"checkpoint_{batch_idx}.json"
        cp_data = {
            "batch_idx": batch_idx,
            "count": len(results),
            "results": results,
            "datetime": datetime.now(timezone.utc).isoformat(),
        }
        with open(cp_path, "w", encoding="utf-8") as f:
            json.dump(cp_data, f, indent=4, ensure_ascii=False)

        if batch_idx not in self._completed_batches:
            self._completed_batches.append(batch_idx)
        self.save()

    def save(self) -> None:
        meta_data = {
            "batch_size": self._batch_size,
            "total_batches": len(self._batches),
            "completed_batches": self._completed_batches,
            "batches": self._batches,
            "datetime": datetime.now(timezone.utc).isoformat(),
        }
        with open(self.META_DATA_PATH, "w", encoding="utf-8") as f:
            json.dump(meta_data, f, indent=4, ensure_ascii=False)