import json
from datetime import datetime, timezone
from typing import Any, Dict, List
from src.config import PathConfig


class MetaData:
    def __init__(self, system: int, subtype: str = "") -> None:
        # if system < 1 or system > 6:
        #     raise ValueError("system must have a value between 1 and 5!")

        paths = PathConfig()
        self.system: int = system
        self.subtype = subtype
        self.CHECK_POINT_DIRECTORY = paths.checkpoint_directory
        self.OUTPUT_DIRECTORY = paths.output_directory
        self.META_DATA_PATH = self.CHECK_POINT_DIRECTORY / f"metadata_system_{self.system}{self.subtype}.json"
        self.BATCHES_PATH = self.CHECK_POINT_DIRECTORY / f"batches_system_{self.system}{self.subtype}.json"

        self.CHECK_POINT_DIRECTORY.mkdir(parents=True, exist_ok=True)
        self.OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

        self._batch_size: int = 100
        self._batches: List[List[Dict[str, Any]]] = []
        self._completed_batches: List[int] = []
        self._checkpoints: List[str] = []

    def get_checkpoint_filename(self, batch_idx: int) -> str:
        return f"checkpoint_system_{self.system}{self.subtype}_batch_{batch_idx}.json"

    def get_checkpoint_path(self, batch_idx: int) -> Any:
        return self.CHECK_POINT_DIRECTORY / self.get_checkpoint_filename(batch_idx)

    def exists(self) -> bool:
        return self.META_DATA_PATH.exists() and self.BATCHES_PATH.exists()

    def load_metadata(self) -> None:
        with open(self.META_DATA_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        with open(self.BATCHES_PATH, "r", encoding="utf-8") as f:
            self._batches = json.load(f)

        self.system = data.get("system", self.system)
        self._batch_size = data.get("batch_size", 100)
        self._completed_batches = data.get("completed_batches", [])
        self._checkpoints = data.get("checkpoints", [])

    def get_batch_size(self) -> int:
        return self._batch_size

    def set_batch_size(self, batch_size: int) -> None:
        self._batch_size = batch_size

    def get_batches(self) -> List[List[Dict[str, Any]]]:
        return self._batches

    def set_batches(self, batches: List[List[Dict[str, Any]]]) -> None:
        self._batches = batches
        with open(self.BATCHES_PATH, "w", encoding="utf-8") as f:
            json.dump(self._batches, f, ensure_ascii=False)

    def get_checkpoints(self) -> List[str]:
        return self._checkpoints

    def is_batch_completed(self, batch_idx: int) -> bool:
        cp_filename = self.get_checkpoint_filename(batch_idx)
        cp_path = self.CHECK_POINT_DIRECTORY / cp_filename
        return (
            batch_idx in self._completed_batches
            and cp_filename in self._checkpoints
            and cp_path.exists()
        )

    def is_all_completed(self) -> bool:
        total = len(self._batches)
        if total == 0:
            return False
        return all(self.is_batch_completed(idx) for idx in range(total))

    def save_batch_checkpoint(self, batch_idx: int, results: List[Dict[str, Any]]) -> None:
        cp_filename = self.get_checkpoint_filename(batch_idx)
        cp_path = self.CHECK_POINT_DIRECTORY / cp_filename

        cp_data = {
            "batch_idx": batch_idx,
            "count": len(results),
            "results": results,
            "datetime": datetime.now(timezone.utc).isoformat(),
        }
        with open(cp_path, "w", encoding="utf-8") as f:
            json.dump(cp_data, f, indent=2, ensure_ascii=False)

        if batch_idx not in self._completed_batches:
            self._completed_batches.append(batch_idx)
        if cp_filename not in self._checkpoints:
            self._checkpoints.append(cp_filename)

        self.save()

    def export_final_output(self) -> Any:
        formatted_output: Dict[str, Dict[str, Any]] = {
            "answer": {},
            "sp": {},
        }

        for batch_idx in range(len(self._batches)):
            cp_path = self.get_checkpoint_path(batch_idx)
            with open(cp_path, "r", encoding="utf-8") as f:
                cp_data = json.load(f)

            for item in cp_data.get("results", []):
                qid = str(item.get("id") or item.get("_id", ""))
                if not qid:
                    continue

                ans = item.get("predicted_answer", item.get("answer", ""))
                sp = item.get("sp", item.get("supporting_facts", []))

                formatted_output["answer"][qid] = ans
                formatted_output["sp"][qid] = sp

        output_path = self.OUTPUT_DIRECTORY / f"system_{self.system}{self.subtype}.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(formatted_output, f, indent=2, ensure_ascii=False)

        return output_path

    def save(self) -> None:
        meta_data = {
            "system": self.system,
            "batch_size": self._batch_size,
            "total_batches": len(self._batches),
            "completed_batches": self._completed_batches,
            "checkpoints": self._checkpoints,
            "datetime": datetime.now(timezone.utc).isoformat(),
        }
        with open(self.META_DATA_PATH, "w", encoding="utf-8") as f:
            json.dump(meta_data, f, indent=2, ensure_ascii=False)