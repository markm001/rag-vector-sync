import json
from pathlib import Path

from model.model import Configuration


class ConfigLoader:
    @staticmethod
    def load(path: str | Path) -> Configuration:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        return Configuration(
            database_directory=Path(data["database_directory"]),
            knowledge_directory=Path(data["knowledge_directory"]),
            metadata_file=Path(data["metadata_file"]),
            chunk_size=data.get("chunk_size", 100),
            chunk_overlap=data.get("chunk_overlap", 0),
            model=data.get("model"),
            temperature=data.get("temperature")
        )