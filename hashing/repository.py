import json
from pathlib import Path


def retrieve_metadata(metadata_file:Path) -> dict[str, str]:
    """Load stored file hashes."""
    if not metadata_file.exists():
        return {}

    with metadata_file.open("r", encoding="utf-8") as f:
        return json.load(f)


def persist_metadata(metadata_file:Path, metadata:dict) -> None:
    """Write current file hashes to disk."""
    with metadata_file.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Updated metadata: {metadata_file}")