import hashlib
from pathlib import Path

from hashing.repository import retrieve_metadata, persist_metadata

class FileHasherService:
    def __init__(self, metadata_file:Path) -> None:
        self.metadata_file = metadata_file

    def save_metadata(self, files: list[Path]) -> None:
        metadata = {
            file.name: calculate_file_hash(file)
            for file in files
        }

        persist_metadata(self.metadata_file, metadata)


    def load_metadata(self) -> dict[str, str]:
        return retrieve_metadata(self.metadata_file)


def calculate_file_hash(path: Path) -> str:
    """Calculate a SHA256 hash for a file."""
    sha256 = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def build_metadata(files: list[Path]) -> dict[str, str]:
    """Write current file hashes."""
    return {
        file.name: calculate_file_hash(file)
        for file in files
    }


def find_changed_files(files: list[Path], metadata:dict[str,str]) -> list[Path]:
    """Return files whose hash differs from stored metadata."""
    changed_files: list[Path] = []

    for file in files:
        stored_hash = metadata.get(file.name)
        current_hash = calculate_file_hash(file)

        if stored_hash != current_hash:
            changed_files.append(file)

    return changed_files