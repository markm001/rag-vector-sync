from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class Configuration:
    """Configuration Object for Manager"""
    database_directory: Path
    knowledge_directory: Path
    metadata_file: Path
    chunk_size:int = 100,
    chunk_overlap:int = 0,
    model: str = "nomic-embed-text",
    temperature:float = 0.0
