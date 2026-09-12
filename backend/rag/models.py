from dataclasses import dataclass, field
from typing import List

@dataclass
class Chunk:
    chunk_id: str
    text: str
    document_id: str
    document_name: str
    source_file: str
    section: str
    heading_path: List[str] = field(default_factory=list)
