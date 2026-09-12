from pathlib import Path
import re
from .models import Chunk


def parse_front_matter(text: str):
    doc_id_match = re.search(r"\*\*Document ID:\*\*\s*(\S+)", text)
    title_match = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    doc_id = doc_id_match.group(1) if doc_id_match else "UNKNOWN"
    title = title_match.group(1).strip() if title_match else "Untitled Policy"
    return doc_id, title


def load_markdown_documents(data_dir: Path):
    documents = []
    for path in sorted(data_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        doc_id, title = parse_front_matter(text)
        documents.append({
            "path": path,
            "text": text,
            "document_id": doc_id,
            "document_name": title,
        })
    if not documents:
        raise FileNotFoundError(f"No Markdown policy files found in {data_dir}")
    return documents
