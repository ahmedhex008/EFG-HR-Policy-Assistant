import re
from .models import Chunk


def section_aware_chunks(document):
    """Split Markdown policies on headings while keeping heading context with content."""
    lines = document["text"].splitlines()
    chunks = []
    h1 = document["document_name"]
    h2 = None
    h3 = None
    body = []
    section = "Document overview"

    def flush():
        nonlocal body
        text = "\n".join(body).strip()
        if not text:
            body = []
            return
        # Drop metadata-only lines from the first chunk; metadata is stored separately.
        if section == "Document overview":
            cleaned = re.sub(r"^\*\*Document ID:\*\*.*$", "", text, flags=re.MULTILINE)
            cleaned = re.sub(r"^\*\*Last updated:\*\*.*$", "", cleaned, flags=re.MULTILINE)
            text = cleaned.strip()
        if not text:
            body = []
            return
        heading_path = [h1] + [x for x in (h2, h3) if x]
        chunk_id = f"{document['document_id']}::" + re.sub(r"[^a-z0-9]+", "-", "::".join(heading_path).lower()).strip("-")
        chunks.append(Chunk(
            chunk_id=chunk_id,
            text=f"Policy: {h1}\nSection: {section}\n\n{text}",
            document_id=document["document_id"],
            document_name=h1,
            source_file=document["path"].name,
            section=section,
            heading_path=heading_path,
        ))
        body = []

    for line in lines:
        if line.startswith("### "):
            flush()
            h3 = line[4:].strip()
            section = h3
        elif line.startswith("## "):
            flush()
            h2 = line[3:].strip()
            h3 = None
            section = h2
        elif line.startswith("# "):
            h1 = line[2:].strip()
        else:
            body.append(line)
    flush()
    return chunks


def build_chunks(documents):
    chunks = []
    for doc in documents:
        chunks.extend(section_aware_chunks(doc))
    return chunks
