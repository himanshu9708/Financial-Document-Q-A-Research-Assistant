"""Manage individual reports in the shared Streamlit knowledge base."""
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock

from src.ingestion.build_vector_index import DEFAULT_BM25_INDEX_PATH, load_all_chunks
from src.retrieval.bm25_retriever import build_bm25_index, load_bm25_index, save_bm25_index
from src.retrieval.vector_store import delete_document_chunks

ROOT = Path(__file__).resolve().parents[2]
# Serialize uploads and deletions across Streamlit sessions.
document_lock = RLock()


def valid_pdf(name):
    return (isinstance(name, str) and Path(name).name == name
            and "\\" not in name and Path(name).suffix.lower() == ".pdf")


def document_groups(collection, root=ROOT):
    """Separate searchable PDFs, files on disk and orphaned search records."""
    raw = {p.name for p in (root / "data/raw").glob("*")
           if valid_pdf(p.name) and p.is_file() and not p.is_symlink()}
    indexed = {m["document_name"] for m in collection.get(include=["metadatas"])["metadatas"]}
    index = root / DEFAULT_BM25_INDEX_PATH
    if index.is_file() and not index.is_symlink():
        indexed.update(c["document_name"] for c in load_bm25_index(str(index)).chunks)
    records = indexed.copy()
    for path in (root / "data/processed").glob("*_chunks.json"):
        if not path.is_symlink():
            records.update(c["document_name"] for c in json.loads(path.read_text(encoding="utf-8")))
    return {
        "Indexed PDFs": sorted(raw & indexed),
        "Unindexed PDFs in data/raw": sorted(raw - indexed),
        "Search data without a PDF": sorted(name for name in records - raw if valid_pdf(name)),
    }


def list_documents(collection, root=ROOT):
    return sorted(name for group in document_groups(collection, root).values() for name in group)


def pdf_digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.digest()


def identical_copies(name, root=ROOT):
    raw = root / "data/raw"
    target = raw / name
    if not valid_pdf(name) or target.is_symlink() or not target.is_file():
        return []
    size = target.stat().st_size
    digest = pdf_digest(target)
    return sorted(p.name for p in raw.iterdir()
                  if p.name != name and valid_pdf(p.name) and not p.is_symlink()
                  and p.is_file() and p.stat().st_size == size and pdf_digest(p) == digest)


def delete_document(name, collection, root=ROOT):
    if not valid_pdf(name):
        raise ValueError("Choose a PDF filename.")
    raw = root / "data/raw" / name
    processed = root / "data/processed"
    chunks = processed / f"{raw.stem}_chunks.json"
    index = root / DEFAULT_BM25_INDEX_PATH
    with document_lock:
        if name not in list_documents(collection, root):
            raise ValueError("This report is no longer available.")
        for path in (raw, chunks, index):
            if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
                raise ValueError("Unsafe document path.")
            if path.exists() and (not path.is_file() or path.resolve().name != path.name):
                raise ValueError("Ambiguous file path.")
        if chunks.exists() and any(c["document_name"] != name for c in
                                   json.loads(chunks.read_text(encoding="utf-8"))):
            raise ValueError("The chunk file belongs to another report.")

        # Some older reports exist only in the saved keyword index.
        rows = load_bm25_index(str(index)).chunks if index.exists() else []
        rows = {c["chunk_id"]: c for c in rows + load_all_chunks(processed)
                if c["document_name"] != name}
        processed.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=processed) as folder:
            staged = Path(folder) / index.name
            if rows:
                save_bm25_index(build_bm25_index(list(rows.values())), str(staged))
            delete_document_chunks(collection, name)
            if rows:
                staged.replace(index)
            else:
                index.unlink(missing_ok=True)
            chunks.unlink(missing_ok=True)
            raw.unlink(missing_ok=True)
            if raw.exists():
                raise OSError(f"{name} still exists in data/raw.")
