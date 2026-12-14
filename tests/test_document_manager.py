import json
import pytest
import chromadb
from streamlit.testing.v1 import AppTest
from src.ingestion import document_manager as manager


def test_delete_report(tmp_path, monkeypatch):
    raw = tmp_path / "data/raw"
    raw.mkdir(parents=True)
    index = tmp_path / manager.DEFAULT_BM25_INDEX_PATH
    index.parent.mkdir(parents=True)
    collection = chromadb.PersistentClient(path=str(tmp_path / "db")).create_collection("reports")
    for name in ("report.pdf", "report_1.pdf"):
        (raw / name).write_bytes(b"test")
        row = dict(document_name=name, company="ABC", chunk_id=name, text="annual revenue")
        (index.parent / name.replace(".pdf", "_chunks.json")).write_text(json.dumps([row]))
        collection.add(ids=[name], embeddings=[[1., 0.]], metadatas=[row])
    with pytest.raises(ValueError):
        manager.delete_document("../report.pdf", collection, tmp_path)

    from src.retrieval import vector_store
    monkeypatch.setattr(vector_store, "get_chroma_client", lambda path: None)
    monkeypatch.setattr(vector_store, "get_or_create_collection", lambda client: collection)
    listing, deleting = manager.list_documents, manager.delete_document
    monkeypatch.setattr(manager, "list_documents", lambda c, root=tmp_path: listing(c, root))
    monkeypatch.setattr(manager, "delete_document", lambda name, c: deleting(name, c, tmp_path))
    groups = manager.document_groups
    monkeypatch.setattr(manager, "document_groups", lambda c, root=tmp_path: groups(c, root))
    copies = manager.identical_copies
    monkeypatch.setattr(manager, "identical_copies", lambda name: copies(name, tmp_path))
    import pymupdf
    from app import reader
    original_path = reader.pdf_path
    monkeypatch.setattr(reader, "pdf_path", lambda root, name: original_path(tmp_path, name))
    sentence = "Revenue rose because subscription renewals increased."
    with pymupdf.open() as doc:
        doc.new_page()
        doc.new_page().insert_text((72, 100), sentence)
        content = doc.tobytes()
    for file in raw.glob("*.pdf"):
        file.write_bytes(content)
    app = AppTest.from_file("app/streamlit_app.py", default_timeout=60).run()
    assert not app.exception
    app.session_state["history"] = [("Revenue?", {"answer": sentence,
        "sources": [{"document_name": "report_1.pdf", "page_number": 2}],
        "retrieved_chunks": [{"document_name": "report_1.pdf", "page_number": 2, "text": sentence}]})]
    app.run()
    app.button(key="cite_0_0").click().run()
    assert not app.exception
    assert any("passage highlighted" in c.value for c in app.caption)
    next(b for b in app.button if b.label == "‹").click().run()
    assert app.number_input(key="page").value == 1
    app.sidebar.selectbox[0].select("report_1.pdf").run()
    assert app.button(key="delete_report_1.pdf").disabled
    app.checkbox(key="confirm_report_1.pdf").check().run()
    app.button(key="delete_report_1.pdf").click().run()
    assert not app.exception
    assert "reader" not in app.session_state
    assert not app.session_state["history"]
    assert collection.get()["ids"] == ["report.pdf"]
    assert not (raw / "report_1.pdf").exists()
    assert not (index.parent / "report_1_chunks.json").exists()
    assert (raw / "report.pdf").exists()
    assert [c["document_name"] for c in manager.load_bm25_index(str(index)).chunks] == ["report.pdf"]
    (raw / "copy.pdf").write_bytes(content)
    (raw / "other.pdf").write_bytes(b"diff")
    app.run()
    assert app.sidebar.selectbox[0].options == ["report.pdf"]
    assert groups(collection, tmp_path)["Unindexed PDFs in data/raw"] == ["copy.pdf", "other.pdf"]
    app.sidebar.selectbox[0].select("report.pdf").run()
    next(c for c in app.checkbox if c.label.startswith("Also delete")).check().run()
    app.checkbox(key="confirm_report.pdf, copy.pdf").check().run()
    app.button(key="delete_report.pdf").click().run()
    assert not app.exception
    assert sorted(p.name for p in raw.iterdir()) == ["other.pdf"]
    app.button(key="remove_other.pdf").click().run()
    assert not app.exception
    assert (raw / "other.pdf").exists()
    app.button(key="popup_delete_other.pdf").click().run()
    assert not app.exception
    assert not (raw / "other.pdf").exists()
    collection.add(ids=["old"], embeddings=[[1., 0.]], metadatas=[row])
    app.run()
    assert not app.sidebar.selectbox
    assert groups(collection, tmp_path)["Search data without a PDF"] == [row["document_name"]]
    deleting(row["document_name"], collection, tmp_path)
    assert not index.exists()
    assert collection.count() == 0
    assert not listing(collection, tmp_path)


def test_reuse_existing_pdf(tmp_path, monkeypatch):
    from src.ingestion import upload_handler as upload
    collection = chromadb.PersistentClient(path=str(tmp_path / "db")).create_collection("reports")
    pdf = tmp_path / "original.pdf"
    pdf.write_bytes(b"sample")
    monkeypatch.setattr(upload, "parse_pdf", lambda path: [
        {"document_name": pdf.name, "page_number": 1, "text": "financial report " * 100}])
    def index(collection, chunks, embedding_model):
        collection.add(ids=["test"], embeddings=[[1., 0.]], metadatas=[{"document_name": pdf.name}])
    monkeypatch.setattr(upload, "index_chunks", index)
    def submit():
        return upload.process_uploaded_pdf(b"sample", "again.pdf", "ABC", 2025, collection,
            raw_dir=tmp_path, processed_dir=tmp_path, bm25_index_path=tmp_path / "index.pkl")
    assert submit()["filename"] == pdf.name
    with pytest.raises(ValueError, match="already indexed"):
        submit()
    assert list(tmp_path.glob("*.pdf")) == [pdf]
