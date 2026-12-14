from pathlib import Path
from unittest.mock import Mock, patch

import pymupdf
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def launch():
    app = AppTest.from_file(str(ROOT / "free_demo/demo.py"), default_timeout=30)
    app.secrets["GROQ_API_KEY"] = "fake"
    app.run()
    assert not app.exception
    return app


def upload(app, content):
    file = Mock()
    file.name = "report.pdf"
    file.size = len(content)
    file.getvalue.return_value = content
    with patch("streamlit.file_uploader", return_value=file):
        next(b for b in app.button if b.label == "Add to session").click().run()
    assert not app.exception


def test_upload_sessions(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "free_demo"))
    first = launch()
    second = launch()
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((50, 50), "PrivateOrchid earnings were 500 million.")
        upload(first, pdf.tobytes())
    assert len(first.session_state["uploads"]) == 1
    assert not second.run().session_state["uploads"]
    assert not first.radio
    with patch("requests.post") as post:
        post.return_value.status_code = 200
        post.return_value.json.return_value = {
            "choices": [{"message": {"content": "500 million [1]"}}]
        }
        first.chat_input[0].set_value("What were earnings?").run()
        assert not first.exception
        context = post.call_args.kwargs["json"]["messages"][1]["content"]
        assert "PrivateOrchid" in context and "Amazon" not in context
    first.button(key="source_0_1").click().run()
    assert not first.exception and "reader" in first.session_state
    next(b for b in first.button if b.label == "Confirm deletion").click().run()
    assert not first.exception
    assert not first.session_state["uploads"] and not first.session_state["messages"]
    assert "reader" not in first.session_state
    assert not (ROOT / "free_demo/data/raw/report.pdf").exists()
    upload(second, b"invalid")
    assert not second.session_state["uploads"]
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((50, 50), "One session document")
        upload(first, pdf.tobytes())
        pdf.new_page().insert_text((50, 50), "Another session document")
        upload(first, pdf.tobytes())
    assert len(first.session_state["uploads"]) == 2
    assert not launch().session_state["uploads"]
    next(
        b for b in first.button if b.label == "Clear all session PDFs and chat"
    ).click().run()
    assert not first.exception and not first.session_state["uploads"]
    assert not first.radio and not first.chat_input


def test_report_comparison(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "free_demo"))
    app = launch()
    assert not app.radio and not app.checkbox and not app.chat_input
    assert "reader" not in app.session_state
    for amount in [100, 200]:
        with pymupdf.open() as doc:
            doc.new_page().insert_text((50, 50), f"Revenues were {amount} million.")
            upload(app, doc.tobytes())
    key = list(app.session_state["uploads"])[1]
    app.button(key="tab_" + key).click().run()
    assert not app.exception and app.session_state["reader"]["name"] == key
    app.text_input(key="find_text").set_value("Revenues").run()
    assert any("Match highlighted" in c.value for c in app.caption)
    app.selectbox(key="zoom").select(150).run()
    assert app.session_state["zoom"] == 150
    next(b for b in app.button if b.label == "View full PDF").click().run()
    assert not app.exception and app.session_state["reader"]["wide"]
    assert app.session_state["page"] == 1 and app.session_state["zoom"] == 150
    next(b for b in app.button if b.label == "✕").click().run()
    assert not app.exception and "reader" not in app.session_state
    app.toggle[0].set_value(True).run()
    assert not app.exception


def test_phone_navigation(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "free_demo"))
    with patch("streamlit.components.v1.declare_component", return_value=lambda **kwargs: True):
        app = launch()
        assert not app.chat_input
        with pymupdf.open() as doc:
            doc.new_page().insert_text((50, 50), "Operating income was 500 million.")
            upload(app, doc.tobytes())
        assert app.chat_input
        app.button(key="nav_PDF").click().run()
        assert not app.exception and not app.chat_input
        assert "reader" in app.session_state
        app.button(key="nav_Chat").click().run()
        assert app.chat_input
        app.button(key="nav_Files").click().run()
        next(b for b in app.button if b.label == "Confirm deletion").click().run()
        assert not app.exception and not app.session_state["uploads"]
        assert any(b.label == "Add to session" for b in app.button)


def test_quick_upload(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "free_demo"))
    app = launch()
    with pymupdf.open() as doc:
        doc.new_page().insert_text((50, 50), "Revenue increased by ten percent.")
        data = doc.tobytes()
    file = Mock(size=len(data))
    file.name = "quick.pdf"
    file.getvalue.return_value = data
    with patch("streamlit.file_uploader", side_effect=lambda *args, **kw: file if kw["key"] == "quick_pdf" else None):
        next(b for b in app.button if b.label == "Upload to session").click().run()
    assert not app.exception and len(app.session_state["uploads"]) == 1
    assert app.chat_input and "reader" in app.session_state
