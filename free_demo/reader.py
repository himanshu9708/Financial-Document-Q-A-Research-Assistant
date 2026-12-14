"""Read a single PDF page without modifying the original file."""

import base64
import re
from threading import Lock

import pymupdf
import streamlit as st

from pdf_names import valid_pdf

_pdf_lock = Lock()


def pdf_path(root, name):
    directory = root / "data/raw"
    path = directory / name
    if (
        not valid_pdf(name)
        or path.is_symlink()
        or not path.is_file()
        or not path.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError("This PDF is unavailable.")
    return path


def extract_pages(data):
    if not data or len(data) > 10 * 1024**2 or b"%PDF-" not in data[:1024]:
        raise ValueError("Choose a valid PDF up to 10 MB.")
    rows = []
    with _pdf_lock, pymupdf.open(stream=data, filetype="pdf") as doc:
        if doc.needs_pass:
            raise ValueError("Choose an unlocked PDF.")
        if len(doc) > 200:
            raise ValueError("Choose a PDF with at most 200 pages.")
        size = 0
        for page in doc:
            text = " ".join(page.get_text().split())
            size += len(text)
            if size > 800000:
                raise ValueError(
                    "Too much extracted text. Split the PDF into smaller files."
                )
            while text:
                end = (
                    len(text)
                    if len(text) <= 1300
                    else max(1100, text.rfind(" ", 1100, 1300))
                )
                rows.append({"page": page.number + 1, "text": text[:end]})
                if end == len(text):
                    break
                text = text[end - 140 :]
    if not rows:
        raise ValueError("No text found. Use a searchable PDF or run OCR first.")
    return rows


def render_page(path, number, evidence):
    options = (
        {"stream": path, "filetype": "pdf"}
        if isinstance(path, bytes)
        else {"filename": path}
    )
    with _pdf_lock, pymupdf.open(**options) as doc:
        if doc.needs_pass:
            raise ValueError("Password-protected PDF. Download it to open locally.")
        if not 1 <= number <= len(doc):
            raise ValueError("This page is unavailable.")
        page = doc[number - 1]
        matched = False
        for text in evidence:
            for sentence in re.split(r"(?<=[.!?])\s+", " ".join(text.split())):
                if len(sentence) < 20:
                    continue
                hits = page.search_for(sentence[:220])
                if hits:
                    mark = page.add_highlight_annot(hits)
                    mark.set_colors(stroke=(0.35, 1, 0.68))
                    mark.update()
                    matched = True
                    break
            if matched:
                break
        scale = min(2.5, 1800 / max(page.rect.width, page.rect.height))
        image = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale)).tobytes("png")
        return len(doc), base64.b64encode(image).decode(), matched


def open_pdf(name, page=1, evidence=()):
    st.session_state.reader = dict(
        name=name, source=page, evidence=evidence, wide=False
    )
    st.session_state.page = page
    st.session_state.zoom = 100


def move(delta):
    st.session_state.page += delta


def viewer(root):
    state = st.session_state
    info = state.reader
    with st.container(border=True):
        title, expand, close = st.columns([4, 1, 1])
        title.markdown("**Source preview**")
        if expand.button("⛶", help="Toggle full width"):
            info["wide"] = not info["wide"]
            st.rerun()
        if close.button("✕", help="Close preview"):
            del state.reader
            st.rerun()
        doc = state.get("uploads", {}).get(info["name"])
        st.caption(doc["label"] if doc else info["name"])
        evidence = info["evidence"] if state.page == info["source"] else ()
        try:
            path = doc["data"] if doc else pdf_path(root, info["name"])
            total, data, matched = render_page(path, state.page, evidence)
        except (OSError, ValueError, RuntimeError) as error:
            st.warning(str(error))
            return
        prev, page, nxt, zoom = st.columns([1, 2, 1, 2])
        prev.button(
            "‹",
            help="Previous page",
            on_click=move,
            args=(-1,),
            disabled=state.page <= 1,
        )
        page.number_input("Page", 1, total, key="page", label_visibility="collapsed")
        nxt.button(
            "›",
            help="Next page",
            on_click=move,
            args=(1,),
            disabled=state.page >= total,
        )
        zoom.selectbox(
            "Zoom",
            [75, 100, 125, 150, 200],
            format_func=lambda z: f"{z}%",
            key="zoom",
            label_visibility="collapsed",
        )
        note = " · Retrieved passage highlighted" if matched else ""
        st.caption(f"Page {state.page} of {total}{note}")
        st.markdown(
            f'<div class="sheet"><img alt="PDF page {state.page}" style="width:{state.zoom}%" '
            f'src="data:image/png;base64,{data}"></div>',
            unsafe_allow_html=True,
        )
        if evidence:
            with st.expander("Retrieved text", expanded=not matched):
                st.text(evidence[0])
        if doc:
            return
        with path.open("rb") as pdf:
            st.download_button(
                "Download PDF", pdf, file_name=path.name, mime="application/pdf"
            )
