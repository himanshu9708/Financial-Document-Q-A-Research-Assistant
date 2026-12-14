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
                if not sentence.strip():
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
    st.session_state.pop("find_text", None)
    st.session_state.reader = dict(
        name=name, source=page, evidence=evidence, wide=False
    )
    st.session_state.page = page
    st.session_state.zoom = 100


def move(delta):
    st.session_state.page += delta


def document(root, name):
    doc = st.session_state.uploads.get(name)
    return doc["data"] if doc else pdf_path(root, name)


def page_count(root, name):
    path = document(root, name)
    with _pdf_lock:
        with (
            pymupdf.open(stream=path, filetype="pdf")
            if isinstance(path, bytes)
            else pymupdf.open(path)
        ) as pdf:
            return len(pdf)


def viewer(root, docs, sources, compact=False):
    state = st.session_state
    info = state.reader
    name = info["name"]
    state.setdefault("page", info.get("last_page", info["source"]))
    state.setdefault("zoom", info.get("last_zoom", 100))
    info.update(last_page=state.page, last_zoom=state.zoom)
    with st.container(border=True):
        if compact:
            st.markdown("**Document viewer**")
        else:
            title, expand, close = st.columns([5, 1, 1])
            title.markdown("**Document viewer · Source pages**")
            if expand.button("⛶", help="Toggle full width"):
                info["wide"] = not info["wide"]
                st.rerun()
            if close.button("✕", help="Close preview"):
                del state.reader
                state.hide_pdf = True
                st.rerun()
        tabs = st.columns(max(1, len(docs)))
        for tab, (doc, label) in zip(tabs, docs):
            first = next((item for item in sources if item[0] == doc), None)
            page = first[2] if first else 1
            tab.button(
                label[:22] + (f" · {page}" if first else ""),
                type="primary" if doc == name else "secondary",
                key="tab_" + doc,
                use_container_width=True,
                on_click=open_pdf,
                args=(doc, page, first[3].split(" · ") if first else ()),
            )
        total = page_count(root, name)
        if compact:
            prev, page, nxt = st.columns([1, 3, 1])
            zoom, find = st.columns([1, 1])
        else:
            prev, page, nxt, zoom, find = st.columns([1, 2.4, 1, 2.3, 1.6])
        prev.button(
            "‹",
            use_container_width=True,
            help="Previous page",
            on_click=move,
            args=(-1,),
            disabled=state.page <= 1,
        )
        page.number_input("Page", 1, total, key="page", label_visibility="collapsed")
        nxt.button(
            "›",
            use_container_width=True,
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
        with find.popover("Find", use_container_width=True):
            term = st.text_input(
                "Find on this page", key="find_text", max_chars=90
            ).strip()
        evidence = info["evidence"] if state.page == info["source"] else ()
        path = document(root, name)
        try:
            total, data, matched = render_page(
                path, state.page, [term] if term else evidence
            )
        except (OSError, ValueError, RuntimeError) as error:
            st.warning(str(error))
            return
        note = (
            (" · Match highlighted" if matched else " · No match")
            if term
            else (" · Passage highlighted" if matched else "")
        )
        st.caption(f"Page {state.page} of {total}{note}")
        st.markdown(
            f'<div class="sheet {"wide" if info["wide"] else ""}"><img alt="Page {state.page}" style="width:{state.zoom}%" src="data:image/png;base64,{data}"></div>',
            unsafe_allow_html=True,
        )
        if sources:
            st.markdown(f"**Source passages · {len(sources)}**")
            columns = st.columns(2)
            for i, (doc, label, num, text) in enumerate(sources):
                columns[i % 2].button(
                    f"{label[:24]} · p. {num}  ↗",
                    key=f"passage_{i}",
                    help=text[:450],
                    on_click=open_pdf,
                    args=(doc, num, text.split(" · ")),
                    use_container_width=True,
                )
                columns[i % 2].caption(text[:90] + ("…" if len(text) > 90 else ""))
        if evidence:
            with st.expander("Full passage"):
                for text in evidence:
                    st.text(text)
        if not isinstance(path, bytes):
            st.download_button(
                "Download PDF",
                path.read_bytes(),
                file_name=path.name,
                mime="application/pdf",
            )
