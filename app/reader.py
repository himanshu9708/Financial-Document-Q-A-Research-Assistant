"""Read a single PDF page without modifying the original file."""
import base64
import re
from threading import Lock

import pymupdf
import streamlit as st

from src.ingestion.document_manager import valid_pdf

_pdf_lock = Lock()


def pdf_path(root, name):
    directory = root / "data/raw"
    path = directory / name
    if (not valid_pdf(name) or path.is_symlink() or not path.is_file()
            or not path.resolve().is_relative_to(root.resolve())):
        raise ValueError("This PDF is unavailable.")
    return path


def render_page(path, number, evidence):
    with _pdf_lock, pymupdf.open(path) as doc:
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
                    mark.set_colors(stroke=(.35, 1, .68))
                    mark.update()
                    matched = True
                    break
            if matched:
                break
        scale = min(2.5, 1800 / max(page.rect.width, page.rect.height))
        image = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale)).tobytes("png")
        return len(doc), base64.b64encode(image).decode(), matched


def open_pdf(name, page=1, evidence=()):
    st.session_state.reader = dict(name=name, source=page, evidence=evidence, wide=False)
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
        st.caption(info["name"])
        evidence = info["evidence"] if state.page == info["source"] else ()
        try:
            path = pdf_path(root, info["name"])
            total, data, matched = render_page(path, state.page, evidence)
        except (OSError, ValueError, RuntimeError) as error:
            st.warning(str(error))
            return
        prev, page, nxt, zoom = st.columns([1, 2, 1, 2])
        prev.button("‹", help="Previous page", on_click=move, args=(-1,), disabled=state.page <= 1)
        page.number_input("Page", 1, total, key="page", label_visibility="collapsed")
        nxt.button("›", help="Next page", on_click=move, args=(1,), disabled=state.page >= total)
        zoom.selectbox("Zoom", [75, 100, 125, 150, 200], format_func=lambda z: f"{z}%",
                       key="zoom", label_visibility="collapsed")
        note = " · Retrieved passage highlighted" if matched else ""
        st.caption(f"Page {state.page} of {total}{note}")
        st.markdown(f'<div class="sheet"><img alt="PDF page {state.page}" style="width:{state.zoom}%" '
                    f'src="data:image/png;base64,{data}"></div>', unsafe_allow_html=True)
        if evidence:
            with st.expander("Retrieved text", expanded=not matched):
                st.text(evidence[0])
        with path.open("rb") as pdf:
            st.download_button("Download PDF", pdf, file_name=path.name, mime="application/pdf")
