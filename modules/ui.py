"""Presentation helpers: theme, icons and small HTML blocks. No business logic.
All dynamic text is escaped here; fonts and icons are served from assets/ (no web requests)."""
import base64
import html
from functools import lru_cache

import streamlit as st

import config

ASSETS = config.BASE_DIR / "assets"
esc = html.escape

BUTTON_ICONS = {  # widget key (or prefix) -> Lucide icon
    "new_chat": "plus", "nav_home": "layout-dashboard", "nav_documents": "files",
    "nav_chat": "message-square", "nav_history": "history", "nav_knowledge": "library",
    "nav_settings": "settings", "delete_": "trash-2", "reindex_": "refresh-cw", "view_": "eye",
    "download_": "download", "clear_": "trash-2", "search_go": "search", "process_": "upload",
}


@lru_cache(maxsize=None)
def data_uri(path: str, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode((ASSETS / path).read_bytes()).decode()


def icon(name: str, style: str = "") -> str:
    """A Lucide icon as a CSS mask (st.html strips inline SVG)."""
    url = data_uri(f"icons/{name}.svg", "image/svg+xml")
    return f'<i class="li" aria-hidden="true" style="-webkit-mask-image:url({url});mask-image:url({url});{style}"></i>'


@lru_cache(maxsize=None)
def stylesheet() -> str:
    css = [f"@font-face{{font-family:Manrope;src:url({data_uri('fonts/manrope.woff2', 'font/woff2')})"
           " format('woff2');font-weight:200 800;font-display:swap}",
           (ASSETS / "style.css").read_text(encoding="utf-8")]
    for key, name in BUTTON_ICONS.items():
        selector = f".st-key-{key}" if not key.endswith("_") else f'[class*="st-key-{key}"]'
        url = data_uri(f"icons/{name}.svg", "image/svg+xml")
        css.append(f'{selector} button::before{{content:"";width:17px;height:17px;flex:none;margin-right:8px;'
                   f"background:currentColor;-webkit-mask:url({url}) center/contain no-repeat;"
                   f"mask:url({url}) center/contain no-repeat}}")
    return "".join(css)


def apply_theme(animations: bool) -> None:
    css = stylesheet()
    if not animations:
        css += "*,*::before,*::after{animation:none!important;transition:none!important}"
    st.html(f"<style>{css}</style>")


def scripts(view: str, message_count: int) -> None:
    """Drag glow and scroll-to-latest. Purely cosmetic; the app works without it."""
    st.html(f"""<script>
    (() => {{
      if (!window.__verdia) {{
        window.__verdia = true;
        const zone = e => e.target.closest && e.target.closest('[data-testid="stFileUploader"]');
        document.addEventListener('dragover', e => zone(e) && zone(e).classList.add('verdia-drag'));
        for (const type of ['dragleave', 'drop'])
          document.addEventListener(type, e => zone(e) && !zone(e).contains(e.relatedTarget)
                                    && zone(e).classList.remove('verdia-drag'));
      }}
      const view = {view!r}, count = {int(message_count)};
      if (view === 'chat' && count) setTimeout(() => {{
        const all = document.querySelectorAll('[data-testid="stChatMessage"]');
        if (all.length) all[all.length - 1].scrollIntoView({{behavior: 'smooth', block: 'start'}});
      }}, 250);
    }})();
    </script>""", unsafe_allow_javascript=True)


def brand() -> None:
    st.html(f'<div class="brand"><img src="{data_uri("logo.svg", "image/svg+xml")}" alt="VERDIA AI logo">'
            '<div><b>VERDIA AI</b><span>Your Documents. Your Intelligence. Your Privacy.</span></div></div>')


def status_panel(model: str, connected: bool) -> None:
    dot = "dot" if connected else "dot off"
    st.html(f"""<div class="status">
      <div><i class="{dot}"></i><span>Local AI: <b>{'ready' if connected else 'unavailable'}</b></span></div>
      <div><i class="{dot}"></i><span>Ollama: {'connected' if connected else 'not connected'}</span></div>
      <div><span>Model: <b>{esc(model or 'none')}</b></span></div>
      <div><span class="shield">{icon('shield-check')}</span><span><b>100% Local Processing</b><br>
      Your data stays on your device.</span></div></div>""")


def hero() -> None:
    spots = [(8, 22, 0), (90, 16, 1.5), (86, 68, 3), (22, 78, 2)]
    floaters = "".join(icon("file-text", f"left:{x}%;top:{y}%;animation-delay:{d}s") for x, y, d in spots)
    st.html(f"""<div class="floaters" aria-hidden="true">{floaters}</div>
    <div class="hero"><span class="tag">Your Documents. Your Intelligence. Your Privacy.</span>
    <h1>Your Knowledge, All in One Place.</h1>
    <p>Upload your documents, ask anything, and discover insights with your private AI assistant.</p></div>""")


def cards(items: list) -> None:
    """items: (icon, title, text) tuples."""
    st.html('<div class="grid">' + "".join(
        f'<div class="card"><div class="ico">{icon(i)}</div><b>{esc(t)}</b><span>{esc(d)}</span></div>'
        for i, t, d in items) + "</div>")


def stats(items: list) -> None:
    """items: (icon, value, label) tuples."""
    st.html('<div class="grid">' + "".join(
        f'<div class="card"><div class="ico">{icon(i)}</div><span class="num">{esc(str(v))}</span>'
        f"<span>{esc(label)}</span></div>" for i, v, label in items) + "</div>")


STAGES = ["Reading document", "Extracting text", "Creating embeddings", "Indexing document",
          "Preparing AI assistant"]


def stages(current: int, fraction: float, detail: str) -> str:
    rows = "".join(
        f'<div class="stage {"done" if i < current else "now" if i == current else ""}">'
        f'<em>{"✓" if i < current else ""}</em>{i + 1}. {name}</div>' for i, name in enumerate(STAGES))
    return (f'<div class="stages" role="status"><div class="doc-anim">{icon("file-text")}</div>'
            f'<b>{esc(detail)}</b> <span class="badge busy">Processing</span>'
            f'<div class="track"><i style="width:{fraction:.0%}"></i></div>{rows}</div>')


def success(message: str) -> None:
    st.html(f'<div class="success" role="status"><span>{icon("check")}</span><b>{esc(message)}</b></div>')


def page_text(text: str, snippet: str = "") -> None:
    start = text.find(snippet) if snippet else -1
    if start < 0:
        body = esc(text or "(no extractable text on this page)")
    else:
        end = start + len(snippet)
        body = f"{esc(text[:start])}<mark>{esc(text[start:end])}</mark>{esc(text[end:])}"
    st.html(f'<div class="page-view">{body}</div>')


TYPING = '<div class="typing" role="status" aria-label="Writing an answer"><i></i><i></i><i></i></div>'
