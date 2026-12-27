"""VERDIA AI - private document intelligence on this computer only.  Run: streamlit run app.py"""
import re
import uuid
from datetime import datetime

import config  # noqa: E402  (must be first: it disables telemetry before other imports)
import streamlit as st

from modules import ui
from modules.chat_manager import answer_question, suggested_questions
from modules.embedding_manager import EmbeddingError, LocalEmbeddings
from modules.llm_manager import LLMError, LocalLLM, list_local_models
from modules.pdf_processor import PDFError
from modules.vector_store import VectorStore, document_id

st.set_page_config(page_title="VERDIA AI", page_icon="assets/logo.svg", layout="wide")

PAGES = {"home": "Dashboard", "documents": "My Documents", "chat": "Chat",
         "history": "Chat History", "knowledge": "Knowledge Base", "settings": "Settings"}
QUICK_PROMPTS = ["Summarize this document.", "Explain the main concepts.", "Find important definitions.",
                 "Generate MCQs.", "Give me the key takeaways."]

state = st.session_state
state.setdefault("view", "home")
state.setdefault("chats", {})
state.setdefault("chat_id", None)
state.setdefault("uploader_key", 0)
state.setdefault("notices", [])   # results of the last processing run
state.setdefault("failed", {})    # name -> reason, for this session
state.setdefault("pending", None)
state.setdefault("prefs", {"chunk_size": config.CHUNK_SIZE, "overlap": config.CHUNK_OVERLAP,
                           "top_k": config.TOP_K, "threshold": config.MIN_SIMILARITY,
                           "model": None, "animations": True})
prefs = state.prefs
ui.apply_theme(prefs["animations"])


def plain(text: str) -> str:
    """Escape Markdown so file names are shown literally."""
    return re.sub(r"([\\`*_{}\[\]()<>#+!|~$:])", r"\\\1", text)


def size_text(size: int) -> str:
    return f"{size / 1024:.0f} KB" if size < 1_048_576 else f"{size / 1_048_576:.1f} MB"


@st.cache_resource(show_spinner="Loading the local embedding model...")
def get_store() -> VectorStore:
    return VectorStore(LocalEmbeddings())


@st.cache_data(ttl=15, show_spinner=False)
def ollama_status():
    try:
        return list_local_models(), ""
    except LLMError as error:
        return [], str(error)


try:
    store = get_store()
except EmbeddingError as error:
    st.error(str(error))
    st.stop()
except Exception as error:
    st.error(f"The vector database could not be opened: {error}\n\nClose other copies of the app. If it "
             f"persists, delete the folder `{config.VECTOR_DB_DIR}` and upload your documents again.")
    st.stop()

documents = store.documents()
models, model_error = ollama_status()
if prefs["model"] not in models:
    prefs["model"] = models[0] if models else None
model = prefs["model"]


# ---------------------------------------------------------------- actions
def go(view: str) -> None:
    state.view = view


def current_chat() -> dict:
    if state.chat_id not in state.chats:
        state.chat_id = uuid.uuid4().hex[:8]
        state.chats[state.chat_id] = {"title": "New chat", "turns": [], "docs": [],
                                      "created": datetime.now()}
    return state.chats[state.chat_id]


def new_chat() -> None:
    if current_chat()["turns"]:
        state.chat_id = None
        current_chat()
    go("chat")


def open_chat(chat_id: str) -> None:
    state.chat_id = chat_id
    go("chat")


def delete_chat(chat_id: str) -> None:
    state.chats.pop(chat_id, None)


def clear_current_chat() -> None:
    state.chats.pop(state.chat_id, None)
    state.chat_id = None


def clear_history() -> None:
    state.chats, state.chat_id = {}, None


def remove_document(doc_id: str) -> None:
    store.remove(doc_id)
    state.notices = []


def clear_database() -> None:
    store.clear()
    clear_history()
    state.notices, state.failed = [], {}


def ask_later(question: str) -> None:
    state.pending = question
    go("chat")


def is_stale(info: dict) -> bool:
    return (info["chunk_size"], info["overlap"]) != (prefs["chunk_size"], prefs["overlap"])


def index_files(files: list, slot, force: bool = False) -> list:
    """Index (name, bytes) pairs, showing the stage reached. Returns [(kind, name, message)]."""
    log = []
    for number, (name, data) in enumerate(files):
        def show(stage, fraction, detail, number=number, name=name):
            slot.html(ui.stages(stage, (number + fraction) / len(files), f"{name}: {detail}"))

        def progress(fraction, message):
            stage = 1 if message.startswith("Extracting") else 3 if message == "Indexed" else 2
            show(stage, fraction, message)

        show(0, 0.0, "Reading")
        try:
            if len(data) > config.MAX_FILE_MB * 1_048_576:
                raise PDFError(f"The file is larger than {config.MAX_FILE_MB} MB.")
            info, new = store.add_document(data, name, prefs["chunk_size"], prefs["overlap"], progress, force)
            show(4, 1.0, "Preparing AI assistant")
            state.failed.pop(name, None)
            if not new:
                log.append(("info", name, f"Already indexed as {info['name']}; skipped."))
            elif info["empty_pages"]:
                pages = ", ".join(map(str, info["empty_pages"][:15]))
                more = "..." if len(info["empty_pages"]) > 15 else ""
                log.append(("warning", name, f"Indexed {info['pages']} pages, {info['chunks']} chunks. No text "
                                             f"on page(s) {pages}{more}; if they are scans, they need OCR."))
            else:
                log.append(("success", name, f"Indexed {info['pages']} pages, {info['chunks']} chunks."))
            continue
        except (PDFError, EmbeddingError, ValueError) as error:
            reason = str(error)
        except MemoryError:
            reason = "Not enough memory. Try a smaller file."
        except Exception as error:
            reason = f"Processing failed: {error}"
        state.failed[name] = reason
        log.append(("error", name, reason))
    slot.empty()
    return log


def show_notices() -> None:
    done = sum(kind == "success" for kind, _, _ in state.notices)
    if done:
        ui.success(f"{done} document{'s' if done > 1 else ''} indexed. Your assistant is ready.")
    for kind, name, message in state.notices:
        if kind != "success":
            getattr(st, kind)(f"**{plain(name)}**: {plain(message)}")


def uploader(place: str) -> None:
    files = st.file_uploader("Drag and drop PDF files here, or browse", type=["pdf"],
                             accept_multiple_files=True, key=f"upload_{place}_{state.uploader_key}",
                             label_visibility="collapsed")
    st.caption(f"PDF only · multiple files · up to {config.MAX_FILE_MB} MB each · processed on this computer")
    if files:
        st.caption(" · ".join(f"{plain(f.name)} ({size_text(f.size)})" for f in files))
        label = f"Process {len(files)} document{'s' if len(files) > 1 else ''}"
        if st.button(label, key=f"process_{place}", type="primary", use_container_width=True):
            state.notices = index_files([(f.name, f.getvalue()) for f in files], st.empty())
            state.uploader_key += 1  # empties the uploader so removed files are not re-added
            st.rerun()


@st.dialog("Document text", width="large")
def view_document(doc_id: str, page: int = 1, snippet: str = "") -> None:
    info = store.documents().get(doc_id)
    pages = store.pages(doc_id)
    if not info or not pages:
        st.warning("This document is no longer in your library.")
        if snippet:
            ui.page_text(snippet)
        return
    st.markdown(f"**{plain(info['name'])}**")
    chosen = st.number_input(f"Page (of {len(pages)})", 1, len(pages), min(page, len(pages)))
    ui.page_text(pages[chosen - 1], snippet if chosen == page else "")


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    ui.brand()
    st.button("New Chat", key="new_chat", on_click=new_chat, use_container_width=True)
    for view, label in PAGES.items():
        st.button(label, key=f"nav_{view}", on_click=go, args=(view,), use_container_width=True,
                  type="primary" if state.view == view else "secondary")
    st.write("")
    ui.status_panel(model, bool(models))


# ---------------------------------------------------------------- pages
def home_page() -> None:
    ui.hero()
    with st.container(key="upload_card"):
        st.html(f'<div class="upload-head"><div class="doc-anim">{ui.icon("file-text")}</div>'
                "<b>Add your documents</b>Drag and drop PDFs, or choose Browse files.</div>")
        uploader("home")
    show_notices()
    if documents:
        ui.stats([("files", len(documents), "Documents"),
                  ("file-text", sum(d["pages"] for d in documents.values()), "Pages"),
                  ("database", sum(d["chunks"] for d in documents.values()), "Indexed chunks"),
                  ("brain", "Ready", "Embedding status")])
        st.button("Start chatting", type="primary", on_click=go, args=("chat",), use_container_width=True)
    ui.cards([("shield-check", "Private by Design", "Your documents stay on your local machine."),
              ("search", "Intelligent Search", "Find relevant information across your PDFs."),
              ("zap", "Instant Answers", "Get context-aware answers with page references.")])


def documents_page() -> None:
    st.title("My Documents")
    with st.expander("Upload additional documents", expanded=not documents):
        uploader("library")
    show_notices()
    left, right = st.columns([2, 1])
    query = left.text_input("Search documents", placeholder="Search by file name").strip().lower()
    status = right.selectbox("Status", ["All", "Ready", "Needs re-index", "Failed"])

    shown = [d for d in documents.values() if query in d["name"].lower()
             and status in ("All", "Needs re-index" if is_stale(d) else "Ready")]
    failed = [(n, r) for n, r in state.failed.items() if query in n.lower() and status in ("All", "Failed")]
    if not shown and not failed:
        st.info("No documents match." if documents or state.failed else "Your library is empty.")

    columns = st.columns(2)
    for position, info in enumerate(shown):
        doc_id = info["id"]
        badge = ('<span class="badge warn">Indexed · needs re-index</span>' if is_stale(info)
                 else '<span class="badge">Indexed · Ready</span>')
        with columns[position % 2], st.container(key=f"doc_{doc_id}"):
            st.html(f'<div class="docname">{ui.icon("file-text")}<b>{ui.esc(info["name"])}</b></div>'
                    f'<div class="meta">{info["pages"]} pages · {size_text(info["size"])} · '
                    f'{info["chunks"]} chunks · uploaded {info["added"][:10]}</div>{badge}')
            a, b = st.columns(2)
            if a.button("View text", key=f"view_{doc_id}", use_container_width=True):
                view_document(doc_id)
            path = config.PDF_DIR / f"{doc_id}.pdf"
            if path.exists():
                b.download_button("Download", path.read_bytes(), info["name"], "application/pdf",
                                  key=f"download_{doc_id}", use_container_width=True)
            c, d = st.columns(2)
            if c.button("Re-index", key=f"reindex_{doc_id}", use_container_width=True):
                try:
                    data = path.read_bytes()
                    state.notices = index_files([(info["name"], data)], st.empty(), force=True)
                    st.rerun()
                except OSError as error:
                    st.error(f"The stored file could not be read: {error}")
            with d.popover("Delete", use_container_width=True):
                st.write("Delete this PDF, its text and its embeddings?")
                st.button("Yes, delete", key=f"delete_{doc_id}", type="primary",
                          on_click=remove_document, args=(doc_id,))
    for name, reason in failed:
        st.html(f'<div class="card"><b>{ui.esc(name)}</b><span class="badge fail">Failed</span><br>'
                f"<span>{ui.esc(reason)}</span></div>")


def show_sources(turn, key: str) -> None:
    if turn.warning:
        st.warning(turn.warning)
    if not turn.sources:
        return
    st.html('<div class="sources-title">Sources</div>')
    for source in turn.sources:
        with st.container(key=f"src_{key}_{source['number']}"):
            text = " ".join(source["text"].split())
            st.html(f'<div class="snippet"><b>[{source["number"]}] {ui.esc(source["name"])} · page '
                    f'{source["page"]}</b>{ui.esc(text[:220])}{"…" if len(text) > 220 else ""}</div>')
            if st.button("Open page", key=f"view_src_{key}_{source['number']}"):
                view_document(source["doc_id"], source["page"], source["text"])


def transcript(chat: dict) -> str:
    parts = [f"# {chat['title']}"]
    for turn in chat["turns"]:
        parts.append(f"## {turn.question}\n\n{turn.answer}")
        parts += [f"- [{s['number']}] {s['name']}, page {s['page']}" for s in turn.sources]
    return "\n\n".join(parts)


def chat_page() -> None:
    chat = current_chat()
    st.subheader(plain(chat["title"]))
    chosen = [i for i in chat["docs"] if i in documents]
    chips = st.empty()
    def draw_chips():
        scope = f"{len(chat['docs'])} selected" if chat["docs"] else f"All {len(documents)}"
        chips.html(f'<span class="chip">Documents: {scope}</span>'
            f'<span class="chip">Model: {ui.esc(model or "unavailable")}</span>'
            '<span class="chip">🛡 Private · on this computer</span>')
    if documents:
        scope_key = f"scope_{state.chat_id}"
        state[scope_key] = [i for i in state.get(scope_key, chosen) if i in documents]
        chat["docs"] = st.multiselect("Limit answers to these documents", list(documents),
                                      format_func=lambda i: documents[i]["name"],
                                      placeholder="All documents", key=scope_key)
    draw_chips()
    show_notices()
    if model_error:
        st.error(model_error)
    if not documents:
        st.info("Add a PDF with the attachment button below, or from the Dashboard.")

    for number, turn in enumerate(chat["turns"]):
        key = f"{state.chat_id}_{number}"
        with st.container(key=f"user_{key}"), st.chat_message("user", avatar="assets/user.svg"):
            st.text(turn.question)
        with st.container(key=f"ai_{key}"), st.chat_message("assistant", avatar="assets/logo.svg"):
            st.markdown(turn.answer)
            show_sources(turn, key)
    live = st.container()

    if documents:
        suggestions = QUICK_PROMPTS + [q for q in suggested_questions(store) if q.startswith("What")]
        with st.expander("Suggested questions", expanded=not chat["turns"]):
            columns = st.columns(2)
            for i, suggestion in enumerate(suggestions):
                columns[i % 2].button(suggestion, key=f"suggest_{i}", on_click=ask_later,
                                      args=(suggestion,), disabled=model is None, use_container_width=True)
    if chat["turns"]:
        a, b = st.columns(2)
        a.button("Clear chat", key="clear_chat", on_click=clear_current_chat, use_container_width=True)
        b.download_button("Download chat", transcript(chat), "verdia-chat.md", "text/markdown",
                          key="download_chat", use_container_width=True)

    sent = st.chat_input("Ask about your documents, or attach PDFs", accept_file="multiple",
                         file_type=["pdf"], max_chars=2000)
    question, state.pending = state.pending, None
    if sent:
        question = sent.text.strip() or None
        if sent.files:
            with live:
                state.notices = index_files([(f.name, f.getvalue()) for f in sent.files], st.empty())
            state.pending = question  # answer after the page shows the new documents
            st.rerun()
    if not question:
        return
    with live:
        with st.container(key="user_live"), st.chat_message("user", avatar="assets/user.svg"):
            st.text(question)
        with st.container(key="ai_live"), st.chat_message("assistant", avatar="assets/logo.svg"):
            placeholder = st.empty()
            if not model:
                placeholder.error(model_error)
                return
            placeholder.html(ui.TYPING)
            try:
                turn = answer_question(store, LocalLLM(model), chat["turns"], question, prefs["top_k"],
                                       prefs["threshold"], on_text=placeholder.markdown,
                                       doc_ids=chat["docs"] or None)
            except (LLMError, EmbeddingError) as error:
                placeholder.error(str(error))
                ollama_status.clear()
            except MemoryError:
                placeholder.error("Not enough memory. Close other programs or use a smaller model.")
            except Exception as error:
                placeholder.error(f"The question could not be answered: {error}")
            else:
                if not chat["turns"]:
                    chat["title"] = question[:60]
                chat["turns"].append(turn)
                st.rerun()


def history_page() -> None:
    st.title("Chat History")
    st.caption("Kept in memory only. It is erased when you close or reload this browser tab.")
    chats = [(i, c) for i, c in reversed(list(state.chats.items())) if c["turns"]]
    if not chats:
        st.info("No conversations yet.")
    for chat_id, chat in chats:
        with st.container(key=f"panel_{chat_id}"):
            a, b, c = st.columns([5, 1, 1])
            a.markdown(f"**{plain(chat['title'])}**")
            a.caption(f"{chat['created']:%d %b, %H:%M} · {len(chat['turns'])} question(s)")
            b.button("Open", key=f"open_{chat_id}", on_click=open_chat, args=(chat_id,),
                     use_container_width=True)
            c.button("Delete", key=f"delete_chat_{chat_id}", on_click=delete_chat, args=(chat_id,),
                     use_container_width=True)


def knowledge_page() -> None:
    st.title("Knowledge Base")
    st.caption("Search the indexed passages directly. No language model is involved.")
    ui.stats([("files", len(documents), "Documents"), ("database", store.count(), "Passages in the database"),
              ("brain", "MiniLM-L6", "Embedding model")])
    with st.form("search", border=False):
        query = st.text_input("Search all documents", placeholder="e.g. annual leave")
        st.form_submit_button("Search", key="search_go", type="primary")
    if query.strip():
        state.last_search = query.strip()
    if state.get("last_search") and documents:
        try:
            results = store.search(state.last_search, 8)
        except (EmbeddingError, MemoryError) as error:
            st.error(f"Search failed: {error}")
            return
        st.caption(f"Closest passages for “{plain(state.last_search)}”")
        for i, (chunk, score) in enumerate(results):
            meta = chunk.metadata
            with st.container(key=f"src_search_{i}"):
                weak = "" if score >= prefs["threshold"] else " · below the relevance cutoff"
                st.html(f'<div class="snippet"><b>{ui.esc(meta["source"])} · page {meta["page"]} · '
                        f'similarity {score:.2f}{weak}</b>{ui.esc(chunk.page_content)}</div>')
                if st.button("Open page", key=f"view_search_{i}"):
                    view_document(meta["doc_id"], meta["page"], chunk.page_content)


def bind(name: str) -> dict:
    """Keep a setting when its widget is not on screen."""
    key = f"pref_{name}"
    state.setdefault(key, prefs[name])
    return {"key": key, "on_change": lambda: prefs.update({name: state[key]})}


def settings_page() -> None:
    st.title("Settings")
    with st.container(key="panel_ai"):
        st.subheader("AI")
        if models:
            st.success(f"Connected to Ollama on this computer. {len(models)} local model(s) available.")
            state.pref_model = model
            st.selectbox("Ollama model", models, key="pref_model",
                         on_change=lambda: prefs.update(model=state.pref_model))
        else:
            st.error(model_error)
        st.button("Refresh model list", on_click=ollama_status.clear)
    with st.container(key="panel_rag"):
        st.subheader("Retrieval")
        st.slider("Chunk size (characters)", 200, 1500, step=50, **bind("chunk_size"))
        st.slider("Chunk overlap", 0, 150, step=10, **bind("overlap"))
        st.slider("Passages per question", 2, 8, **bind("top_k"))
        st.slider("Similarity threshold", 0.0, 0.8, step=0.05, **bind("threshold"))
        stale = sum(is_stale(d) for d in documents.values())
        if stale:
            st.warning(f"{stale} document(s) were indexed with other chunk settings. "
                       "Use Re-index in My Documents to apply the new ones.")
    with st.container(key="panel_look"):
        st.subheader("Appearance")
        st.caption("Light theme.")
        st.toggle("Animations", **bind("animations"))
    with st.container(key="panel_privacy"):
        st.subheader("Privacy")
        st.write("Text extraction, embeddings, search and answers all run on this computer.")
        st.caption("Stored unencrypted on this computer:")
        st.code(f"{config.DATA_DIR}\n{config.VECTOR_DB_DIR}", language=None)
        a, b = st.columns(2)
        with a.popover("Clear document database", use_container_width=True):
            st.write("Delete all stored PDFs, extracted text, embeddings and chats?")
            st.button("Yes, delete everything", key="clear_db", type="primary", on_click=clear_database)
        b.button("Clear chat history", key="clear_history", on_click=clear_history, use_container_width=True)


if state.view != "chat":
    state.pending = None
with st.container(key=f"page_{state.view}"):
    {"home": home_page, "documents": documents_page, "chat": chat_page, "history": history_page,
     "knowledge": knowledge_page, "settings": settings_page}[state.view]()
ui.scripts(state.view, len(current_chat()["turns"]) if state.view == "chat" else 0)
