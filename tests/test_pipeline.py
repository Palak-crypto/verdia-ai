import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from modules import chat_manager, llm_manager
from modules.pdf_processor import PDFError, extract_pdf
from modules.text_chunker import chunk_pages
from modules.vector_store import VectorStore
from tests.fakes import FakeOllama, WordHashEmbeddings, start_fake_ollama

SAMPLES = ROOT / "sample_pdfs"


def read(name):
    return (SAMPLES / name).read_bytes()


@pytest.fixture
def store(tmp_path, monkeypatch):
    for attribute, value in {"PDF_DIR": tmp_path / "pdf", "TEXT_DIR": tmp_path / "text",
                             "MANIFEST_PATH": tmp_path / "documents.json",
                             "VECTOR_DB_DIR": tmp_path / "db"}.items():
        monkeypatch.setattr(config, attribute, value)
    return VectorStore(WordHashEmbeddings())


@pytest.fixture
def llm():
    server, url = start_fake_ollama()
    FakeOllama.requests.clear()
    yield llm_manager.LocalLLM("llama3.2", url)
    server.shutdown()


def load(store):
    for name in ("employee_handbook.pdf", "project_orion.pdf"):
        store.add_document(read(name), name)


@pytest.mark.parametrize("name, message", [
    ("scanned_example.pdf", "OCR"), ("password_protected.pdf", "password"),
    ("corrupted_example.pdf", "corrupted"), ("empty_example.pdf", "empty"),
])
def test_bad_pdfs(name, message):
    with pytest.raises(PDFError, match=message):
        extract_pdf(read(name), name)


def test_wrong_format():
    with pytest.raises(PDFError, match="Unsupported"):
        extract_pdf(b"hello", "notes.txt")


def test_chunk_metadata_and_size():
    chunks = chunk_pages(["word " * 400, "", "tail"], "abc", "a.pdf")
    assert all(len(c.page_content) <= 500 for c in chunks)
    assert chunks[-1].metadata["page"] == 3
    assert len({c.metadata["chunk_id"] for c in chunks}) == len(chunks)


def test_index_dedupe_persist_remove(store):
    info, new = store.add_document(read("employee_handbook.pdf"), "employee_handbook.pdf")
    assert new and info["pages"] == 2 and store.count() == info["chunks"]
    assert store.add_document(read("employee_handbook.pdf"), "copy.pdf")[1] is False
    reopened = VectorStore(WordHashEmbeddings())
    assert reopened.count() == info["chunks"] and len(reopened.documents()) == 1
    reopened.remove(info["id"])
    assert reopened.count() == 0 and not reopened.documents()
    assert not list(config.PDF_DIR.iterdir())


def test_failed_embedding_leaves_nothing(store, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("boom")
    monkeypatch.setattr(store.db, "add_documents", boom)
    with pytest.raises(RuntimeError):
        store.add_document(read("project_orion.pdf"), "project_orion.pdf")
    assert store.count() == 0 and not store.documents()


def test_answer_cites_right_page_and_follow_up(store, llm):
    load(store)
    first = chat_manager.answer_question(store, llm, [], "How many days of paid annual leave?")
    assert "24 days" in first.answer
    assert (first.sources[0]["name"], first.sources[0]["page"]) == ("employee_handbook.pdf", 1)
    chat_manager.answer_question(store, llm, [first], "Can unused days be carried?")
    assert "(annual leave)" in FakeOllama.requests[-1]["messages"][1]["content"]


def test_unrelated_question_never_reaches_llm(store, llm):
    load(store)
    turn = chat_manager.answer_question(store, llm, [], "Explain quantum chromodynamics")
    assert turn.answer == config.NOT_FOUND_MESSAGE and not turn.sources
    assert not FakeOllama.requests


def test_empty_database(store, llm):
    assert chat_manager.answer_question(store, llm, [], "Anything?").answer == config.NOT_FOUND_MESSAGE


def test_summary_and_suggestions(store, llm):
    load(store)
    turn = chat_manager.answer_question(store, llm, [], "Summarise project_orion")
    assert turn.sources[0]["name"] == "project_orion.pdf"
    assert any("budget summary" in s for s in chat_manager.suggested_questions(store))


def test_citations_cannot_be_invented_and_output_is_safe():
    chunks = chunk_pages(["The sky is blue."], "x", "a.pdf")
    turn = chat_manager.finalise("q", "Blue [1, 9] ![t](http://evil.example/?q=1) <img src=x>", chunks)
    assert "[9]" not in turn.answer and "![" not in turn.answer and "<img" not in turn.answer
    assert [s["number"] for s in turn.sources] == [1]
    assert chat_manager.finalise("q", "No citation here.", chunks).warning


def test_only_local_models_and_hosts():
    server, url = start_fake_ollama()
    assert llm_manager.list_local_models(url) == ["llama3.2:latest"]
    server.shutdown()
    with pytest.raises(llm_manager.LLMError, match="Refusing"):
        llm_manager.list_local_models("http://example.com:11434")


@pytest.mark.parametrize("installed, message", [(False, "not installed"), (True, "not reachable")])
def test_ollama_errors(monkeypatch, installed, message):
    monkeypatch.setattr(llm_manager, "ollama_installed", lambda: installed)
    with pytest.raises(llm_manager.LLMError, match=message):
        llm_manager.list_local_models("http://127.0.0.1:1")


def test_real_embedding_class_with_tiny_untrained_model(tmp_path):
    """Exercises the load/encode code offline. Weights are random: not a quality test."""
    from sentence_transformers import SentenceTransformer, models
    from transformers import BertConfig, BertModel, BertTokenizer
    from modules.embedding_manager import EmbeddingError, LocalEmbeddings
    with pytest.raises(EmbeddingError, match="download_models"):
        LocalEmbeddings(tmp_path / "missing")
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "leave", "days"]))
    hf = tmp_path / "hf"
    BertModel(BertConfig(vocab_size=7, hidden_size=32, num_hidden_layers=1,
                         num_attention_heads=2, intermediate_size=64)).save_pretrained(hf)
    BertTokenizer(str(vocab)).save_pretrained(hf)
    transformer = models.Transformer(str(hf))
    pooling = models.Pooling(32)
    SentenceTransformer(modules=[transformer, pooling]).save(str(tmp_path / "st"))
    vectors = LocalEmbeddings(tmp_path / "st").embed_documents(["leave days", "days"])
    assert len(vectors) == 2 and abs(sum(v * v for v in vectors[0]) - 1) < 1e-4


def test_answers_can_be_limited_to_selected_documents(store, llm):
    load(store)
    orion = next(d["id"] for d in store.documents().values() if d["name"] == "project_orion.pdf")
    question = "How many days of paid annual leave?"
    assert chat_manager.answer_question(store, llm, [], question, doc_ids=[orion]).sources == []
    assert {d.metadata["doc_id"] for d, _ in store.search(question, 5, [orion])} == {orion}
    summary = chat_manager.answer_question(store, llm, [], "Give me the key takeaways.", doc_ids=[orion])
    assert summary.sources[0]["doc_id"] == orion


@pytest.mark.parametrize("prompt", ["Summarize this document.", "Explain the main concepts.",
                                    "Find important definitions.", "Generate MCQs.",
                                    "Give me the key takeaways."])
def test_quick_prompts_get_context(store, prompt):
    from modules.retriever import retrieve
    load(store)
    assert retrieve(store, prompt)


def test_code_blocks_are_shown_as_written_but_html_outside_is_escaped():
    out = chat_manager.safe_markdown("<b>x</b>\n```html\n<p>hi</p>\n```\n![a](http://x)")
    assert "<p>hi</p>" in out and "&lt;b>" in out and "![" not in out
