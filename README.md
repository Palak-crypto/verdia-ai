# VERDIA AI

Chat with your PDF files using AI that runs on your own computer.
Streamlit + LangChain + ChromaDB + Sentence Transformers (all-MiniLM-L6-v2) + Ollama.

## What has and has not been tested
Tested (on Linux): PDF handling, chunking, ChromaDB storage and persistence, citations, error messages,
and the browser workflow. The two AI models could **not** be downloaded in the build environment, so
those runs used small stand-ins (`tests/fakes.py`). **Answer quality with real all-MiniLM-L6-v2 and
Llama 3.2, the relevance threshold (0.25), and installation on Windows are untested.**
Run the acceptance test below once after setup.

## Run on Windows
Unzip the project (do not run it from inside the zip) and double-click **START.bat**.
The first run needs internet: it installs Python 3.12 and Ollama with `winget` if missing, the Python
packages, the embedding model and `llama3.2` (several GB in total). Later runs start the app directly
and work offline. The browser opens at http://localhost:8502.

It also sets `OLLAMA_NO_CLOUD=1` for your Windows user. If Ollama was already running, quit it from the
system tray and run START.bat again so that the setting applies.

Manual setup, if the script fails:

    py -3.12 -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    python download_models.py
    ollama pull llama3.2
    streamlit run app.py

On a machine with 8 GB of memory or less, `ollama pull llama3.2:1b` is lighter, though less accurate.

## Using it
| Screen | What you can do |
|---|---|
| Dashboard | upload PDFs (drag and drop), see totals |
| My Documents | search, filter by status, view text, download, re-index, delete |
| Chat | ask, attach PDFs, limit answers to chosen documents, open cited pages, download the chat |
| Chat History | reopen or delete earlier chats |
| Knowledge Base | search passages without the language model |
| Settings | Ollama model, chunking, retrieval, animations, clearing data |

Chat history is held in memory and is **erased when the browser tab is closed or reloaded**. Use
"Download chat" to keep one. Summaries, key takeaways, definitions and MCQs read only the **opening
passages** (about 8 in all), not the whole document. The theme is light only.

The Manrope font (SIL OFL) and Lucide icons (ISC) are bundled in `assets/`, with their licences.

## Privacy
- The app talks only to Ollama on 127.0.0.1; other hosts and models named `-cloud` are refused.
- The web page is served to this computer only. Telemetry in Streamlit, ChromaDB, LangChain and
  Hugging Face is switched off. Images and links in model output are neutralised.
- A model alias could hide a cloud model from the name check, which is why step 4 matters.
- Files are stored **unencrypted** in `data\` and `vector_db\`. Use BitLocker if the computer is shared,
  and keep the folder out of OneDrive or other sync tools.
- Ollama's desktop app may check for updates on its own; that is outside this app.
- To verify offline use: disconnect the network and use the app.

## How answers are grounded
1. Passages below the minimum relevance are dropped; if none remain the model is not called and you get
   "I couldn't find this information in your uploaded documents."
2. The model is told to use only the passages, cite them, and label interpretations.
3. Source names and page numbers come from stored metadata, not from the model.

These reduce invented answers but **cannot guarantee** none. A citation shows which passage the model
pointed to, not that the passage supports the claim. Check important answers with "Show cited passages".

## Acceptance test (sample PDFs)
Upload everything in `sample_pdfs\` (fictional content).

| File | Expected |
|---|---|
| employee_handbook.pdf, project_orion.pdf | indexed, 2 pages each |
| scanned_example.pdf | OCR message |
| password_protected.pdf | password message |
| corrupted_example.pdf | corrupted / not readable message |
| empty_example.pdf | empty file message |

| Question | Expected |
|---|---|
| How many days of annual leave do full-time employees get? | 24, handbook page 1 |
| Can any of them be carried over? | up to 5, handbook page 1 (tests follow-up) |
| Who leads Project Orion? | Meera Nair, project_orion page 2 |
| What is the capital of France? | "couldn't find" message |
| What is the CEO's salary? | "couldn't find" message |

Then restart the app (chat history resets): the documents should still be listed. Remove one and ask about it again.

If an answer that is in the documents is reported as not found, lower **Settings > Similarity threshold**.
If unrelated passages get used, raise it.

## Automated tests
    pip install -r requirements-dev.txt
    pytest -q

## Troubleshooting
| Problem | Fix |
|---|---|
| "Embedding model is not downloaded" | `python download_models.py` while online |
| "Ollama is not installed" | install it, reopen the terminal, press **Settings > Refresh model list** |
| "Server is not reachable" | start the Ollama app or run `ollama serve` |
| "No local language model found" | `ollama pull llama3.2` |
| Not enough memory / very slow | use `llama3.2:1b`, close other programs; the first answer is slowest |
| `torch` DLL error on import | install the latest Microsoft Visual C++ Redistributable (x64) |
| `pip install` fails | use 64-bit Python 3.12 in a fresh `venv`; enable Windows long paths |
| Port 8501 in use | `streamlit run app.py --server.port 8502` |
| Vector database error | close other copies; delete `vector_db\` and `data\documents.json`, upload again |
| Scanned PDF rejected | OCR it first, e.g. with OCRmyPDF |

## Settings
`config.py` holds defaults. Environment variables: `PRIVATEDOC_LLM`, `PRIVATEDOC_OLLAMA_URL`
(loopback only), `PRIVATEDOC_DATA_DIR`, `PRIVATEDOC_DB_DIR`.

## Limits
Chroma is the vector store; the optional FAISS alternative is not included. No built-in OCR.
Tables, multi-column layouts and images may extract poorly (check "extracted text").
Chat history lasts for the browser session only. Intended for one user.

## Layout
`app.py` screens · `assets/` theme · `config.py` settings · `modules/` PDF, chunking, embeddings, storage, retrieval, LLM, chat ·
`tests/` · `sample_pdfs/` · `data/` your files · `vector_db/` index · `models/` embedding model

<img width="1902" height="627" alt="Screenshot 2026-12-27 232637" src="https://github.com/user-attachments/assets/ec6e78cb-4c9a-4e94-8303-6fe50c3bc13a" />
<img width="1885" height="723" alt="Screenshot 2026-12-27 232603" src="https://github.com/user-attachments/assets/abccd192-da9e-47e2-83b7-a6e36b3215fa" />

