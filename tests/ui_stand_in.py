"""TEST ONLY: runs app.py with the stand-in embeddings from fakes.py."""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402,F401
import modules.embedding_manager as em  # noqa: E402
from tests.fakes import WordHashEmbeddings  # noqa: E402

em.LocalEmbeddings = WordHashEmbeddings
runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
