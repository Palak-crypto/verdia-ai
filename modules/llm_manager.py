"""Connection to a local Ollama server. Remote hosts and cloud models are refused."""
import os
import shutil
from pathlib import Path
from urllib.parse import urlparse

from langchain_ollama import ChatOllama
from ollama import Client, ResponseError

import config

LOOPBACK = {"127.0.0.1", "localhost", "::1"}


class LLMError(Exception):
    pass


def check_local(url: str) -> str:
    if urlparse(url).hostname not in LOOPBACK:
        raise LLMError(f"Refusing to use {url}: only an Ollama server on this computer is allowed.")
    return url


def is_cloud_model(model) -> bool:
    """Ollama 'cloud' models run on remote servers even though the API is local."""
    name = (model.model or "").lower()
    tag = name.split(":")[-1]
    return tag == "cloud" or tag.endswith("-cloud") or bool(getattr(model, "remote_host", None))


def ollama_installed() -> bool:
    default = Path(os.getenv("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
    return bool(shutil.which("ollama")) or default.is_file()


def list_local_models(url: str = config.OLLAMA_URL) -> list:
    check_local(url)
    try:
        # trust_env=False: system proxies must never see requests meant for localhost.
        response = Client(host=url, timeout=5, trust_env=False).list()
    except Exception as exc:
        if not ollama_installed():
            raise LLMError("Ollama is not installed. Install it from https://ollama.com/download, "
                           f"then run:  ollama pull {config.DEFAULT_LLM}") from exc
        raise LLMError("Ollama is installed but its server is not reachable. Start the Ollama app "
                       "or run:  ollama serve") from exc
    names = [m.model for m in response.models
             if not is_cloud_model(m) and "embed" not in m.model.lower()]
    if not names:
        raise LLMError(f"No local language model found. Run:  ollama pull {config.DEFAULT_LLM}")
    return sorted(names, key=lambda n: (not n.startswith(config.DEFAULT_LLM), n))


class LocalLLM:
    def __init__(self, model: str, url: str = config.OLLAMA_URL):
        self.model = model
        self.chat = ChatOllama(model=model, base_url=check_local(url), temperature=0,
                               num_ctx=config.LLM_CONTEXT_TOKENS,
                               client_kwargs={"trust_env": False, "timeout": 300})

    def stream(self, messages: list):
        try:
            for chunk in self.chat.stream(messages):
                if chunk.content:
                    yield chunk.content
        except ResponseError as exc:
            if exc.status_code == 404:
                raise LLMError(f"Model '{self.model}' is not installed. Run:  ollama pull {self.model}") from exc
            if "memory" in str(exc).lower():
                raise LLMError("Not enough memory for this model. Close other programs or use a "
                               "smaller one, for example:  ollama pull llama3.2:1b") from exc
            raise LLMError(f"Ollama returned an error: {exc.error}") from exc
        except MemoryError:
            raise
        except Exception as exc:
            raise LLMError(f"Lost the connection to Ollama ({type(exc).__name__}). Is it still running?") from exc

    def invoke(self, messages: list) -> str:
        return "".join(self.stream(messages))
