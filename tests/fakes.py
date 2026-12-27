"""TEST DOUBLES ONLY - the app never imports this file. They let the pipeline be tested
without downloading models. They say nothing about real retrieval or answer quality."""
import hashlib
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from langchain_core.embeddings import Embeddings

STOP = set("a an the is are was of to in on for and or what who when how does do about say "
           "document many much per be by this that it".split())


class WordHashEmbeddings(Embeddings):
    def embed_query(self, text):
        vector = [0.0] * 512
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if word not in STOP:
                vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 512] += 1.0
        norm = sum(v * v for v in vector) ** 0.5
        if not norm:
            vector[0], norm = 1.0, 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


class FakeOllama(BaseHTTPRequestHandler):
    """Speaks enough of Ollama's HTTP API: model list and streaming chat."""
    requests = []

    def log_message(self, *args):
        pass

    def _send(self, lines):
        body = "".join(json.dumps(x) + "\n" for x in lines).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send([{"models": [{"model": "llama3.2:latest"}, {"model": "big:120b-cloud"}]}])

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append(request)
        system, user = (m["content"] for m in request["messages"][:2])
        if system.startswith("Rewrite"):
            reply = user.split("Last question: ")[1]
            if "unused" in reply:
                reply += " (annual leave)"
        else:  # echo the first line-group of excerpt 1, with its citation
            excerpt = user.split("[1] (")[1].split(")\n", 1)[1].split("\n\n")[0]
            reply = excerpt.replace("\n", " ") + " [1]"
        done = {"model": request["model"], "created_at": "2026-01-01T00:00:00Z"}
        self._send([{**done, "message": {"role": "assistant", "content": reply}, "done": False},
                    {**done, "message": {"role": "assistant", "content": ""}, "done": True,
                     "done_reason": "stop"}])


def start_fake_ollama(port=0):
    server = ThreadingHTTPServer(("127.0.0.1", port), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}"
