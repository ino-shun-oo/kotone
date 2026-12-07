"""Kotone Studio — 音声 AI の簡易検証ツール（標準ライブラリの HTTP サーバ、ローカル専用）。

既定で 127.0.0.1 にのみバインドし、音声は外部へ送信しない。
"""

from __future__ import annotations

import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from ..api import Kotone
from ..audio import TARGET_SR, ensure_16k, wav_bytes
from ..audio.synth import demo_signal
from ..runtime import available_providers, list_models

STATIC = Path(__file__).parent / "static"
MAX_BYTES = 64 * 1024 * 1024


def waveform_peaks(y: np.ndarray, buckets: int = 1200) -> list[list[float]]:
    if y.size == 0:
        return []
    n = min(buckets, y.size)
    edges = np.linspace(0, y.size, n + 1).astype(int)
    return [[round(float(y[a:b].min()), 4), round(float(y[a:b].max()), 4)] for a, b in zip(edges[:-1], edges[1:]) if b > a]


class _State:
    def __init__(self, vad, asr):
        self.default_vad, self.default_asr = vad, asr
        self.cache: dict[tuple, Kotone] = {}
        self.lock = threading.Lock()

    def engine(self, vad, asr) -> Kotone:
        key = (vad or self.default_vad, asr or self.default_asr)
        with self.lock:
            if key not in self.cache:
                self.cache[key] = Kotone(vad=key[0], asr=key[1])
            return self.cache[key]


def make_handler(state: _State):
    class H(BaseHTTPRequestHandler):
        server_version = "KotoneStudio/0.1"

        def log_message(self, fmt, *args):  # 静かにする
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/info":
                from .. import __version__

                return self._json({"version": __version__, "providers": available_providers(),
                                   "models": [{"name": m.name, "task": m.task, "has_weights": m.has_weights, "is_mock": m.is_mock} for m in list_models()]})
            if u.path == "/api/demo.wav":
                y, _ = demo_signal()
                return self._send(200, wav_bytes(y, TARGET_SR), "audio/wav")
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            u = urlparse(self.path)
            if u.path != "/api/analyze":
                return self._send(404, b"not found", "text/plain")
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0 or n > MAX_BYTES:
                return self._json({"error": f"WAV のサイズが不正です（最大 {MAX_BYTES // 1024 // 1024}MB）"}, 400)
            body = self.rfile.read(n)
            q = parse_qs(u.query)
            vad = (q.get("vad") or [None])[0] or None
            asr = (q.get("asr") or [None])[0] or None
            try:
                y = ensure_16k(body)
                r = state.engine(vad, asr).analyze(y, TARGET_SR)
                d = r.to_dict(tracks=True)
                d["waveform"] = waveform_peaks(y)
                self._json(d)
            except Exception as e:
                self._json({"error": f"{e.__class__.__name__}: {e}"}, 400)

    return H


def serve(host: str = "127.0.0.1", port: int = 8765, vad=None, asr=None, open_browser: bool = True) -> None:
    httpd = ThreadingHTTPServer((host, port), make_handler(_State(vad, asr)))
    url = f"http://{host}:{httpd.server_address[1]}/"
    print(f"Kotone Studio: {url}  (Ctrl+C で終了)", flush=True)
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
