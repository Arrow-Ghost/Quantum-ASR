"""Phone captions: a static page over HTTP + live captions over WebSocket.

Both servers run on background threads, so the speech pipeline never waits for the
network. Phones on the venue Wi-Fi open http://<central-ip>:<http_port> (QR code printed
at start). Late joiners receive the last `history` sentences on connect.
"""
from __future__ import annotations

import asyncio
import functools
import json
import logging
import socket
import threading
from collections import deque
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ..utils import get_logger

log = get_logger("qasr.web")
logging.getLogger("websockets").setLevel(logging.WARNING)  # one line per phone would flood the console
STATIC = Path(__file__).parent / "static"


def lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # no packet is sent; picks the outgoing interface
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


class _Handler(SimpleHTTPRequestHandler):
    ws_port = 8765

    def do_GET(self):
        if self.path.startswith("/config.json"):
            body = json.dumps({"ws_port": self.ws_port}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def log_message(self, *args):  # keep the console for captions
        pass


class WebSink:
    name = "web"

    def __init__(self, http_port: int = 8080, ws_port: int = 8765, history: int = 50):
        self.http_port, self.ws_port = http_port, ws_port
        self.history: deque = deque(maxlen=history)
        self.clients: set = set()
        self.loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        threading.Thread(target=self._run_ws, daemon=True, name="ws").start()
        handler = functools.partial(type("H", (_Handler,), {"ws_port": ws_port}), directory=str(STATIC))
        self.httpd = ThreadingHTTPServer(("0.0.0.0", http_port), handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True, name="http").start()
        self._ready.wait(5)
        self.url = f"http://{lan_ip()}:{http_port}"
        log.info("phone captions: %s  (WebSocket port %d)", self.url, ws_port)
        _print_qr(self.url)

    def _run_ws(self):
        from websockets.asyncio.server import serve

        async def handler(ws):
            self.clients.add(ws)
            try:
                for msg in list(self.history):
                    await ws.send(msg)
                async for _ in ws:  # the page sends nothing; keep the connection open
                    pass
            finally:
                self.clients.discard(ws)

        async def main():
            async with serve(handler, "0.0.0.0", self.ws_port, compression=None, ping_interval=20):
                self._ready.set()
                await asyncio.Future()

        asyncio.set_event_loop(self.loop)
        self.loop.run_until_complete(main())

    def send(self, event: dict) -> None:
        msg = json.dumps(event, ensure_ascii=False)
        if event.get("stage") == "final":
            self.history.append(msg)
        self.loop.call_soon_threadsafe(self._broadcast, msg)

    def _broadcast(self, msg: str) -> None:
        from websockets.asyncio.server import broadcast

        broadcast(self.clients, msg)  # non-blocking; slow phones are skipped, never stall others

    @property
    def listeners(self) -> int:
        return len(self.clients)


def _print_qr(url: str) -> None:
    try:
        import qrcode

        qr = qrcode.QRCode(border=1)
        qr.add_data(url)
        qr.print_ascii(invert=True)
    except Exception:
        pass
