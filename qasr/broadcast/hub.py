"""Fan-out of caption events to every audience channel, off the speech pipeline's threads.

Event (JSON-able dict):
  {"type": "caption", "id": 17, "stage": "asr" | "final", "src": "hi", "tgt": "en",
   "text": "<transcript>", "translation": "<translation or ''>", "lid_conf": 0.98, "t": 1733.2}

`stage = "asr"` is pushed the moment speech recognition finishes (phones show the
transcript immediately); `stage = "final"` follows when the translation is ready.
"""
from __future__ import annotations

import queue
import threading
import time

from ..config import Config
from ..utils import get_logger

log = get_logger("qasr.hub")


class BroadcastHub:
    def __init__(self, cfg: Config, web: bool | None = None, gateway_port: str | None = None):
        b = cfg.broadcast
        self.cfg, self.sinks, self.q = cfg, [], queue.Queue(maxsize=256)
        self.send_partial = bool(b.get("send_partial", True))
        if gateway_port:
            b.gateway_port = gateway_port
        if b.get("web", True) if web is None else web:
            from .web import WebSink

            self.sinks.append(WebSink(int(b.http_port), int(b.ws_port), int(b.history)))
        if b.get("gateway_port"):
            from .gateway import GatewaySink

            self.sinks.append(GatewaySink(b))
        threading.Thread(target=self._run, daemon=True, name="hub").start()

    def publish(self, event: dict) -> None:
        if event.get("stage") == "asr" and not self.send_partial:
            return
        event = {"type": "caption", "t": round(time.time(), 3), **event}
        try:
            self.q.put_nowait(event)
        except queue.Full:  # never block speech processing; drop the oldest
            try:
                self.q.get_nowait()
            except queue.Empty:
                pass
            self.q.put_nowait(event)

    def _run(self) -> None:
        while True:
            ev = self.q.get()
            for s in self.sinks:
                try:
                    s.send(ev)
                except Exception as e:
                    log.warning("%s sink failed: %s", s.name, e)

    def status(self) -> str:
        parts = []
        for s in self.sinks:
            if s.name == "web":
                parts.append(f"phones {s.listeners}")
            elif s.name == "gateway":
                parts.append(f"radio pkts {s.stats['packets']}")
        return ", ".join(parts)
