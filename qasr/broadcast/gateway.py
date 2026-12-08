"""ESP32 radio gateway sink: render -> fragment -> USB serial -> ESP-NOW broadcast.

The central device does all the heavy work (shaping, rasterising, fragmenting); the gateway
firmware only checks a CRC and forwards each packet `repeat` times. A beacon every 2 s lets
receivers show whether they are in range.
"""
from __future__ import annotations

import threading
import time

from ..config import Config
from ..utils import get_logger
from .protocol import T_BEACON, T_BITMAP, control_packet, packets_for_page, serial_frame
from .render import pack_bits, render_pages

log = get_logger("qasr.gateway")


class GatewaySink:
    name = "gateway"

    def __init__(self, b: Config):
        import serial

        self.b = b
        self.ser = serial.Serial(b.gateway_port, int(b.gateway_baud), timeout=0.2, write_timeout=1.0)
        self.lock = threading.Lock()
        self.msg_id = int(time.time()) & 0xFFFF
        self.repeat = int(b.repeat)
        self.stats = {"sentences": 0, "packets": 0, "bytes": 0}
        threading.Thread(target=self._reader, daemon=True, name="gw-rx").start()
        threading.Thread(target=self._beacon, daemon=True, name="gw-beacon").start()
        log.info("ESP32 gateway on %s @ %s baud", b.gateway_port, b.gateway_baud)

    def _write(self, pkt: bytes, repeat: int) -> None:
        frame = serial_frame(pkt, repeat)
        with self.lock:
            self.ser.write(frame)
        self.stats["packets"] += 1
        self.stats["bytes"] += len(frame)

    def send(self, event: dict) -> None:
        if event.get("stage") != "final" or not event.get("translation"):
            return  # receivers show the finished translation only
        b, lang = self.b, event["tgt"]
        pages = render_pages(event["translation"], lang, int(b.display_width), int(b.display_height),
                             int(b.font_size), b.get(f"font_{lang}"))
        for k, page in enumerate(pages):
            self.msg_id = (self.msg_id + 1) & 0xFFFF
            for pkt in packets_for_page(self.msg_id, T_BITMAP, pack_bits(page), k, len(pages),
                                        int(b.display_width), int(b.display_height), lang):
                self._write(pkt, self.repeat)
        self.stats["sentences"] += 1

    def _beacon(self) -> None:
        while True:
            time.sleep(2.0)
            try:
                self._write(control_packet(T_BEACON), 1)
            except Exception as e:
                log.warning("gateway write failed: %s", e)
                time.sleep(5)

    def _reader(self) -> None:
        while True:
            try:
                line = self.ser.readline().decode("utf-8", "replace").strip()
                if line:
                    log.debug("gateway: %s", line)
            except Exception:
                time.sleep(1)
