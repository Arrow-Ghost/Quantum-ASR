"""Wire formats shared with the ESP32 firmware (firmware/*/qasr_protocol.h mirrors this file).

1. Central -> gateway, USB serial (921600 baud, 8N1):

     A5 5A | len (1) | repeat (1) | packet (len bytes, <= 250) | crc16 (2, big-endian)

   crc16 = CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) over len, repeat and packet.
   The gateway forwards `packet` unchanged as one ESP-NOW broadcast, `repeat` times.

2. Gateway -> receivers, ESP-NOW broadcast (FF:FF:FF:FF:FF:FF), one packet <= 250 bytes:

     off size field
       0   1  magic 'Q' (0x51)
       1   1  version (1)
       2   1  type: 1 BITMAP fragment, 2 TEXT fragment (UTF-8), 3 CLEAR, 4 BEACON
       3   2  msg_id (uint16 LE)  - one screen page; wraps around
       5   1  frag index
       6   1  frag count
       7   1  page index within the sentence
       8   1  page count of the sentence
       9   1  width  (px)
      10   1  height (px)
      11   1  language of the text: 0 hi, 1 en, 255 other
      12  ..  payload (<= 238 bytes)

   A BITMAP page is width x height, 1 bit per pixel, row-major, MSB first, rows padded
   to whole bytes (Adafruit_GFX drawBitmap layout). 128 x 64 = 1024 bytes = 5 fragments.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

MAGIC, VERSION = 0x51, 1
T_BITMAP, T_TEXT, T_CLEAR, T_BEACON = 1, 2, 3, 4
HEADER = 12
MAX_PACKET = 250  # ESP_NOW_MAX_DATA_LEN (v1.0), the safe size for every ESP32 variant
MAX_PAYLOAD = MAX_PACKET - HEADER
LANG_CODE = {"hi": 0, "en": 1}
SYNC = b"\xA5\x5A"


def crc16_ccitt(data: bytes, crc: int = 0xFFFF) -> int:
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def serial_frame(packet: bytes, repeat: int = 1) -> bytes:
    if not 0 < len(packet) <= MAX_PACKET:
        raise ValueError(f"packet length {len(packet)} outside 1..{MAX_PACKET}")
    body = bytes([len(packet), max(1, min(repeat, 8))]) + packet
    return SYNC + body + struct.pack(">H", crc16_ccitt(body))


def packets_for_page(msg_id: int, ptype: int, payload: bytes, page: int, pages: int, width: int, height: int,
                     lang: str) -> list[bytes]:
    n = max(1, -(-len(payload) // MAX_PAYLOAD))
    if n > 255:
        raise ValueError("page too large")
    out = []
    for i in range(n):
        chunk = payload[i * MAX_PAYLOAD:(i + 1) * MAX_PAYLOAD]
        hdr = struct.pack("<BBBHBBBBBBB", MAGIC, VERSION, ptype, msg_id & 0xFFFF, i, n, page, pages, width, height,
                          LANG_CODE.get(lang, 255))
        out.append(hdr + chunk)
    return out


def control_packet(ptype: int, msg_id: int = 0) -> bytes:
    return struct.pack("<BBBHBBBBBBB", MAGIC, VERSION, ptype, msg_id & 0xFFFF, 0, 1, 0, 1, 0, 0, 255)


def parse_packet(pkt: bytes) -> dict:
    if len(pkt) < HEADER or pkt[0] != MAGIC or pkt[1] != VERSION:
        raise ValueError("not a QASR packet")
    _, _, t, mid, fi, fn, pg, pgs, w, h, lang = struct.unpack("<BBBHBBBBBBB", pkt[:HEADER])
    return {"type": t, "msg_id": mid, "frag": fi, "frags": fn, "page": pg, "pages": pgs, "w": w, "h": h,
            "lang": lang, "payload": pkt[HEADER:]}


@dataclass
class Reassembler:
    """Python twin of the receiver firmware's reassembly (used by tests and the virtual receiver)."""

    partial: dict = field(default_factory=dict)

    def feed(self, pkt: bytes):
        p = parse_packet(pkt)
        if p["type"] not in (T_BITMAP, T_TEXT):
            return p if p["type"] in (T_CLEAR, T_BEACON) else None
        slot = self.partial.setdefault(p["msg_id"], {"frags": {}, "meta": p})
        slot["frags"][p["frag"]] = p["payload"]  # duplicates from repeats simply overwrite
        if len(slot["frags"]) == p["frags"]:
            del self.partial[p["msg_id"]]
            data = b"".join(slot["frags"][i] for i in range(p["frags"]))
            return {**{k: v for k, v in p.items() if k != "payload"}, "data": data}
        return None


def parse_serial_stream(buf: bytearray):
    """Yield (repeat, packet) from a byte stream (firmware gateway logic, for tests)."""
    while True:
        i = buf.find(SYNC)
        if i < 0 or len(buf) - i < 6:
            return
        n, rep = buf[i + 2], buf[i + 3]
        end = i + 4 + n + 2
        if len(buf) < end:
            return
        body = bytes(buf[i + 2:i + 4 + n])
        crc = struct.unpack(">H", buf[i + 4 + n:end])[0]
        if crc16_ccitt(body) == crc:
            del buf[:end]
            yield rep, body[2:]
        else:  # resync one byte past this false start
            del buf[:i + 1]
