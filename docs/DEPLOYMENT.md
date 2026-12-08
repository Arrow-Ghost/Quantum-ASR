# Deployment architecture: central device, radio gateway, receivers, phones

How the live Hindi ↔ English translator is installed in a hall and delivered to a large audience. Every number marked *measured* comes from this repository's own tests; numbers marked *estimate* still need measuring on the target hardware.

---

## 1. Topology

```
                         ┌──────────────────────────────── CENTRAL DEVICE ────────────────────────────────┐
 speaker ──► microphone ─┤ capture 32 ms ► Silero VAD ► stage A: quantum LID + ASR ► stage B: translation   │
   (lavalier / USB)      │                                   │ partial (transcript)        │ final           │
                         │                                   ▼                             ▼                 │
                         │                        ┌──────── BroadcastHub (own thread, never blocks) ───────┐ │
                         │                        │ WebSink: HTTP :8080 + WebSocket :8765                  │ │
                         │                        │ GatewaySink: HarfBuzz shape ► 1-bit pages ► frames      │ │
                         │                        └──────────┬──────────────────────────────┬─────────────┘ │
                         └───────────────────────────────────┼──────────────────────────────┼───────────────┘
                                         Ethernet / Wi-Fi     │                              │ USB serial 921600
                                                              ▼                              ▼
                                                   ┌─────────────────┐           ┌──────────────────────┐
                                                   │ Wi-Fi router/AP │           │ ESP32 GATEWAY        │
                                                   │ (venue LAN)     │           │ CRC check, ESP-NOW   │
                                                   └───────┬─────────┘           │ broadcast × repeat   │
                                                           │ Wi-Fi               └──────────┬───────────┘
                                               ┌───────────┼───────────┐                    │ 2.4 GHz ESP-NOW (LR)
                                               ▼           ▼           ▼          ┌─────────┼─────────┬───────────┐
                                            phone       phone       phone        ▼         ▼         ▼           ▼
                                          (browser,   (QR code,   (picks       ESP32     ESP32     ESP32  …  unlimited
                                           no app)     no app)    language)    receiver  receiver  receiver   receivers
                                                                               + OLED    + OLED    + OLED
```

Three audience channels run from one central device:

| Channel | Who it serves | Carries | Range | Receivers |
|---|---|---|---|---|
| Phone captions | anyone with a smartphone | transcript first, then translation; reader picks English or Hindi | one router's coverage | about 100 to 200 phones per good router (*estimate*) |
| ESP32 receivers | audience without phones, classrooms, kiosks | finished translation as pre-rendered screen pages | about 100 to 200 m line of sight with Long Range mode (*estimate*, less indoors) | unlimited: broadcast, no pairing |
| Loudspeaker | everyone in the room | spoken translation (`--speak`) | the room | everyone |

Only text and tiny bitmaps travel over radio. A sentence is about 100 to 300 bytes of text, or 2.2 KB as two 128 × 64 screen pages (*measured*), so one gateway can serve any number of receivers.

---

## 2. Central device

### 2.1 What it does

| Task | Component | Thread |
|---|---|---|
| Capture microphone audio, 16 kHz mono, 512-sample blocks | `sounddevice` (PortAudio) callback | audio callback |
| Cut speech into sentences | Silero VAD, 350 ms end-of-speech pause | main |
| Detect the language | Whisper-base encoder + 10-qubit hybrid head (CUDA / C++ kernel) | stage A |
| Speech to text | IndicConformer 600M (Hindi), distil-Whisper (English) | stage A |
| Translate | IndicTrans2 200M, both directions | stage B |
| Publish to phones and radio | `BroadcastHub` → `WebSink`, `GatewaySink` | hub, ws, http, gateway |
| Speak the translation (optional) | Windows SAPI via pyttsx3 | tts |

Stage B translates sentence *N* while stage A already recognises sentence *N + 1*, so a speaker who talks continuously never waits for translation. The hub has its own thread and a bounded queue: if a phone or the serial port is slow, the oldest event is dropped instead of stalling speech processing.

### 2.2 Hardware options

| Option | Profile | Expected delay after speech ends | When to use |
|---|---|---|---|
| **RTX 4050 laptop (current)** | `gpu` | about 0.6 to 1.1 s (*measured compute mean 728 ms on 100 clips, plus the 350 ms pause*) | fixed control desk; best quality |
| **Jetson Orin Nano Super 8 GB** | `gpu` (Jetson PyTorch build) | about 1 to 1.5 s (*estimate*) | compact, 15 to 25 W, battery or PoE possible |
| Laptop or mini PC without NVIDIA GPU | `cpu` (int8) | several seconds (*measured: English ASR 6.5 s for a 4.3 s sentence on an i7-1165G7 with OneDrive syncing at 100% CPU; an idle CPU will be faster, but not real-time*) | fallback only |
| Raspberry Pi 5 | `cpu` | slower than the laptop CPU (*estimate*) | not recommended for live use |
| ESP32 / original Jetson Nano | none | cannot run the models | use ESP32 only as gateway or receiver |

**Minimum central spec for live use:** NVIDIA GPU with 6 GB VRAM or more (all models loaded together fitted on the 6 GB RTX 4050 in the benchmark run), 16 GB RAM, 30 GB free disk for models, one free USB port for the gateway.

### 2.3 Peripherals needed at the central device

| Item | Purpose | Notes |
|---|---|---|
| Microphone | speaker's voice | a wireless lavalier or a headset mic beats the laptop mic: less room echo means better recognition |
| Wi-Fi router or access point | phone captions | your own router, not hotel or guest Wi-Fi, which usually blocks phone-to-laptop traffic; the central device can be wired to it |
| ESP32 gateway (USB) | radio receivers | any ESP32 dev board; placed high, clear of metal |
| Loudspeaker or PA input | spoken translation | optional |
| Power | everything | mains with a UPS, or a power bank for Jetson |

### 2.4 Software on the central device

| Layer | Package | Role |
|---|---|---|
| Runtime | Python 3.11, PyTorch 2.6 (CUDA 12.4) | models |
| Quantum | CuPy + NVRTC (custom kernel), C++/OpenMP kernel, PennyLane (reference) | language-ID circuit |
| Models | transformers 4.46.3, onnxruntime-gpu 1.20.1, faster-whisper (CPU profile) | ASR, MT |
| Audio | sounddevice, silero-vad, soundfile | capture, VAD |
| Broadcast | websockets, pyserial, uharfbuzz, freetype-py, qrcode | phones, gateway, Devanagari rendering |

### 2.5 Network ports

| Port | Protocol | Purpose |
|---|---|---|
| 8080 | HTTP | caption page and `config.json` |
| 8765 | WebSocket | live captions, history for late joiners |

Both bind to all interfaces of the central device. Allow Python through the operating system firewall for private networks. Nothing is sent to the internet during a session.

### 2.6 Start-up

```powershell
.\live.ps1 --broadcast --gateway COM5        # GPU profile, phones + radio receivers
.\live.ps1 --broadcast --profile cpu          # no GPU: int8 models
.\.venv\Scripts\python -m qasr broadcast-test --gateway COM5   # test the audience path without any model
```

At start the console prints the phone URL and a QR code, then "All models ready". Each sentence then prints its language, compute time and the number of connected phones and radio packets sent.

---

## 3. ESP32 gateway

| | |
|---|---|
| Board | any ESP32, ESP32-S3 or ESP32-C3 development board with USB |
| Firmware | `firmware/gateway/gateway.ino` (Arduino-ESP32 core 3.x) |
| Link to central | USB serial, 921600 baud |
| Radio | ESP-NOW broadcast to FF:FF:FF:FF:FF:FF, channel `QASR_CHANNEL` (default 1), Espressif Long Range mode, 20 dBm |
| Work per packet | check CRC-16, broadcast the packet `repeat` times (default 2) with 1.5 ms spacing |
| Status | prints `#ok=<frames> crc_err=<n> send_err=<n>` every 10 s on the serial port |

The gateway never renders, fragments or decodes text: the central device sends finished packets. That keeps the firmware under 120 lines, and any receiver language or screen layout change is a Python change only.

**Placement:** high (on a stand or wall), central to the audience, antenna not touching metal. For a very large or multi-room venue, use one gateway per area on different channels (1, 6, 11), each fed by the same central device through its own USB port.

---

## 4. Receiver device

### 4.1 Bill of materials (per receiver)

| Qty | Part | Notes |
|---|---|---|
| 1 | ESP32 development board (ESP32 DevKit, ESP32-C3 or ESP32-S3) | any board with the ESP-NOW radio; small C3/S3 boards draw less power |
| 1 | 0.96" or 1.3" I2C OLED, 128 × 64, SSD1306 (or SH1106 with `USE_SH1106 1`) | the library is already installed in this Arduino setup |
| 1 | 3.7 V LiPo battery, about 1000 mAh | |
| 1 | LiPo charger with protection (TP4056 module with DW01) | USB-C charging |
| 1 | slide switch | power on/off |
| - | enclosure, wires | 3D print or a small project box |

### 4.2 Wiring (ESP32 DevKit)

| OLED pin | ESP32 pin |
|---|---|
| VCC | 3V3 |
| GND | GND |
| SDA | GPIO 21 (`PIN_SDA`) |
| SCL | GPIO 22 (`PIN_SCL`) |

Other boards use different I2C pins: set `PIN_SDA` and `PIN_SCL` at the top of `receiver.ino` to the pins printed on your board.

### 4.3 What the firmware does

1. Joins channel `QASR_CHANNEL` in Long Range mode and listens for ESP-NOW broadcasts. It never transmits, so receivers do not add radio traffic.
2. The radio callback only copies each packet into a FreeRTOS queue (no work in the Wi-Fi task).
3. The main loop reassembles fragments into pages (up to 4 pages in flight, duplicates from repeats ignored by a bitmask) and keeps up to 6 finished pages.
4. A page with index 0 starts a new sentence: it replaces whatever is queued and is shown immediately. Further pages of the same sentence follow every 3.5 s, with a thin scroll bar on the right edge.
5. Beacons every 2 s keep a link indicator: after 7 s without packets a small hollow square appears top-right ("move closer").

### 4.4 Power (*estimates*)

The radio must stay in receive mode to hear broadcasts, so the ESP32 draws roughly 80 to 100 mA continuously plus 10 to 20 mA for the OLED. A 1000 mAh cell gives roughly 8 hours, enough for a full event day; a 2000 mAh cell doubles it. Measure with a USB power meter before an event.

---

## 5. Phone path

1. The central device connects to your router (wired is best).
2. Phones join the same Wi-Fi and open the printed URL or scan the QR code. No app, no internet.
3. The page (`qasr/broadcast/static/index.html`, about 7 KB, no external files) opens a WebSocket, receives the last 50 sentences, then live captions.
4. Each sentence arrives twice: first the transcript the moment recognition finishes, then the translation. The reader chooses **English**, **हिन्दी** or **Both**; because every sentence exists in both languages (transcript + translation), each reader always sees their language.
5. Text size buttons, automatic reconnection with back-off, and the Screen Wake Lock API keep the phone readable for a whole session.

---

## 6. Wire formats

### 6.1 Caption event (hub → phones, JSON over WebSocket)

```json
{"type": "caption", "id": 17, "stage": "asr", "src": "hi", "tgt": "en",
 "text": "मैं कल दिल्ली जा रहा हूँ", "translation": "", "lid_conf": 0.98, "t": 1765180000.1}
{"type": "caption", "id": 17, "stage": "final", "src": "hi", "tgt": "en",
 "text": "मैं कल दिल्ली जा रहा हूँ", "translation": "I am going to Delhi tomorrow", "lid_conf": 0.98, "t": 1765180000.4}
```

### 6.2 Serial frame (central → gateway)

| Bytes | Field |
|---|---|
| 2 | sync `A5 5A` |
| 1 | packet length (1 to 250) |
| 1 | repeat count (1 to 8) |
| n | ESP-NOW packet |
| 2 | CRC-16/CCITT-FALSE over length, repeat and packet, big-endian |

### 6.3 ESP-NOW packet (gateway → receivers, at most 250 bytes)

| Offset | Size | Field |
|---|---|---|
| 0 | 1 | magic `Q` (0x51) |
| 1 | 1 | version 1 |
| 2 | 1 | type: 1 bitmap fragment, 2 text fragment, 3 clear, 4 beacon |
| 3 | 2 | message id, little-endian (one screen page) |
| 5 | 1 | fragment index |
| 6 | 1 | fragment count |
| 7 | 1 | page index within the sentence |
| 8 | 1 | page count of the sentence |
| 9 | 1 | width in pixels |
| 10 | 1 | height in pixels |
| 11 | 1 | language: 0 Hindi, 1 English, 255 other |
| 12 | up to 238 | payload |

A 128 × 64 page is 1,024 bytes, 1 bit per pixel, row-major, most significant bit first (Adafruit_GFX `drawBitmap` layout): 5 fragments. `qasr/broadcast/protocol.py` and `firmware/*/qasr_protocol.h` define the same format; `Reassembler` in Python mirrors the firmware logic and is what the tests run.

---

## 7. Latency budget, end to end

| Step | Phones | ESP32 receivers |
|---|---|---|
| End-of-speech wait (VAD) | 350 ms | 350 ms |
| Language ID + speech recognition (GPU) | part of the 728 ms mean compute (*measured on 100 clips, PyTorch quantum fallback*) | same |
| Transcript to phone (hub → WebSocket, LAN) | 1.3 ms in the test (*measured on localhost*), plus Wi-Fi air time | not sent |
| Translation | remainder of the 728 ms compute | same |
| Render + fragment one Hindi sentence | not needed (phones shape text themselves) | 17 ms (*measured*) |
| Serial transfer, 2.2 KB at 921600 baud | | about 25 ms (*computed*) |
| ESP-NOW air time, 10 fragments × 2 repeats | | about 50 to 200 ms depending on Long Range rate (*estimate*) |
| OLED refresh over 400 kHz I2C | | about 25 ms (*estimate*) |
| **Transcript visible** | **about 0.5 to 0.8 s after the speaker stops** | |
| **Translation visible** | **about 0.9 to 1.1 s** | **about 1.0 to 1.4 s** |

The biggest remaining cost is speech recognition and translation compute, not the quantum step (1.8 ms on the CPU kernel, *measured*; under 1 ms expected on the CUDA kernel) and not the delivery path.

---

## 8. Optimisations in the system

| Where | Optimisation | Effect |
|---|---|---|
| Routing | quantum LID picks one recogniser and one translation direction per sentence | half the ASR compute of running both |
| Pipeline | two stages: translation of sentence N overlaps recognition of sentence N + 1 | no queueing for continuous speakers |
| Perceived latency | transcript pushed to phones before translation finishes | readers see text about 0.2 to 0.4 s earlier (*estimate*) |
| Models | distilled models (distil-Whisper, IndicTrans2 200M), greedy decoding, Whisper language forced, CTC for Hindi | lower compute per sentence |
| GPU | fp16, SDPA attention, TF32, cuDNN autotune, models loaded once and warmed up | no first-sentence stall |
| CPU profile | faster-whisper int8, dynamic int8 Linear layers for translation and IndicWav2Vec, threads pinned to physical cores | runs without a GPU |
| Quantum | custom CUDA kernel (state in shared memory, adjoint gradients) and C++/OpenMP kernel | C++ 21× faster than PennyLane lightning.qubit per training sample at 10 qubits, 73× at batch 64 (*measured*) |
| Delivery threads | hub, HTTP, WebSocket and serial on their own threads with a bounded drop-oldest queue | a slow phone or cable never delays speech processing |
| WebSocket | `broadcast()` with compression off; history replay for late joiners | O(1) work per phone per sentence, no per-client blocking |
| Radio payload | text shaped and rasterised on the central device; receivers only copy bitmaps | tiny firmware, any script, no font memory on the ESP32 |
| Radio reliability | CRC on serial, each packet repeated (default 2×) with spacing, receiver deduplicates by bitmask | survives short interference bursts without ACKs |
| Receiver | radio callback only enqueues; new sentence pre-empts old pages; 400 kHz I2C | display always shows the newest sentence |

---

## 9. Scaling

| Grows | What to do |
|---|---|
| More listeners in one hall | nothing for radio receivers (broadcast); for phones add access points on the same LAN |
| Bigger area | more gateways on channels 1, 6 and 11, each on its own USB port; same packets |
| More simultaneous speakers or rooms | one central device per room, or a larger GPU server running one pipeline per microphone |
| More languages | IndicConformer and IndicTrans2 already cover 22 Indian languages; add labels and data sources (see `configs/indo_aryan.yaml`) |

---

## 10. Reliability and failure modes

| Failure | Effect | Built-in handling |
|---|---|---|
| Radio packet lost | a page is incomplete | each packet sent twice; incomplete pages are evicted when newer ones arrive |
| Receiver out of range | stale text | link indicator after 7 s without beacons |
| Busy 2.4 GHz band | more loss | choose a quiet channel (1, 6 or 11) away from the venue Wi-Fi; Long Range mode on both ends |
| Phone Wi-Fi drops | captions pause | page reconnects with back-off and replays the last 50 sentences |
| USB cable unplugged | radio stops | phones unaffected; error logged; restart the session after reconnecting |
| GPU missing | models cannot load on CUDA | run with `--profile cpu` (slower) |

---

## 11. Security and privacy

- ESP-NOW broadcasts cannot be encrypted (ESP-NOW encryption works only for paired unicast peers), so anyone with an ESP32 nearby can read the captions. Do not use the radio channel for confidential sessions; use the phone channel on a WPA2-protected network instead.
- The caption server listens only on the local network and sends nothing to the internet.
- Audio is never stored. Session logs keep text only (`results/live_sessions/`); disable with `--set live.log_sessions=false`.

---

## 12. Bring-up checklist

1. Flash `firmware/gateway/gateway.ino` to one ESP32 and `firmware/receiver/receiver.ino` to each receiver, all with the same `QASR_CHANNEL` (see `firmware/README.md`).
2. Plug the gateway into the central device; note its port (Device Manager → Ports, e.g. COM5).
3. Connect the central device to your router; note that phones must join the same network.
4. Run `python -m qasr broadcast-test --gateway COM5`: phones show three demo sentences in a loop; receivers show the translations in Devanagari and English.
5. Walk the hall with one receiver to check range; move the gateway higher if the link square appears.
6. Run `.\live.ps1 --broadcast --gateway COM5` and speak.

## 13. What is verified and what is not

| Item | Status |
|---|---|
| Protocol: serial framing, CRC (check value 0x29B1), fragmentation, reassembly with repeats | verified in Python tests |
| Devanagari shaping and 1-bit rendering for a 128 × 64 screen | verified: rendered previews inspected; 17 ms per sentence |
| Phone path: HTTP page, WebSocket, history replay, transcript-then-translation | verified on localhost (1.3 ms hub → client) |
| PennyLane backend correctness and benchmark | verified: matches the PyTorch reference within 6×10⁻⁷ |
| Gateway and receiver firmware | written against the installed Arduino-ESP32 3.3.8 headers; **not yet compiled or flashed** |
| Radio range, packet loss, battery life | **not yet measured** |
| Jetson Orin port | **not yet built** (needs NVIDIA's Jetson PyTorch wheels) |
