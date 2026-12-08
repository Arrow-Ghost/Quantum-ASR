# ESP32 firmware

| Sketch | Runs on | Job |
|---|---|---|
| `gateway/gateway.ino` | one ESP32 plugged into the central device by USB | receives finished packets over serial, checks CRC, broadcasts them by ESP-NOW |
| `receiver/receiver.ino` | every audience receiver (ESP32 + 128 × 64 I2C OLED) | reassembles screen pages and shows them |

Written for the **Arduino-ESP32 core 3.x** (tested against the 3.3.8 headers: ESP-NOW receive callback `void(const esp_now_recv_info_t*, const uint8_t*, int)`). Full architecture: `../docs/DEPLOYMENT.md`.

## Flashing (Arduino IDE 2)

1. Boards Manager: install **esp32 by Espressif Systems** (3.x).
2. Library Manager (receiver only): **Adafruit SSD1306** and **Adafruit GFX** (or **Adafruit SH110X** for SH1106 screens).
3. Open `gateway/gateway.ino`, select your board and port, Upload. Open Serial Monitor at **921600** baud: it prints `#qasr-gateway ready ch=1 lr=1`.
4. Open `receiver/receiver.ino`, set `PIN_SDA` / `PIN_SCL` for your board (ESP32 DevKit: 21 / 22), Upload to each receiver. The screen shows "QASR live captions / waiting for signal...".

## Settings (top of each sketch or `qasr_protocol.h`)

| Setting | Default | Notes |
|---|---|---|
| `QASR_CHANNEL` | 1 | must be identical on the gateway and every receiver; pick 1, 6 or 11, away from busy venue Wi-Fi |
| `QASR_LONG_RANGE` | 1 | Espressif LR mode for longer range at lower bit rate; must match on both ends |
| `USE_SH1106` | 0 | set 1 for 1.3" SH1106 screens |
| `PAGE_MS` | 3500 | how long each page of a long sentence stays up |

`qasr_protocol.h` exists in both sketch folders (Arduino compiles each folder on its own); keep both copies identical to `qasr/broadcast/protocol.py`.

## Test without speech models

```powershell
.\.venv\Scripts\python -m qasr broadcast-test --gateway COM5
```

Receivers show three demo sentences in Hindi and English in a loop; the gateway's Serial Monitor shows the `#ok=` counter rising.
