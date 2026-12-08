// =====================================================================
//  QASR caption receiver  (ESP32 + 128x64 I2C OLED, Arduino-ESP32 core 3.x)
//
//  Listens for ESP-NOW broadcasts from the gateway, reassembles screen pages and
//  shows them. All text shaping (including Devanagari) happens on the central
//  device, so this firmware needs no fonts and works for any language.
//
//  Libraries: Adafruit GFX, Adafruit SSD1306 (or Adafruit SH110X: set USE_SH1106 1)
//  Wiring (ESP32 DevKit): OLED SDA -> GPIO21, SCL -> GPIO22, VCC -> 3V3, GND -> GND
// =====================================================================
#include <WiFi.h>
#include <esp_now.h>
#include <esp_wifi.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include "qasr_protocol.h"

#ifndef USE_SH1106
#define USE_SH1106 0
#endif
#if USE_SH1106
#include <Adafruit_SH110X.h>
Adafruit_SH1106G display(128, 64, &Wire, -1);
#define WHITE SH110X_WHITE
#else
#include <Adafruit_SSD1306.h>
Adafruit_SSD1306 display(128, 64, &Wire, -1);
#define WHITE SSD1306_WHITE
#endif

#ifndef PIN_SDA
#define PIN_SDA 21
#endif
#ifndef PIN_SCL
#define PIN_SCL 22
#endif
#define PAGE_MS      3500   // time each page of a multi-page sentence stays up
#define SIGNAL_MS    7000   // no packet (beacons come every 2 s) for this long = "no signal"
#define MAX_PAGE     1024   // 128 x 64 / 8
#define SLOTS        4      // pages being reassembled at once
#define QUEUE_PAGES  6      // finished pages waiting to be shown

struct RxPacket { uint8_t len; uint8_t data[QASR_MAX_PACKET]; };
struct Slot { bool used; uint16_t id; uint16_t mask; uint8_t frags, page, pages, w, h; uint32_t t; uint8_t buf[MAX_PAGE]; };
struct Page { uint8_t page, pages, w, h; uint8_t buf[MAX_PAGE]; };

static QueueHandle_t rxq;
static Slot slots[SLOTS];
static Page pageq[QUEUE_PAGES];
static uint8_t q_head = 0, q_len = 0;
static Page showing;
static bool have_page = false;
static uint32_t shown_at = 0, last_rx = 0;
static bool signal_drawn = true;

// Runs in the Wi-Fi task: copy and return immediately.
static void on_recv(const esp_now_recv_info_t *info, const uint8_t *data, int len) {
  if (len < QASR_HEADER || len > QASR_MAX_PACKET || data[0] != QASR_MAGIC || data[1] != QASR_VERSION) return;
  RxPacket p;
  p.len = (uint8_t)len;
  memcpy(p.data, data, len);
  xQueueSend(rxq, &p, 0);  // drop if the queue is full rather than block the radio
}

static void radio_init() {
  WiFi.mode(WIFI_STA);
  WiFi.disconnect();
  esp_wifi_set_promiscuous(true);
  esp_wifi_set_channel(QASR_CHANNEL, WIFI_SECOND_CHAN_NONE);
  esp_wifi_set_promiscuous(false);
#if QASR_LONG_RANGE
  esp_wifi_set_protocol(WIFI_IF_STA, WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N | WIFI_PROTOCOL_LR);
#endif
  esp_now_init();
  esp_now_register_recv_cb(on_recv);
}

static void draw(const Page &p) {
  display.clearDisplay();
  display.drawBitmap(0, 0, (uint8_t *)p.buf, p.w, p.h, WHITE);
  if (p.pages > 1) display.fillRect(126, 62 - (p.page * 60) / p.pages, 2, 60 / p.pages, WHITE);  // page scroll bar
  display.display();
}

static void idle_screen(const char *line2) {
  display.clearDisplay();
  display.setTextColor(WHITE);
  display.setTextSize(1);
  display.setCursor(0, 8);  display.print("QASR live captions");
  display.setCursor(0, 32); display.print(line2);
  display.display();
}

static void push_page(const Slot &s) {
  if (s.page == 0) { q_len = 0; have_page = false; }  // a new sentence replaces whatever is queued
  if (q_len == QUEUE_PAGES) { q_head = (q_head + 1) % QUEUE_PAGES; q_len--; }
  Page &dst = pageq[(q_head + q_len) % QUEUE_PAGES];
  dst.page = s.page; dst.pages = s.pages; dst.w = s.w; dst.h = s.h;
  memcpy(dst.buf, s.buf, (size_t)((s.w + 7) / 8) * s.h);
  q_len++;
}

static void handle(const RxPacket &p) {
  const uint8_t *d = p.data;
  uint8_t type = d[2];
  last_rx = millis();
  if (type == QASR_T_BEACON) return;
  if (type == QASR_T_CLEAR) { q_len = 0; have_page = false; idle_screen("cleared"); return; }
  if (type != QASR_T_BITMAP) return;
  uint16_t id = d[3] | (d[4] << 8);
  uint8_t frag = d[5], frags = d[6], w = d[9], h = d[10];
  size_t page_bytes = (size_t)((w + 7) / 8) * h;
  if (frags == 0 || frags > 16 || frag >= frags || page_bytes > MAX_PAGE) return;
  Slot *s = nullptr, *oldest = &slots[0];
  for (auto &x : slots) {
    if (x.used && x.id == id) { s = &x; break; }
    if (!x.used || x.t < oldest->t) oldest = &x;
  }
  if (!s) {  // start a new page (evict the oldest incomplete one)
    s = oldest;
    s->used = true; s->id = id; s->mask = 0; s->frags = frags; s->page = d[7]; s->pages = d[8]; s->w = w; s->h = h;
  }
  s->t = millis();
  if (s->mask & (1u << frag)) return;  // duplicate from a repeat
  size_t n = p.len - QASR_HEADER, off = (size_t)frag * (QASR_MAX_PACKET - QASR_HEADER);
  if (off + n > page_bytes) return;
  memcpy(s->buf + off, d + QASR_HEADER, n);
  s->mask |= (1u << frag);
  if (s->mask == (uint16_t)((1u << frags) - 1)) { push_page(*s); s->used = false; }
}

void setup() {
  Serial.begin(115200);
  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(400000);  // fast I2C: a full frame in ~25 ms
#if USE_SH1106
  display.begin(0x3C, true);
#else
  display.begin(SSD1306_SWITCHCAPVCC, 0x3C);
#endif
  idle_screen("waiting for signal...");
  rxq = xQueueCreate(24, sizeof(RxPacket));
  radio_init();
}

void loop() {
  RxPacket p;
  while (xQueueReceive(rxq, &p, 0) == pdTRUE) handle(p);
  uint32_t now = millis();
  // advance to the next page: immediately for a new sentence, otherwise after PAGE_MS
  if (q_len && (!have_page || pageq[q_head].page == 0 || now - shown_at >= PAGE_MS)) {
    showing = pageq[q_head];
    q_head = (q_head + 1) % QUEUE_PAGES;
    q_len--;
    have_page = true;
    shown_at = now;
    draw(showing);
    signal_drawn = true;
  }
  bool ok = last_rx && now - last_rx < SIGNAL_MS;
  if (!ok && signal_drawn) {  // small hollow square top-right = out of range
    if (!have_page) idle_screen("no signal - move closer");
    else { display.drawRect(120, 0, 8, 8, WHITE); display.display(); }
    signal_drawn = false;
  } else if (ok && !signal_drawn) {
    if (have_page) draw(showing); else idle_screen("connected - waiting");
    signal_drawn = true;
  }
  delay(5);
}
