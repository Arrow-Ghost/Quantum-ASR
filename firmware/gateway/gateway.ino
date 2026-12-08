// =====================================================================
//  QASR radio gateway  (ESP32 / ESP32-S3 / ESP32-C3, Arduino-ESP32 core 3.x)
//
//  USB serial from the central computer  ->  ESP-NOW broadcast to every receiver.
//  The central device does all rendering and fragmentation; this firmware only
//  checks each frame's CRC and broadcasts the packet `repeat` times.
//
//  Serial frame:  A5 5A | len | repeat | packet[len] | crc16 (BE, over len..packet)
//  Board: any ESP32 with USB. Baud: 921600 (match broadcast.gateway_baud).
// =====================================================================
#include <WiFi.h>
#include <esp_now.h>
#include <esp_wifi.h>
#include "qasr_protocol.h"

static const uint8_t BCAST[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
static uint32_t n_ok = 0, n_crc = 0, n_send_err = 0, last_stats = 0;

enum ParseState { WAIT_S1, WAIT_S2, GET_LEN, GET_REP, GET_DATA, GET_CRC1, GET_CRC2 };
static ParseState st = WAIT_S1;
static uint8_t frame[2 + QASR_MAX_PACKET];  // len, repeat, packet
static uint16_t pos = 0, need = 0, crc_rx = 0;

static void radio_init() {
  WiFi.mode(WIFI_STA);
  WiFi.disconnect();
  esp_wifi_set_promiscuous(true);  // channel can only be forced while not associated
  esp_wifi_set_channel(QASR_CHANNEL, WIFI_SECOND_CHAN_NONE);
  esp_wifi_set_promiscuous(false);
#if QASR_LONG_RANGE
  esp_wifi_set_protocol(WIFI_IF_STA, WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N | WIFI_PROTOCOL_LR);
#endif
  esp_wifi_set_max_tx_power(80);  // 20 dBm (units of 0.25 dBm)
  if (esp_now_init() != ESP_OK) {
    Serial.println("#esp_now_init failed");
    delay(1000);
    ESP.restart();
  }
  esp_now_peer_info_t peer = {};
  memcpy(peer.peer_addr, BCAST, 6);
  peer.channel = QASR_CHANNEL;
  peer.ifidx = WIFI_IF_STA;
  peer.encrypt = false;
  esp_now_add_peer(&peer);
}

static void broadcast(const uint8_t *pkt, size_t len, uint8_t repeat) {
  for (uint8_t r = 0; r < repeat; r++) {
    esp_err_t e;
    int tries = 0;
    while ((e = esp_now_send(BCAST, pkt, len)) == ESP_ERR_ESPNOW_NO_MEM && tries++ < 50) delay(1);  // TX queue full
    if (e != ESP_OK) n_send_err++;
    if (r + 1 < repeat) delayMicroseconds(1500);  // spread repeats past short interference bursts
  }
}

void setup() {
  Serial.setRxBufferSize(8192);
  Serial.begin(921600);
  radio_init();
  Serial.printf("#qasr-gateway ready ch=%d lr=%d\n", QASR_CHANNEL, QASR_LONG_RANGE);
}

void loop() {
  while (Serial.available()) {
    uint8_t b = (uint8_t)Serial.read();
    switch (st) {
      case WAIT_S1: if (b == QASR_SYNC1) st = WAIT_S2; break;
      case WAIT_S2: st = (b == QASR_SYNC2) ? GET_LEN : (b == QASR_SYNC1 ? WAIT_S2 : WAIT_S1); break;
      case GET_LEN:
        if (b == 0 || b > QASR_MAX_PACKET) { st = WAIT_S1; n_crc++; break; }
        frame[0] = b; need = b; st = GET_REP; break;
      case GET_REP: frame[1] = b; pos = 0; st = GET_DATA; break;
      case GET_DATA: frame[2 + pos++] = b; if (pos == need) st = GET_CRC1; break;
      case GET_CRC1: crc_rx = (uint16_t)b << 8; st = GET_CRC2; break;
      case GET_CRC2:
        crc_rx |= b;
        if (qasr_crc16(frame, 2 + need) == crc_rx && frame[2] == QASR_MAGIC) {
          broadcast(frame + 2, need, frame[1] ? frame[1] : 1);
          n_ok++;
        } else {
          n_crc++;
        }
        st = WAIT_S1;
        break;
    }
  }
  if (millis() - last_stats > 10000) {
    last_stats = millis();
    Serial.printf("#ok=%lu crc_err=%lu send_err=%lu\n", (unsigned long)n_ok, (unsigned long)n_crc,
                  (unsigned long)n_send_err);
  }
}
