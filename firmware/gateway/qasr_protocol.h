// Mirror of qasr/broadcast/protocol.py - keep the two in step.
#pragma once
#include <stdint.h>
#include <stddef.h>

#define QASR_MAGIC       0x51  // 'Q'
#define QASR_VERSION     1
#define QASR_T_BITMAP    1
#define QASR_T_TEXT      2
#define QASR_T_CLEAR     3
#define QASR_T_BEACON    4
#define QASR_HEADER      12
#define QASR_MAX_PACKET  250   // ESP_NOW_MAX_DATA_LEN (v1.0)
#define QASR_SYNC1       0xA5
#define QASR_SYNC2       0x5A

#ifndef QASR_CHANNEL
#define QASR_CHANNEL     1     // Wi-Fi channel 1..13; gateway and every receiver must match
#endif
#ifndef QASR_LONG_RANGE
#define QASR_LONG_RANGE  1     // Espressif LR mode: longer range at lower bit rate (both ends)
#endif

// Packet header (little-endian), see protocol.py
//  0 magic | 1 version | 2 type | 3-4 msg_id | 5 frag | 6 frags | 7 page | 8 pages | 9 w | 10 h | 11 lang

static inline uint16_t qasr_crc16(const uint8_t *d, size_t n) {
  uint16_t crc = 0xFFFF;  // CRC-16/CCITT-FALSE
  while (n--) {
    crc ^= (uint16_t)(*d++) << 8;
    for (int i = 0; i < 8; i++) crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
  }
  return crc;
}
