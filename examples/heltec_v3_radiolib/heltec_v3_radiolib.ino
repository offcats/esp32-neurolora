/*
 * esp32-neurolora — Drop-in RadioLib Example for Heltec WiFi LoRa 32 V3 (ESP32-S3 + SX1262)
 *
 * IMPORTANT (Zero-SPI RX rule):
 *   Never poll SX1262 over SPI during active reception! Active SPI switching noise couples into
 *   the RF front-end and desensitizes SX1262 by several dB. Wait strictly on DIO1 (IRQ_RX_DONE),
 *   then read the 38-byte FIFO once after reception finishes.
 */
#include <Arduino.h>
#include <RadioLib.h>
#include "neurolora.h"

/* Heltec WiFi LoRa 32 V3 / Wireless Stick Lite V3 pinout */
#define LORA_NSS   8
#define LORA_DIO1 14
#define LORA_RST  12
#define LORA_BUSY 13
#define LORA_SCK   9
#define LORA_MISO 11
#define LORA_MOSI 10

SX1262 radio = new Module(LORA_NSS, LORA_DIO1, LORA_RST, LORA_BUSY);
static neurolora_combiner_t g_combiner;
static volatile bool g_rx_done = false;

static void IRAM_ATTR on_dio1_rx_done(void) {
    g_rx_done = true;
}

/* Transmit a 16-byte payload with optional R repeats for multi-frame neural soft combining */
void neurolora_tx_packet(const uint8_t payload[NEUROLORA_PAYLOAD_BYTES], uint8_t repeats = 1) {
    uint8_t tx_frame[NEUROLORA_FRAME_BYTES];
    neurolora_encode(payload, tx_frame);

    for (uint8_t r = 0; r < repeats; r++) {
        radio.transmit(tx_frame, NEUROLORA_FRAME_BYTES);
        if (r + 1 < repeats) delay(40);
    }
    radio.startReceive();
}

void setup() {
    Serial.begin(115200);
    SPI.begin(LORA_SCK, LORA_MISO, LORA_MOSI, LORA_NSS);

    /* Configure stock SX1262: 868 MHz, BW 125 kHz, SF7, CR 4/5, SyncWord 0x12, Preamble 8 */
    int state = radio.begin(868.0, 125.0, 7, 5, 0x12, 14, 8, 1.8);
    if (state != RADIOLIB_ERR_NONE) {
        Serial.printf("SX1262 init failed: %d\n", state);
        while (true) delay(1000);
    }
    radio.setDio2AsRfSwitch(true);
    radio.setRxBoostedGainMode(true);
    radio.explicitHeader();
    radio.setCRC(false); /* CRITICAL: disable hardware CRC so NeuroLoRa receives damaged frames! */

    neurolora_combiner_init(&g_combiner);
    radio.setPacketReceivedAction(on_dio1_rx_done);
    radio.startReceive();
    Serial.println("esp32-neurolora RX armed (Zero-SPI MODE=0)");
}

void loop() {
    if (!g_rx_done) return;
    g_rx_done = false;

    uint8_t rx_frame[NEUROLORA_FRAME_BYTES];
    size_t len = radio.getPacketLength();
    if (len == NEUROLORA_FRAME_BYTES && radio.readData(rx_frame, NEUROLORA_FRAME_BYTES) == RADIOLIB_ERR_NONE) {
        float snr_db = radio.getSNR();
        uint8_t payload[NEUROLORA_PAYLOAD_BYTES];
        uint8_t copies_used = 0;

        uint32_t t0 = micros();
        neurolora_status_t st = neurolora_combiner_push(&g_combiner, rx_frame, snr_db, payload, &copies_used);
        uint32_t dt_us = micros() - t0;

        if (st != NEUROLORA_FAIL) {
            Serial.printf("[OK] status=%d copies=%u snr=%.2f dB decode=%lu us payload=",
                          (int)st, copies_used, snr_db, (unsigned long)dt_us);
            for (int i = 0; i < NEUROLORA_PAYLOAD_BYTES; i++) Serial.printf("%02X", payload[i]);
            Serial.println();
        }
    }
    radio.startReceive();
}
