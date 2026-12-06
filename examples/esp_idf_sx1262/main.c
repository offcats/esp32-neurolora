/*
 * esp32-neurolora — Minimal ESP-IDF C99 Component Example (Zero malloc!)
 *
 * Add this repository under your ESP-IDF project's `components/esp32-neurolora` folder,
 * then call neurolora_encode() on TX and neurolora_combiner_push() in your SX1262 RX_DONE handler.
 */
#include <stdio.h>
#include <string.h>
#include "neurolora.h"

void app_main(void) {
    neurolora_combiner_t combiner;
    neurolora_combiner_init(&combiner);

    /* TX side: 16-byte user payload -> 38-byte NeuroLoRa frame (send via SX1262 CR 4/5, CRC OFF) */
    const uint8_t tx_payload[NEUROLORA_PAYLOAD_BYTES] = "Hello NeuroLoRa";
    uint8_t air_frame[NEUROLORA_FRAME_BYTES];
    neurolora_encode(tx_payload, air_frame);

    /* Simulate a burst-corrupted RX frame from SX1262 FIFO */
    uint8_t rx_frame[NEUROLORA_FRAME_BYTES];
    memcpy(rx_frame, air_frame, NEUROLORA_FRAME_BYTES);
    rx_frame[4] ^= 0x35;
    rx_frame[5] ^= 0xA2;
    rx_frame[6] ^= 0x19;

    /* RX side: fast Hard Viterbi -> 3.43 KB int8 Micro-NN rescue -> blind multi-frame combining */
    uint8_t decoded[NEUROLORA_PAYLOAD_BYTES];
    uint8_t copies = 0;
    neurolora_status_t st = neurolora_combiner_push(&combiner, rx_frame, -9.2f, decoded, &copies);
    if (st != NEUROLORA_FAIL) {
        printf("Decoded (%d, copies=%u): %.16s\n", (int)st, copies, (const char *)decoded);
    }
}
