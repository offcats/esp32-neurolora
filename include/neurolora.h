/**
 * @file neurolora.h
 * @brief esp32-neurolora — 3.4 KB int8 Neural FEC & Blind Multi-Frame Soft Combiner
 *        for stock Semtech SX1262 / SX1276 LoRa transceivers on ESP32-S3 (no SDR!).
 *
 * Radio configuration required on BOTH TX and RX (stock SX1262 / SX1276):
 *   - SF7, BW 125 kHz, CR 4/5, Explicit Header, Preamble 8, Hardware CRC OFF
 *   - RX mode: Zero-SPI during active reception (DIO1 triggered ONLY on RX_DONE)
 *   - Frame size on air: 38 bytes (carries 16-byte user payload + CRC-16 + Rate-1/2 K=7 FEC)
 *
 * Zero dynamic allocation (no malloc). Thread-safe and re-entrant.
 */
#ifndef NEUROLORA_H
#define NEUROLORA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NEUROLORA_PAYLOAD_BYTES  16u
#define NEUROLORA_FRAME_BYTES    38u
#define NEUROLORA_CODED_BITS     300u
#define NEUROLORA_MAX_SLOTS      8u
#define NEUROLORA_MAX_REPEATS    4u
#define NEUROLORA_HAMMING_THRESH 108u

typedef enum {
    NEUROLORA_FAIL           = 0,  /**< Unrecoverable frame (CRC-16 failed). */
    NEUROLORA_OK_HARD        = 1,  /**< Decoded by Pass-1 Hard Viterbi (0 ms NN overhead). */
    NEUROLORA_OK_NN_SINGLE   = 2,  /**< Rescued by 3.4 KB int8 Micro-NN Soft-Viterbi (single frame). */
    NEUROLORA_OK_NN_MULTI    = 3,  /**< Rescued by multi-frame Bayesian int8 Neural Soft-Combining. */
    NEUROLORA_OK_CHASE_MULTI = 4   /**< Rescued by multi-frame Chase combining fallback. */
} neurolora_status_t;

typedef struct {
    uint8_t  frames[NEUROLORA_MAX_REPEATS][NEUROLORA_FRAME_BYTES];
    float    snrs_db[NEUROLORA_MAX_REPEATS];
    uint8_t  count;
    uint8_t  active;
} neurolora_slot_t;

typedef struct {
    neurolora_slot_t slots[NEUROLORA_MAX_SLOTS];
    uint8_t          next_evict;
    uint16_t         hamming_thresh;
} neurolora_combiner_t;

/**
 * @brief Encode a 16-byte user payload into a 38-byte NeuroLoRa frame ready for SX1262/SX1276 TX.
 *        (Appends CRC-16-CCITT, Rate-1/2 K=7 convolutional code, prime-stride=19 bit interleaver.)
 */
void neurolora_encode(const uint8_t payload[NEUROLORA_PAYLOAD_BYTES],
                      uint8_t tx_frame[NEUROLORA_FRAME_BYTES]);

/**
 * @brief Decode a single 38-byte RX FIFO frame from SX1262/SX1276.
 *        Fast-paths clean packets through Pass-1 Hard Viterbi; invokes the 3.43 KB int8
 *        1D-CNN + iterative Soft-Weighted Viterbi only when Pass-1 CRC-16 fails.
 *
 * @param rx_frame    38 bytes read from SX1262 RX FIFO (with hardware CRC disabled).
 * @param snr_db      Packet SNR in dB from SX1262 GetPacketStatus().
 * @param out_payload 16-byte decoded payload (valid only if return != NEUROLORA_FAIL).
 */
neurolora_status_t neurolora_decode(const uint8_t rx_frame[NEUROLORA_FRAME_BYTES],
                                    float snr_db,
                                    uint8_t out_payload[NEUROLORA_PAYLOAD_BYTES]);

/**
 * @brief Combine R >= 1 noisy 38-byte copies of the same packet using Bayesian int8
 *        Micro-NN LLR fusion (+ SX1262 7-nibble peer-block reliability for R >= 3).
 */
neurolora_status_t neurolora_decode_multiframe(const uint8_t frames[][NEUROLORA_FRAME_BYTES],
                                               const float *snrs_db,
                                               size_t num_copies,
                                               uint8_t out_payload[NEUROLORA_PAYLOAD_BYTES]);

/**
 * @brief Initialize a blind multi-frame repeat combiner (zero sequence-ID bytes needed!).
 */
void neurolora_combiner_init(neurolora_combiner_t *ctx);

/**
 * @brief Feed an incoming 38-byte RX FIFO frame into the blind Hamming-distance combiner.
 *        - If the frame decodes standalone (Hard Viterbi or single-frame int8 NN), returns immediately.
 *        - Otherwise clusters it with prior failed repeats (Hamming distance < 108/304 bits)
 *          and runs Bayesian int8 Neural Soft-Combining across all collected copies!
 *
 * @param out_copies_used Optional (may be NULL): receives number of copies combined (1..4).
 */
neurolora_status_t neurolora_combiner_push(neurolora_combiner_t *ctx,
                                           const uint8_t rx_frame[NEUROLORA_FRAME_BYTES],
                                           float snr_db,
                                           uint8_t out_payload[NEUROLORA_PAYLOAD_BYTES],
                                           uint8_t *out_copies_used);

/**
 * @brief Compute bit-level Hamming distance between two 38-byte frames (0..304).
 */
uint16_t neurolora_hamming_distance(const uint8_t a[NEUROLORA_FRAME_BYTES],
                                    const uint8_t b[NEUROLORA_FRAME_BYTES]);

/**
 * @brief CRC-16-CCITT (poly 0x1021, init 0xFFFF).
 */
uint16_t neurolora_crc16(const uint8_t *data, size_t len);

/**
 * @brief Diagnostic helper: run the 3.43 KB int8 Micro-NN and return calibrated per-bit
 *        error probabilities [0.0..1.0] in physical FIFO bit order (0..299).
 */
void neurolora_predict_bit_errors(const uint8_t rx_frame[NEUROLORA_FRAME_BYTES],
                                  float snr_db,
                                  float out_bit_err_prob[NEUROLORA_CODED_BITS]);

#ifdef __cplusplus
}
#endif

#endif /* NEUROLORA_H */
