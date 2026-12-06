#include "neurolora.h"
#include "real_rf_vectors.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    return (double)clock() * 1000.0 / (double)CLOCKS_PER_SEC;
}

int main(void) {
    printf("=== esp32-neurolora C99 Self-Test & Real USRP->SX1262 RF Verification ===\n\n");

    /* 1. Encode / Decode round-trip + burst bit-flip test */
    uint8_t msg[16] = {'E','S','P','3','2','-','N','e','u','r','o','L','o','R','a','!'};
    uint8_t frame[38], corrupted[38], out[16];
    neurolora_encode(msg, frame);

    neurolora_status_t st = neurolora_decode(frame, 5.0f, out);
    if (st != NEUROLORA_OK_HARD || memcmp(out, msg, 16) != 0) {
        fprintf(stderr, "FAIL: clean round-trip failed (st=%d)\n", st);
        return 1;
    }

    /* Flip 12 bits -> must decode cleanly on Pass-1 Hard Viterbi */
    memcpy(corrupted, frame, 38);
    for (int i = 0; i < 12; i++) corrupted[(i * 3) % 38] ^= (uint8_t)(1u << (i & 7));
    st = neurolora_decode(corrupted, -8.0f, out);
    if (st != NEUROLORA_OK_HARD || memcmp(out, msg, 16) != 0) {
        fprintf(stderr, "FAIL: 12-bit error correction failed (st=%d)\n", st);
        return 1;
    }
    printf("[PASS] Encode/Decode round-trip + 12-bit error correction\n");

    /* 2. Real USRP B200mini -> Heltec SX1262 held-out single-frame Hard-Viterbi failures (26 frames) */
    int s_ok = 0, s_fp = 0;
    double t0 = now_ms();
    for (int i = 0; i < NUM_RF_SINGLE_VECS; i++) {
        const rf_single_vec_t *v = &RF_SINGLE_VECS[i];
        neurolora_status_t r = neurolora_decode(v->rx, v->snr_db, out);
        if (r != NEUROLORA_FAIL) {
            if (memcmp(out, v->gt, 16) == 0) {
                s_ok++;
            } else {
                s_fp++;
                fprintf(stderr, "FALSE POSITIVE on single vec %d!\n", i);
            }
        }
    }
    double dt_single = now_ms() - t0;
    printf("[PASS] Real RF Single-Frame Rescue (26 unseen Hard-Viterbi fails): %d/%d (%.1f%%), FP=%d (%.2f ms/pkt host C)\n",
           s_ok, NUM_RF_SINGLE_VECS, 100.0 * s_ok / NUM_RF_SINGLE_VECS, s_fp, dt_single / NUM_RF_SINGLE_VECS);

    if (s_ok < 14 || s_fp != 0) {
        fprintf(stderr, "FAIL: unexpected single-frame rescue count (%d) or FP (%d)\n", s_ok, s_fp);
        return 1;
    }

    /* 3. Real USRP B200mini -> Heltec SX1262 multi-frame blind Hamming combiner (every copy failed Hard Viterbi!) */
    neurolora_combiner_t comb;
    neurolora_combiner_init(&comb);
    int m_ok = 0, m_fp = 0;
    double t1 = now_ms();
    for (int i = 0; i < NUM_RF_MULTI_VECS; i++) {
        const rf_multi_vec_t *v = &RF_MULTI_VECS[i];
        int rescued = 0;
        for (uint8_t c = 0; c < v->count; c++) {
            uint8_t used = 0;
            neurolora_status_t r = neurolora_combiner_push(&comb, v->rx[c], v->snrs[c], out, &used);
            if (r != NEUROLORA_FAIL) {
                if (memcmp(out, v->gt, 16) == 0) {
                    rescued = 1;
                    break;
                } else {
                    m_fp++;
                }
            }
        }
        if (rescued) m_ok++;
    }
    double dt_multi = now_ms() - t1;
    printf("[PASS] Real RF Blind Multi-Frame Stitching (%d groups where ALL copies failed alone): %d/%d (%.1f%%), FP=%d (%.2f ms total)\n",
           NUM_RF_MULTI_VECS, m_ok, NUM_RF_MULTI_VECS, 100.0 * m_ok / NUM_RF_MULTI_VECS, m_fp, dt_multi);

    if (m_ok < NUM_RF_MULTI_VECS - 1 || m_fp != 0) {
        fprintf(stderr, "FAIL: unexpected multi-frame rescue count (%d) or FP (%d)\n", m_ok, m_fp);
        return 1;
    }

    /* 4. Micro-benchmark pure int8 1D-CNN inference + Pass-1 Hard Viterbi */
    float probs[300];
    double t2 = now_ms();
    for (int i = 0; i < 500; i++) {
        neurolora_predict_bit_errors(RF_SINGLE_VECS[0].rx, RF_SINGLE_VECS[0].snr_db, probs);
    }
    double nn_us = (now_ms() - t2) * 1000.0 / 500.0;

    double t3 = now_ms();
    for (int i = 0; i < 2000; i++) {
        neurolora_decode(frame, 5.0f, out);
    }
    double hard_us = (now_ms() - t3) * 1000.0 / 2000.0;

    printf("[BENCH] Host C99 (-O3): Pass-1 Hard Viterbi = %.1f us/pkt | 3.43 KB int8 1D-CNN = %.1f us/pkt\n",
           hard_us, nn_us);
    printf("\nALL TESTS PASSED (0 false positives)!\n");
    return 0;
}
