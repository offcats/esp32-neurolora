/**
 * @file neurolora.c
 * @brief Zero-malloc C99 implementation of esp32-neurolora:
 *        - CRC-16-CCITT + Rate-1/2 K=7 convolutional codec + stride-19 bit interleaver
 *        - Viterbi-free algebraic K=7 syndrome density (G2*y1 ^ G1*y2 == 0)
 *        - 3.43 KB int8 4-layer 1D-CNN aligned to SX1262 CR 4/5 7-nibble hardware blocks
 *        - Single-frame iterative Neural Soft-Viterbi rescue
 *        - Multi-frame Bayesian int8 Neural Soft-Combining + blind Hamming repeat clusterer
 */
#include "neurolora.h"
#include "neurolora_weights.h"

#include <math.h>
#include <string.h>

#define NL_SEQ_LEN  76
#define NL_MAX_CH   16
#define NL_STATES   64
#define NL_STEPS    150
#define NL_LOG2F    0.69314718056f

/* Exact K=7 convolutional code taps: G1 = 0o171 (0,3,4,5,6), G2 = 0o133 (0,1,3,4,6) */
static const uint8_t G1_TAPS[5] = {0, 3, 4, 5, 6};
static const uint8_t G2_TAPS[5] = {0, 1, 3, 4, 6};

static inline uint8_t parity7(uint8_t x) {
    x ^= (uint8_t)(x >> 4);
    x ^= (uint8_t)(x >> 2);
    x ^= (uint8_t)(x >> 1);
    return (uint8_t)(x & 1u);
}

static inline uint8_t get_bit38(const uint8_t buf[38], int idx) {
    return (uint8_t)((buf[idx >> 3] >> (7 - (idx & 7))) & 1u);
}

static inline void set_bit38(uint8_t buf[38], int idx) {
    buf[idx >> 3] |= (uint8_t)(1u << (7 - (idx & 7)));
}

static inline int txnib_to_phys(int tx_nib, int bit_j) {
    int byte_i = tx_nib >> 1;
    int is_hi  = tx_nib & 1;
    /* SX1262 transmits low nibble first (bits 4..7), high nibble second (bits 0..3) */
    return byte_i * 8 + (is_hi ? 0 : 4) + bit_j;
}

uint16_t neurolora_crc16(const uint8_t *data, size_t len) {
    uint16_t crc = 0xFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint16_t)((uint16_t)data[i] << 8);
        for (int b = 0; b < 8; b++) {
            if (crc & 0x8000u) {
                crc = (uint16_t)((crc << 1) ^ 0x1021u);
            } else {
                crc = (uint16_t)(crc << 1);
            }
        }
    }
    return crc;
}

uint16_t neurolora_hamming_distance(const uint8_t a[NEUROLORA_FRAME_BYTES],
                                    const uint8_t b[NEUROLORA_FRAME_BYTES]) {
    uint16_t dist = 0;
    for (size_t i = 0; i < NEUROLORA_FRAME_BYTES; i++) {
        uint8_t x = (uint8_t)(a[i] ^ b[i]);
        while (x) {
            x &= (uint8_t)(x - 1u);
            dist++;
        }
    }
    return dist;
}

static void conv_k7_encode_18(const uint8_t data18[18], uint8_t out38[38]) {
    memset(out38, 0, 38);
    uint8_t st = 0;
    for (int t = 0; t < NL_STEPS; t++) {
        uint8_t inp = (t < 144) ? (uint8_t)((data18[t >> 3] >> (7 - (t & 7))) & 1u) : 0u;
        uint8_t reg = (uint8_t)(((st << 1) | inp) & 0x7Fu);
        uint8_t b0  = parity7((uint8_t)(reg & 0171u));
        uint8_t b1  = parity7((uint8_t)(reg & 0133u));
        st = (uint8_t)(reg & 0x3Fu);

        int c0 = 2 * t;
        int c1 = c0 + 1;
        if (b0) set_bit38(out38, (c0 * 19) % 300);
        if (b1) set_bit38(out38, (c1 * 19) % 300);
    }
}

void neurolora_encode(const uint8_t payload[NEUROLORA_PAYLOAD_BYTES],
                      uint8_t tx_frame[NEUROLORA_FRAME_BYTES]) {
    uint8_t buf18[18];
    memcpy(buf18, payload, 16);
    uint16_t crc = neurolora_crc16(payload, 16);
    buf18[16] = (uint8_t)(crc >> 8);
    buf18[17] = (uint8_t)(crc & 0xFFu);
    conv_k7_encode_18(buf18, tx_frame);
}

static int check_crc18(const uint8_t dec18[18]) {
    uint16_t rx_crc = (uint16_t)(((uint16_t)dec18[16] << 8) | dec18[17]);
    return neurolora_crc16(dec18, 16) == rx_crc;
}

/* Soft-Weighted Rate-1/2 K=7 Terminated Viterbi Decoder (zero malloc, ~10 KB stack). */
static void viterbi_k7_decode(const uint8_t rx_frame[38],
                              const float *bit_weights,
                              uint8_t out18[18]) {
    uint8_t deint[300];
    int32_t w_deint[300];

    for (int c = 0; c < 300; c++) {
        int ph = (c * 19) % 300;
        deint[c] = get_bit38(rx_frame, ph);
        if (bit_weights != NULL) {
            int32_t wq = (int32_t)lrintf(bit_weights[ph] * 1000.0f);
            if (wq < 1) wq = 1;
            w_deint[c] = wq;
        } else {
            w_deint[c] = 1000;
        }
    }

    const int32_t INF = 0x3FFFFFFF;
    int32_t pm_buf[2][NL_STATES];
    uint8_t tb[NL_STEPS][NL_STATES];

    for (int s = 0; s < NL_STATES; s++) pm_buf[0][s] = INF;
    pm_buf[0][0] = 0;

    int cur = 0;
    for (int t = 0; t < NL_STEPS; t++) {
        int nxt = cur ^ 1;
        uint8_t r0 = deint[2 * t];
        uint8_t r1 = deint[2 * t + 1];
        int32_t w0 = w_deint[2 * t];
        int32_t w1 = w_deint[2 * t + 1];

        for (int s = 0; s < NL_STATES; s++) pm_buf[nxt][s] = INF;

        int max_inp = (t < 144) ? 2 : 1;
        for (int s = 0; s < NL_STATES; s++) {
            int32_t base_m = pm_buf[cur][s];
            if (base_m >= INF) continue;
            for (int inp = 0; inp < max_inp; inp++) {
                uint8_t reg = (uint8_t)(((s << 1) | inp) & 0x7Fu);
                uint8_t o0  = parity7((uint8_t)(reg & 0171u));
                uint8_t o1  = parity7((uint8_t)(reg & 0133u));
                uint8_t ns  = (uint8_t)(reg & 0x3Fu);
                int32_t m   = base_m + ((r0 != o0) ? w0 : 0) + ((r1 != o1) ? w1 : 0);
                if (m < pm_buf[nxt][ns]) {
                    pm_buf[nxt][ns] = m;
                    tb[t][ns] = (uint8_t)((inp << 7) | s);
                }
            }
        }
        cur = nxt;
    }

    uint8_t bits[NL_STEPS];
    uint8_t st = 0;
    for (int t = NL_STEPS - 1; t >= 0; t--) {
        uint8_t v = tb[t][st];
        bits[t] = (uint8_t)((v >> 7) & 1u);
        st = (uint8_t)(v & 0x3Fu);
    }

    for (int i = 0; i < 18; i++) {
        uint8_t val = 0;
        for (int j = 0; j < 8; j++) {
            val = (uint8_t)((val << 1) | bits[i * 8 + j]);
        }
        out18[i] = val;
    }
}

/* -------------------- Feature Extraction & 3.43 KB int8 1D-CNN -------------------- */

static void compute_syndrome_density(const uint8_t rx_frame[38], float syn_phys[304]) {
    uint8_t y1[150], y2[150], syn[150];
    for (int t = 0; t < 150; t++) {
        y1[t] = get_bit38(rx_frame, ((2 * t) * 19) % 300);
        y2[t] = get_bit38(rx_frame, ((2 * t + 1) * 19) % 300);
    }
    for (int t = 0; t < 150; t++) {
        uint8_t v = 0;
        for (int i = 0; i < 5; i++) {
            int k = G2_TAPS[i];
            if (t >= k) v ^= y1[t - k];
        }
        for (int i = 0; i < 5; i++) {
            int k = G1_TAPS[i];
            if (t >= k) v ^= y2[t - k];
        }
        syn[t] = v;
    }

    uint8_t hit_c[300], deg_c[300];
    memset(hit_c, 0, sizeof(hit_c));
    memset(deg_c, 0, sizeof(deg_c));

    for (int t = 0; t < 150; t++) {
        uint8_t sv = syn[t];
        for (int i = 0; i < 5; i++) {
            int k = G2_TAPS[i];
            if (t >= k) {
                int ci = 2 * (t - k);
                hit_c[ci] += sv;
                deg_c[ci]++;
            }
        }
        for (int i = 0; i < 5; i++) {
            int k = G1_TAPS[i];
            if (t >= k) {
                int ci = 2 * (t - k) + 1;
                hit_c[ci] += sv;
                deg_c[ci]++;
            }
        }
    }

    memset(syn_phys, 0, 304 * sizeof(float));
    for (int c = 0; c < 300; c++) {
        int ph = (c * 19) % 300;
        syn_phys[ph] = deg_c[c] ? ((float)hit_c[c] / (float)deg_c[c]) : 0.0f;
    }
}

static void extract_features(const uint8_t rx_frame[38],
                             float snr_db,
                             const uint8_t reenc_frame[38],
                             float feats[NL_SEQ_LEN * L1_CIN]) {
    float syn_phys[304];
    compute_syndrome_density(rx_frame, syn_phys);

    float snr_norm = (snr_db + 12.0f) / 12.0f;
    if (snr_norm < 0.0f) snr_norm = 0.0f;
    if (snr_norm > 1.0f) snr_norm = 1.0f;

    float blk_syn[11], blk_mism[11];
    for (int blk = 0; blk < 11; blk++) {
        int b0 = blk * 7;
        int b1 = (b0 + 7 < NL_SEQ_LEN) ? (b0 + 7) : NL_SEQ_LEN;
        float ss = 0.0f, ms = 0.0f;
        int cnt = (b1 - b0) * 4;
        for (int t = b0; t < b1; t++) {
            for (int j = 0; j < 4; j++) {
                int ph = txnib_to_phys(t, j);
                ss += syn_phys[ph];
                if (get_bit38(rx_frame, ph) != get_bit38(reenc_frame, ph)) ms += 1.0f;
            }
        }
        blk_syn[blk]  = ss / (float)cnt;
        blk_mism[blk] = ms / (float)cnt;
    }

    for (int t = 0; t < NL_SEQ_LEN; t++) {
        float *row = feats + t * L1_CIN;
        int hi_cnt = 0;
        for (int j = 0; j < 4; j++) {
            int ph = txnib_to_phys(t, j);
            float sv = syn_phys[ph];
            if (sv > 0.5f) hi_cnt++;
            row[j]     = sv;
            row[4 + j] = (get_bit38(rx_frame, ph) != get_bit38(reenc_frame, ph)) ? 1.0f : 0.0f;
        }
        int blk = t / 7;
        row[8]  = blk_syn[blk];
        row[9]  = blk_mism[blk];
        row[10] = (float)hi_cnt * 0.25f;
        row[11] = snr_norm;
    }
}

static inline int8_t quant_s8(float v, float inv_scale) {
    int32_t q = (int32_t)lrintf(v * inv_scale);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return (int8_t)q;
}

static void conv1d_s8_layer(const int8_t *in, int c_in,
                            const int8_t *w, const int32_t *b,
                            int c_out, int k, int dil,
                            float out_scale, int apply_relu,
                            float *out_f) {
    const int pad = ((k - 1) * dil) / 2;
    for (int t = 0; t < NL_SEQ_LEN; t++) {
        for (int co = 0; co < c_out; co++) {
            int32_t acc = b[co];
            const int8_t *w_row = w + co * (c_in * k);
            for (int j = 0; j < k; j++) {
                int ti = t + j * dil - pad;
                if (ti < 0 || ti >= NL_SEQ_LEN) continue;
                const int8_t *x_t = in + ti * c_in;
                const int8_t *w_j = w_row + j * c_in;
                for (int ci = 0; ci < c_in; ci++) {
                    acc += (int32_t)x_t[ci] * (int32_t)w_j[ci];
                }
            }
            if (apply_relu && acc < 0) acc = 0;
            out_f[t * c_out + co] = (float)acc * out_scale;
        }
    }
}

static void run_micro_nn_s8(const float feats[NL_SEQ_LEN * L1_CIN],
                            float p_nib[NL_SEQ_LEN],
                            float p_phys[300]) {
    int8_t buf_a[NL_SEQ_LEN * NL_MAX_CH];
    int8_t buf_b[NL_SEQ_LEN * NL_MAX_CH];
    float  tmp_f[NL_SEQ_LEN * NL_MAX_CH];
    float  logits[NL_SEQ_LEN * L4_COUT];

    const float inv_s1 = 1.0f / L1_SCALE_IN;
    for (int i = 0; i < NL_SEQ_LEN * L1_CIN; i++) {
        buf_a[i] = quant_s8(feats[i], inv_s1);
    }

    conv1d_s8_layer(buf_a, L1_CIN, L1_W, L1_B, L1_COUT, L1_K, L1_DIL, L1_SCALE_IN * L1_SCALE_W, 1, tmp_f);
    for (int i = 0; i < NL_SEQ_LEN * L2_CIN; i++) buf_b[i] = quant_s8(tmp_f[i], 1.0f / L2_SCALE_IN);

    conv1d_s8_layer(buf_b, L2_CIN, L2_W, L2_B, L2_COUT, L2_K, L2_DIL, L2_SCALE_IN * L2_SCALE_W, 1, tmp_f);
    for (int i = 0; i < NL_SEQ_LEN * L3_CIN; i++) buf_a[i] = quant_s8(tmp_f[i], 1.0f / L3_SCALE_IN);

    conv1d_s8_layer(buf_a, L3_CIN, L3_W, L3_B, L3_COUT, L3_K, L3_DIL, L3_SCALE_IN * L3_SCALE_W, 1, tmp_f);
    for (int i = 0; i < NL_SEQ_LEN * L4_CIN; i++) buf_b[i] = quant_s8(tmp_f[i], 1.0f / L4_SCALE_IN);

    conv1d_s8_layer(buf_b, L4_CIN, L4_W, L4_B, L4_COUT, L4_K, L4_DIL, L4_SCALE_IN * L4_SCALE_W, 0, logits);

    for (int t = 0; t < NL_SEQ_LEN; t++) {
        float sum_n = 0.0f;
        for (int j = 0; j < 4; j++) {
            float z = logits[t * 4 + j] - NL_LOG2F;
            if (z > 20.0f) z = 20.0f;
            if (z < -20.0f) z = -20.0f;
            float p = 1.0f / (1.0f + expf(-z));
            sum_n += p;
            int ph = txnib_to_phys(t, j);
            if (ph < 300) p_phys[ph] = p;
        }
        p_nib[t] = sum_n * 0.25f;
    }
}

void neurolora_predict_bit_errors(const uint8_t rx_frame[NEUROLORA_FRAME_BYTES],
                                  float snr_db,
                                  float out_bit_err_prob[NEUROLORA_CODED_BITS]) {
    uint8_t dec1[18], reenc[38];
    float feats[NL_SEQ_LEN * L1_CIN];
    float p_nib[NL_SEQ_LEN];
    viterbi_k7_decode(rx_frame, NULL, dec1);
    conv_k7_encode_18(dec1, reenc);
    extract_features(rx_frame, snr_db, reenc, feats);
    run_micro_nn_s8(feats, p_nib, out_bit_err_prob);
}

/* Simple insertion sort of index array by scores (descending if desc != 0, else ascending). */
static void argsort_f(const float *scores, int n, int desc, int *order) {
    for (int i = 0; i < n; i++) order[i] = i;
    for (int i = 1; i < n; i++) {
        int key = order[i];
        float ks = scores[key];
        int j = i - 1;
        while (j >= 0 && (desc ? (scores[order[j]] < ks) : (scores[order[j]] > ks))) {
            order[j + 1] = order[j];
            j--;
        }
        order[j + 1] = key;
    }
}

/* -------------------- Single-Frame Iterative Neural Soft-Viterbi -------------------- */

neurolora_status_t neurolora_decode(const uint8_t rx_frame[NEUROLORA_FRAME_BYTES],
                                    float snr_db,
                                    uint8_t out_payload[NEUROLORA_PAYLOAD_BYTES]) {
    uint8_t dec1[18], dec[18], best_dec[18], reenc[38];
    viterbi_k7_decode(rx_frame, NULL, dec1);
    if (check_crc18(dec1)) {
        memcpy(out_payload, dec1, 16);
        return NEUROLORA_OK_HARD;
    }

    conv_k7_encode_18(dec1, reenc);
    float feats[NL_SEQ_LEN * L1_CIN];
    float p_nib[NL_SEQ_LEN], p_phys[300], w[300];
    int order_nib[NL_SEQ_LEN], order_bit[300];

    static const float sharps[2]   = {1.0f, 2.0f};
    static const int k_nibs[8]     = {8, 12, 16, 20, 24, 28, 34, 40};
    static const int k_bits_arr[5] = {24, 40, 56, 72, 96};

    for (int it = 0; it < 2; it++) {
        extract_features(rx_frame, snr_db, reenc, feats);
        run_micro_nn_s8(feats, p_nib, p_phys);

        /* 1) Calibrated Soft-LLR weights */
        for (int si = 0; si < 2; si++) {
            float sh = sharps[si];
            for (int i = 0; i < 300; i++) {
                float p = p_phys[i];
                if (p < 0.005f) p = 0.005f;
                if (p > 0.495f) p = 0.495f;
                float val = powf(logf((1.0f - p) / p) / 5.3f, sh);
                if (val < 0.01f) val = 0.01f;
                if (val > 1.5f)  val = 1.5f;
                w[i] = val;
            }
            viterbi_k7_decode(rx_frame, w, dec);
            if (check_crc18(dec)) {
                memcpy(out_payload, dec, 16);
                return NEUROLORA_OK_NN_SINGLE;
            }
        }

        /* 2) Progressive CNN-ranked nibble erasure */
        argsort_f(p_nib, NL_SEQ_LEN, 1, order_nib);
        memcpy(best_dec, dec1, 18);
        for (int ki = 0; ki < 8; ki++) {
            int k_er = k_nibs[ki];
            for (int i = 0; i < 300; i++) w[i] = 1.0f;
            for (int idx = 0; idx < k_er; idx++) {
                int tn = order_nib[idx];
                for (int j = 0; j < 4; j++) {
                    int ph = txnib_to_phys(tn, j);
                    if (ph < 300) w[ph] = 0.02f;
                }
            }
            viterbi_k7_decode(rx_frame, w, dec);
            if (k_er == 16) memcpy(best_dec, dec, 18);
            if (check_crc18(dec)) {
                memcpy(out_payload, dec, 16);
                return NEUROLORA_OK_NN_SINGLE;
            }
        }

        /* 3) Progressive CNN-ranked bit erasure */
        argsort_f(p_phys, 300, 1, order_bit);
        for (int ki = 0; ki < 5; ki++) {
            int k_er = k_bits_arr[ki];
            for (int i = 0; i < 300; i++) w[i] = 1.0f;
            for (int idx = 0; idx < k_er; idx++) w[order_bit[idx]] = 0.02f;
            viterbi_k7_decode(rx_frame, w, dec);
            if (check_crc18(dec)) {
                memcpy(out_payload, dec, 16);
                return NEUROLORA_OK_NN_SINGLE;
            }
        }

        conv_k7_encode_18(best_dec, reenc);
    }

    return NEUROLORA_FAIL;
}

/* -------------------- Multi-Frame Bayesian int8 Neural Soft Combining -------------------- */

static int decode_from_llr(const float llr[300], uint8_t out_payload[16]) {
    uint8_t comb[38];
    uint8_t dec[18];
    float abs_llr[300], w[300], base_w[300];
    int order[300];

    memset(comb, 0, sizeof(comb));
    float mx = 0.0f;
    for (int i = 0; i < 300; i++) {
        if (llr[i] < 0.0f) set_bit38(comb, i);
        float a = fabsf(llr[i]);
        abs_llr[i] = a;
        if (a > mx) mx = a;
    }

    static const float sharps[2] = {1.0f, 1.8f};
    for (int si = 0; si < 2; si++) {
        for (int i = 0; i < 300; i++) {
            float v = (mx > 1e-6f) ? powf(abs_llr[i] / mx, sharps[si]) : 1.0f;
            if (v < 0.01f) v = 0.01f;
            if (v > 1.5f)  v = 1.5f;
            w[i] = v;
            if (si == 0) base_w[i] = v;
        }
        viterbi_k7_decode(comb, w, dec);
        if (check_crc18(dec)) {
            memcpy(out_payload, dec, 16);
            return 1;
        }
    }

    /* Progressive erasure of lowest-|LLR| bits (disagreements / doubly-jammed regions) */
    argsort_f(abs_llr, 300, 0, order);
    static const int k_ers[5] = {24, 48, 72, 96, 120};
    for (int ki = 0; ki < 5; ki++) {
        memcpy(w, base_w, sizeof(w));
        for (int idx = 0; idx < k_ers[ki]; idx++) w[order[idx]] = 0.01f;
        viterbi_k7_decode(comb, w, dec);
        if (check_crc18(dec)) {
            memcpy(out_payload, dec, 16);
            return 1;
        }
    }
    return 0;
}

neurolora_status_t neurolora_decode_multiframe(const uint8_t frames[][NEUROLORA_FRAME_BYTES],
                                               const float *snrs_db,
                                               size_t num_copies,
                                               uint8_t out_payload[NEUROLORA_PAYLOAD_BYTES]) {
    if (num_copies == 0) return NEUROLORA_FAIL;
    if (num_copies > NEUROLORA_MAX_REPEATS) num_copies = NEUROLORA_MAX_REPEATS;

    uint8_t decs[NEUROLORA_MAX_REPEATS][18];
    for (size_t r = 0; r < num_copies; r++) {
        viterbi_k7_decode(frames[r], NULL, decs[r]);
        if (check_crc18(decs[r])) {
            memcpy(out_payload, decs[r], 16);
            return NEUROLORA_OK_HARD;
        }
    }
    if (num_copies == 1) {
        return neurolora_decode(frames[0], snrs_db[0], out_payload);
    }

    /* Run 3.43 KB int8 Micro-NN on each copy */
    float nn_p[NEUROLORA_MAX_REPEATS][300];
    float signs[NEUROLORA_MAX_REPEATS][300];
    float feats[NL_SEQ_LEN * L1_CIN];
    float p_nib[NL_SEQ_LEN];
    uint8_t reenc[38];

    for (size_t r = 0; r < num_copies; r++) {
        conv_k7_encode_18(decs[r], reenc);
        extract_features(frames[r], snrs_db[r], reenc, feats);
        run_micro_nn_s8(feats, p_nib, nn_p[r]);
        for (int i = 0; i < 300; i++) {
            if (nn_p[r][i] < 0.005f) nn_p[r][i] = 0.005f;
            if (nn_p[r][i] > 0.495f) nn_p[r][i] = 0.495f;
            signs[r][i] = get_bit38(frames[r], i) ? -1.0f : 1.0f;
        }
    }

    float llr[300];

    /* For R >= 3: fuse int8 Micro-NN posterior with SX1262 7-nibble peer-block reliability */
    if (num_copies >= 3) {
        uint8_t maj[300];
        for (int i = 0; i < 300; i++) {
            size_t ones = 0;
            for (size_t r = 0; r < num_copies; r++) ones += get_bit38(frames[r], i);
            maj[i] = (ones * 2 >= num_copies) ? 1u : 0u;
        }

        float peer_p[NEUROLORA_MAX_REPEATS][300];
        for (size_t r = 0; r < num_copies; r++) {
            for (int blk = 0; blk < 11; blk++) {
                int b0 = blk * 7;
                int b1 = (b0 + 7 < NL_SEQ_LEN) ? (b0 + 7) : NL_SEQ_LEN;
                int blk_dis = 0, blk_tot = 0;
                for (int t = b0; t < b1; t++) {
                    for (int j = 0; j < 4; j++) {
                        int ph = txnib_to_phys(t, j);
                        if (ph < 300) {
                            blk_tot++;
                            if (get_bit38(frames[r], ph) != maj[ph]) blk_dis++;
                        }
                    }
                }
                float blk_rate = blk_tot ? ((float)blk_dis / (float)blk_tot) : 0.0f;
                for (int t = b0; t < b1; t++) {
                    int nib_dis = 0, nib_tot = 0;
                    for (int j = 0; j < 4; j++) {
                        int ph = txnib_to_phys(t, j);
                        if (ph < 300) {
                            nib_tot++;
                            if (get_bit38(frames[r], ph) != maj[ph]) nib_dis++;
                        }
                    }
                    float nib_rate = nib_tot ? ((float)nib_dis / (float)nib_tot) : 0.0f;
                    float pe = 0.75f * blk_rate * 1.4f + 0.25f * nib_rate + 0.01f;
                    if (pe < 0.01f) pe = 0.01f;
                    if (pe > 0.49f) pe = 0.49f;
                    for (int j = 0; j < 4; j++) {
                        int ph = txnib_to_phys(t, j);
                        if (ph < 300) peer_p[r][ph] = pe;
                    }
                }
            }
        }

        static const float alphas[2] = {0.5f, 0.25f};
        for (int ai = 0; ai < 2; ai++) {
            float a = alphas[ai];
            memset(llr, 0, sizeof(llr));
            for (size_t r = 0; r < num_copies; r++) {
                for (int i = 0; i < 300; i++) {
                    float pj = a * nn_p[r][i] + (1.0f - a) * peer_p[r][i];
                    if (pj < 0.005f) pj = 0.005f;
                    if (pj > 0.495f) pj = 0.495f;
                    llr[i] += signs[r][i] * logf((1.0f - pj) / pj);
                }
            }
            if (decode_from_llr(llr, out_payload)) return NEUROLORA_OK_NN_MULTI;
        }
    }

    /* Bayesian int8 Micro-NN LLR sum (stitches clean halves of burst-jammed R=2 copies!) */
    memset(llr, 0, sizeof(llr));
    for (size_t r = 0; r < num_copies; r++) {
        for (int i = 0; i < 300; i++) {
            llr[i] += signs[r][i] * logf((1.0f - nn_p[r][i]) / nn_p[r][i]);
        }
    }
    if (decode_from_llr(llr, out_payload)) return NEUROLORA_OK_NN_MULTI;

    /* Squared-LLR trust (strongly favors whichever copy the CNN predicts clean) */
    memset(llr, 0, sizeof(llr));
    for (size_t r = 0; r < num_copies; r++) {
        for (int i = 0; i < 300; i++) {
            float mag = logf((1.0f - nn_p[r][i]) / nn_p[r][i]);
            llr[i] += signs[r][i] * (mag * mag);
        }
    }
    if (decode_from_llr(llr, out_payload)) return NEUROLORA_OK_NN_MULTI;

    /* Equal-weight Chase fallback */
    memset(llr, 0, sizeof(llr));
    for (size_t r = 0; r < num_copies; r++) {
        for (int i = 0; i < 300; i++) llr[i] += signs[r][i];
    }
    if (decode_from_llr(llr, out_payload)) return NEUROLORA_OK_CHASE_MULTI;

    /* Final fallback: single-frame int8 NN rescue per copy */
    for (size_t r = 0; r < num_copies; r++) {
        if (neurolora_decode(frames[r], snrs_db[r], out_payload) != NEUROLORA_FAIL) {
            return NEUROLORA_OK_NN_SINGLE;
        }
    }

    return NEUROLORA_FAIL;
}

/* -------------------- Blind Multi-Frame Hamming Ring-Buffer Combiner -------------------- */

void neurolora_combiner_init(neurolora_combiner_t *ctx) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->hamming_thresh = NEUROLORA_HAMMING_THRESH;
}

static int find_matching_slot(const neurolora_combiner_t *ctx, const uint8_t frame[38]) {
    int best_slot = -1;
    uint16_t best_dist = ctx->hamming_thresh;
    for (size_t s = 0; s < NEUROLORA_MAX_SLOTS; s++) {
        if (!ctx->slots[s].active) continue;
        for (uint8_t c = 0; c < ctx->slots[s].count; c++) {
            uint16_t d = neurolora_hamming_distance(frame, ctx->slots[s].frames[c]);
            if (d < best_dist) {
                best_dist = d;
                best_slot = (int)s;
            }
        }
    }
    return best_slot;
}

neurolora_status_t neurolora_combiner_push(neurolora_combiner_t *ctx,
                                           const uint8_t rx_frame[NEUROLORA_FRAME_BYTES],
                                           float snr_db,
                                           uint8_t out_payload[NEUROLORA_PAYLOAD_BYTES],
                                           uint8_t *out_copies_used) {
    if (out_copies_used) *out_copies_used = 1;

    /* 1) Fast path: Pass-1 Hard Viterbi standalone */
    uint8_t dec1[18];
    viterbi_k7_decode(rx_frame, NULL, dec1);
    if (check_crc18(dec1)) {
        int slot_i = find_matching_slot(ctx, rx_frame);
        if (slot_i >= 0) ctx->slots[slot_i].active = 0;
        memcpy(out_payload, dec1, 16);
        return NEUROLORA_OK_HARD;
    }

    /* 2) Single-frame 3.43 KB int8 Micro-NN rescue */
    if (neurolora_decode(rx_frame, snr_db, out_payload) != NEUROLORA_FAIL) {
        int slot_i = find_matching_slot(ctx, rx_frame);
        if (slot_i >= 0) ctx->slots[slot_i].active = 0;
        return NEUROLORA_OK_NN_SINGLE;
    }

    /* 3) Cluster with prior failed repeat by blind Hamming distance (< 108/304 bits) */
    int slot_i = find_matching_slot(ctx, rx_frame);
    if (slot_i < 0) {
        /* Allocate free slot or evict oldest */
        for (size_t s = 0; s < NEUROLORA_MAX_SLOTS; s++) {
            if (!ctx->slots[s].active) {
                slot_i = (int)s;
                break;
            }
        }
        if (slot_i < 0) {
            slot_i = ctx->next_evict;
            ctx->next_evict = (uint8_t)((ctx->next_evict + 1u) % NEUROLORA_MAX_SLOTS);
        }
        ctx->slots[slot_i].active = 1;
        ctx->slots[slot_i].count  = 0;
    }

    neurolora_slot_t *sl = &ctx->slots[slot_i];
    if (sl->count < NEUROLORA_MAX_REPEATS) {
        memcpy(sl->frames[sl->count], rx_frame, NEUROLORA_FRAME_BYTES);
        sl->snrs_db[sl->count] = snr_db;
        sl->count++;
    } else {
        /* Replace lowest-SNR stored copy if new copy has better SNR */
        uint8_t worst = 0;
        for (uint8_t c = 1; c < sl->count; c++) {
            if (sl->snrs_db[c] < sl->snrs_db[worst]) worst = c;
        }
        memcpy(sl->frames[worst], rx_frame, NEUROLORA_FRAME_BYTES);
        sl->snrs_db[worst] = snr_db;
    }

    if (sl->count >= 2) {
        neurolora_status_t st = neurolora_decode_multiframe(sl->frames, sl->snrs_db, sl->count, out_payload);
        if (st != NEUROLORA_FAIL) {
            if (out_copies_used) *out_copies_used = sl->count;
            sl->active = 0;
            return st;
        }
    }

    if (out_copies_used) *out_copies_used = sl->count;
    return NEUROLORA_FAIL;
}
