# esp32-neurolora

**A 3.43 KB `int8` neural network that pulls LoRa packets out of heavy burst interference and `-10 dB` noise on a stock `$3` ESP32-S3 + SX1262 — with NO SDR, NO hardware mods, and ZERO `malloc`.**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![C99 Zero-Malloc](https://img.shields.io/badge/C99-Zero%20Malloc-blue.svg)](#quick-start)
[![Model Size](https://img.shields.io/badge/Weights-3.43%20KB%20int8-orange.svg)](#how-it-works-without-an-sdr)
[![False Positives](https://img.shields.io/badge/Real%20RF%20FP-0%2F2925-brightgreen.svg)](#live-over-the-air-rf-benchmarks)

Almost every ML-for-LoRa paper (NELoRa, DeepLoRa, etc.) feeds raw I/Q spectrograms from an SDR into a GPU — useless on a `$3` Heltec / T-Beam / Meshtastic node. **`esp32-neurolora`** runs purely in C99 on top of **stock off-the-shelf SX1262 / SX1276 radios**, requiring **zero SPI polling during RX** and **zero extra header bytes**.

<p align="center">
  <img src="assets/neural_packet_stitching.svg" alt="Neural Packet Stitching on real USRP to SX1262 captures" width="100%"/>
</p>

---

## Headline Results (Real USRP B200mini → Heltec ESP32-S3 + SX1262 RF Bench)

All numbers below were measured **over the air at 868 MHz** (`SF7 / BW125`), interleaving Stock `CR 4/5`, Stock `CR 4/8`, and `esp32-neurolora` packet-by-packet inside **one single RF stream** (`--lo-offset 2 MHz`, Zero-SPI RX, **0 false positives** across all 2,925 live packets):

- **Heavy In-Band Burst Jamming (`16–24 ms` collision, single-frame `R=1`):**
  `Stock CR 4/5 = 11.1%` → `Stock CR 4/8 = 64.4%` → `Hard Viterbi = 82.2%` → **`esp32-neurolora (3.43 KB int8) = 95.6%`** (**8.6×** stock `CR 4/5`!).
- **Extreme Jamming + Noise (`JAM22 -6 dB`, blind multi-frame `R=2 / R=3`):**
  `Stock CR 4/5 = 16% / 16%` → `Stock CR 4/8 = 24% / 36%` → `Classical Chase = 80% / 96%` → **`esp32-neurolora = 96% / 100% (25/25 blind!)`**.
- **Deep AWGN (`-10.0 dB` — 2.5 dB below Semtech's SF7 `-7.5 dB` datasheet limit!):**
  `Stock CR 4/5 = 8%` → `Stock CR 4/8 = 20%` → `Classical Chase = 36%` → **`esp32-neurolora (R=3 blind) = 44%`** (**5.5×** stock `CR 4/5`, **2.2×** stock `CR 4/8`).
- **Tiny Embedded Footprint:** `3,508` weights (**`3.43 KB` `int8`**), `< 12 KB` peak stack RAM, **0 `malloc`**, `0 ms` NN overhead on clean packets, **`< 1 ms`** `int8` CNN inference on ESP32-S3 PIE SIMD (`35 us/pkt` host C99 `-O3`).

---

## Verify It Yourself in 1 Second (`make test`)

No "trust me bro" — this repository ships **26 unseen single-frame** and **7 multi-frame** real over-the-air USRP B200mini → SX1262 captures that **all failed standard Hard Viterbi**. Compile and verify on any machine with a C99 compiler:

```bash
git clone https://github.com/offcats/esp32-neurolora.git
cd esp32-neurolora
make test
```

Expected output:
```text
=== esp32-neurolora C99 Self-Test & Real USRP->SX1262 RF Verification ===

[PASS] Encode/Decode round-trip + 12-bit error correction
[PASS] Real RF Single-Frame Rescue (26 unseen Hard-Viterbi fails): 15/26 (57.7%), FP=0 (0.91 ms/pkt host C)
[PASS] Real RF Blind Multi-Frame Stitching (7 groups where ALL copies failed alone): 7/7 (100.0%), FP=0 (5.65 ms total)
[BENCH] Host C99 (-O3): Pass-1 Hard Viterbi = 21.0 us/pkt | 3.43 KB int8 1D-CNN = 35.0 us/pkt

ALL TESTS PASSED (0 false positives)!
```

---

## How It Works (Without an SDR!)

SX1262 does not expose raw I/Q samples — only hard-decision bytes from its RX FIFO. So how can a neural network possibly beat classical FEC on hard FIFO bytes?

1. **Zero-SPI Outer FEC (`16 B → 38 B`):**
   `16 B payload + CRC-16-CCITT` → Rate-1/2 `K=7` terminated convolutional code (`G1=0o171, G2=0o133`, `d_free=10`) → prime-stride (`19`) bit interleaver → `38 B` carried inside stock SX1262 `SF7 / CR 4/5 / Explicit Header / Preamble 8 / CRC OFF`.
2. **Exploiting SX1262's Hardware Interleaver Geometry:**
   Inside SX1262 `SF7 CR 4/5`, every 5 LoRa symbols unpack into **7 consecutive TX nibbles (`3.5` bytes)** (low nibble first, high nibble second). A single corrupted LoRa symbol or ISM burst jammer leaves a distinctive multi-nibble spatial error cluster in the 38-byte FIFO.
3. **Viterbi-Free Algebraic Syndrome Heat Map:**
   Because the outer `K=7` code is linear, every valid codeword satisfies:
   $$s[t] = \bigl(G_2(D)\cdot y_1(D) \oplus G_1(D)\cdot y_2(D)\bigr)_t \equiv 0 \pmod 2$$
   Evaluating $s[t]$ exposes corrupted physical bits **before Viterbi even runs** (mean violation density `0.567` on corrupted bits vs `0.385` on clean bits in real RF captures).
4. **3.43 KB `int8` 1D-CNN Aligned to SX1262 7-Nibble Blocks:**
   Features (`syn_dens`, Pass-1 mismatch, 7-nibble SX1262 block aggregates, `SnrPkt`) are arranged in exact SX1262 TX-nibble order `(76 × 12)` and fed into a 4-layer quantized `int8` 1D-CNN (`k=7` → `k=5, dil=2` → `k=3` → `k=1`, **3,508 params = 3.43 KB**). Its calibrated per-bit error probabilities drive Soft-Weighted Viterbi + progressive neural erasures.
5. **Blind Multi-Frame "Neural Packet Stitching" (Zero Sequence-ID Bytes!):**
   Two unrelated 38-byte frames sit at Hamming distance `152 ± 9` bits; two noisy repeats of the same packet sit at `< 108` bits (>5σ separation). When repeats arrive, `neurolora_combiner_push()` automatically clusters them and sums their Bayesian neural LLRs:
   $$\Lambda_{\text{total}}[i] = \sum_{r=1}^{R} s_r[i]\cdot \ln\left(\frac{1 - p_r[i]}{p_r[i]}\right)$$
   Automatically stitching the clean half of Copy 1 with the clean half of Copy 2!

---

## Live Over-the-Air RF Benchmarks

<p align="center">
  <img src="assets/rf_benchmark.svg" alt="Live USRP B200mini to SX1262 RF Benchmark" width="100%"/>
</p>

### Single-Frame (`R = 1`) — Interleaved USRP B200mini → Heltec SX1262 (`N = 45/scenario`, 100% Held-Out)

| Scenario | Stock `CR 4/5` | Stock `CR 4/8` | `Turbo-K7` Hard | **`esp32-neurolora` (`int8`)** | FP |
|---|---:|---:|---:|---:|---:|
| `AWGN -8.5 dB` | 44.4% | 48.9% | 60.0% | **60.0%** | 0 |
| `AWGN -9.5 dB` | 17.8% | 37.8% | 31.1% | **33.3%** | 0 |
| `AWGN -10.0 dB` | 4.4% | 22.2% | 24.4% | **24.4%** (**5.5×** stock `CR 4/5`) | 0 |
| `JAM12 -3.0 dB` (`10–15 ms` burst) | 31.1% | 62.2% | 73.3% | **73.3%** | 0 |
| `JAM20 -3.0 dB` (`16–24 ms` burst) | 11.1% | 64.4% | 82.2% | **95.6%** (**8.6×** stock `CR 4/5`) | 0 |
| `JAM14 -6.5 dB` (`11–18 ms` + AWGN) | 8.9% | 42.2% | 57.8% | **60.0%** | 0 |

### Multi-Frame Blind Combining (`R = 1 / 2 / 3`) — Live RF (`1,575` Packets, Zero Sequence-ID Header!)

| Scenario | Stock `CR 4/5` (`R1/R2/R3`) | Stock `CR 4/8` (`R1/R2/R3`) | `ChaseEq` (`R2/R3`) | **`esp32-neurolora` (`R1/R2/R3`)** | Blind `R3` | FP |
|---|---:|---:|---:|---:|---:|---:|
| `AWGN -8.5 dB` | 8% / 32% / 64% | 20% / 64% / 84% | 68% / 92% | **36% / 72% / 92%** | **23/25** | 0 |
| `AWGN -9.5 dB` | 20% / 20% / 44% | 20% / 36% / 68% | 40% / 80% | **28% / 48% / 84%** | **21/25** | 0 |
| `AWGN -10.0 dB` | 0% / 4% / 8% | 4% / 16% / 20% | 12% / 36% | **4% / 16% / 44%** | **11/25** | 0 |
| `AWGN -10.5 dB` | 4% / 4% / 4% | 24% / 36% / 36% | 20% / 24% | **16% / 24% / 28%** | **7/25** | 0 |
| `JAM20 -3.0 dB` | 0% / 0% / 8% | 24% / 52% / 80% | 84% / 100% | **52% / 92% / 100%** | **25/25** | 0 |
| `JAM22 -6.0 dB` | 8% / 16% / 16% | 8% / 24% / 36% | 80% / 96% | **80% / 96% / 100%** | **25/25** | 0 |

---

## Ablation Study: Is the Neural Network Actually Doing Real Work?

To prove the gain isn't just "Viterbi + CRC trial-and-error", we evaluated all methods with the **exact same erasure budget** across all **26 unseen real USRP→SX1262 Hard-Viterbi failed frames**:

<p align="center">
  <img src="assets/ablation.svg" alt="Ablation study on 26 unseen real RF failed frames" width="100%"/>
</p>

- **3×** better than Random / Pass-1 Mismatch heuristics (`57.7%` vs `19.2%`)
- **Nearly 2×** better than pure algebraic `K=7` syndrome decoding (`57.7%` vs `30.8%`)
- **Zero quantization loss:** `FP32` and `ESP32-S3 INT8` rescue the exact same `15/26` frames (`MAE = 0.00193`, `FP = 0`)
- Verified standalone on-chip on a real **Heltec ESP32-S3FN8** (no PSRAM): rescued `4/4` real over-the-air `R=2` pairs (including `AWGN -10.0 dB` with individual copy `SnrPkt = -9.75 dB` and `-11.75 dB`) using `3,488` bytes of heap RAM.

---

## Drop-In C99 / Arduino / ESP-IDF API

Works with **RadioLib**, **ESP-IDF**, **PlatformIO**, or any custom SX1262/SX1276 driver — just **3 functions**:

```c
#include "neurolora.h"

/* 1. TX side (16-byte user payload -> 38-byte air frame for SX1262 CR 4/5, CRC OFF) */
uint8_t tx_frame[NEUROLORA_FRAME_BYTES];
neurolora_encode(payload_16b, tx_frame);
radio.transmit(tx_frame, NEUROLORA_FRAME_BYTES);

/* 2. RX side (on DIO1 RX_DONE — keep SPI 100% silent during active RX!) */
neurolora_combiner_t combiner;
neurolora_combiner_init(&combiner);

uint8_t out_payload[NEUROLORA_PAYLOAD_BYTES];
uint8_t copies_used = 0;
neurolora_status_t st = neurolora_combiner_push(&combiner, rx_frame_38b, snr_db, out_payload, &copies_used);
if (st != NEUROLORA_FAIL) {
    /* 100% CRC-16 verified payload! */
}
```

See full runnable examples:
- **Full Firmware Integration (MeshCore Dual-Mode Fork):** [`offcats/MeshCore-NeuroLoRa`](https://github.com/offcats/MeshCore-NeuroLoRa) — tested live on Heltec ESP32-S3 + SX1262 under real urban `+40 dB` interference on `868.825 MHz` (`BW 250 kHz`, zero synthetic jammer: **`73%`** vs `33%` Stock `CR 4/5` and `47%` Stock `CR 4/8` at `-5.5 dB`, **`3×` stock** at `-9.7 dB` with live on-chip `int8` NN rescue in `60 ms`, `0` FP!)
- **Arduino / PlatformIO + RadioLib (Heltec WiFi LoRa 32 V3):** [`examples/heltec_v3_radiolib/heltec_v3_radiolib.ino`](examples/heltec_v3_radiolib/heltec_v3_radiolib.ino)
- **ESP-IDF C99 Component:** [`examples/esp_idf_sx1262/main.c`](examples/esp_idf_sx1262/main.c)

---

## Hardware War Stories (What We Learned on the RF Bench)

1. **SPI Polling During Active RX Kills SX1262 Sensitivity:**
   Early prototypes polled SX1262 live symbol/SNR registers (`0x0749`/`0x0795`) mid-packet. An A/B test at `-7.0 dB` AWGN proved why that's fatal: **0 SPI reads during RX = `18/18` OK**, 1 read/700 us = `7/18`, continuous polling = **`0/18`**! Digital SPI switching noise couples directly into the RF front-end. **Always use Zero-SPI `MODE=0` (`DIO1` only on `IRQ_RX_DONE`).**
2. **AD9364 TX LO Leakage on USRP B200mini:**
   At `--gain 88` with `--lo-offset 0`, the USRP's TX DC/LO spike sat dead-center at `868.000 MHz` and drifted ±2 dB between runs. Adding `--lo-offset 2e6` moved LO leakage 2 MHz out of SX1262's 125 kHz filter and locked bench repeatability immediately.
3. **SX1262 `Preamble = 16` Timeout Quirk:**
   When SX1262 RX is configured for `preamble_len = 8`, transmitting `preamble_len = 16` caused SX1262 to drop ~80% of weak packets at `-7.5 dB` waiting for SyncWord. Matching `preamble_len = 8` on TX restored full preamble sensitivity and saved `8.2 ms` airtime.

---

## Roadmap

- [ ] Variable payload lengths (`8..64 B` — the 1D-CNN is fully convolutional along sequence length `L`)
- [ ] `SF8..SF12` calibration & pre-trained weight profiles
- [ ] Explicit ESP32-S3 PIE SIMD assembly (`ee.vmulas.s8.accx`) fast path for `< 0.5 ms` on-chip inference
- [ ] `no_std` Rust crate wrapper for `embassy` / `lora-rs`

## License

MIT — see [LICENSE](LICENSE).
