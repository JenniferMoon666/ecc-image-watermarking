# ECC-Protected Neural Image Watermarking

This repository studies how to combine deep image watermarking with
error-correcting codes (ECC). Building on the MBRS encoder/decoder
(ACM MM'21), a 64-bit embedding channel is used to carry a **36-bit payload
protected by nine independent BCH(7,4,1) blocks** (9 × 7 = 63 code bits + 1
zero pad = 64 bits). We compare four configurations under a single, fixed
evaluation protocol, and quantify when ECC helps and when it hurts.

![Robustness comparison](assets/ber_comparison.png)

## Configurations

| arm | checkpoint | payload | ECC training | Phase-3 noise pool |
|---|---|---|---|---|
| **M2 raw** | `checkpoints/m2.pth` | 64 free bits | none | 6 layers: JPEG, crop, rotation |
| **M2 + post-hoc BCH** (M2†) | `checkpoints/m2.pth` | 36-bit BCH(7,4)×9 | none — BCH applied at embed / decode time to the same M2 weights | — |
| **M3-narrow** | `checkpoints/m3narrow.pth` | 36-bit BCH(7,4)×9 | end-to-end (codewords during training) | 6 layers (same as M2) |
| **M3** | `checkpoints/m3.pth` | 36-bit BCH(7,4)×9 | end-to-end | 10 layers: + Gaussian blur, median filter |

M2 + post-hoc BCH and M3-narrow share the same code, the same 36-bit payload
and (for M3-narrow) the same training pool, so the remaining differences are
isolated one at a time:

- `m2_bch` vs `m3narrow` → effect of integrating ECC into training
- `m3narrow` vs `m3` → effect of enlarging the Phase-3 noise pool

## Results

All numbers below use the **same 500 COCO test images**, BatchNorm in
**eval mode**, one random message per image, and the same per-image message
stream across arms (`analysis/results/corrected_tables.md`).

| | M2 raw (64-bit) | M2 + post-hoc BCH | M3-narrow | M3 |
|---|---:|---:|---:|---:|
| PSNR (dB) | 34.18 | 34.23 | 33.22 | **37.20** |
| SSIM | 0.8968 | 0.8979 | 0.8973 | **0.9325** |
| JPEG Q70 | 2.09% | **0.57%** | 1.50% | 7.41% |
| JPEG Q50 | 8.36% | **5.18%** | 5.39% | 21.94% |
| Crop 50% | 17.20% | **12.57%** | 13.68% | 13.97% |
| Crop 25% | 35.03% | 36.29% | 35.92% | 36.09% |
| Rotate 5° | 0.01% | **0.00%** | 0.14% | 1.03% |
| Salt & pepper 0.05 | 13.47% | 11.12% | **7.08%** | 8.18% |
| Salt & pepper 0.1 | 24.76% | 24.69% | **21.86%** | 24.33% |
| Gaussian noise 0.05 | 14.85% | **13.20%** | 16.32% | 18.29% |

For M2 raw the BER is over all 64 embedded bits; for the three BCH arms it is
the **corrected BER over the 36 message bits** after BCH decoding.

![Image quality](assets/quality_comparison.png)

### What we found

1. **At equal payload, post-hoc ECC beats end-to-end ECC.** With the same
   36-bit payload and the same code, applying BCH(7,4) to the M2 weights after
   training beats M3 by a wide margin at JPEG Q50 (5.18% vs 21.94%). M3 wins
   on clean image quality (+3.0 dB PSNR) and on salt & pepper 0.05 (2.94 pp
   lower corrected BER), and is significantly worse on JPEG Q50/Q70, crop 50%,
   rotation 5° and Gaussian noise; the other 10 attacks are statistically tied
   (`analysis/equal_payload_finding.py`).

2. **Most of M3's robustness loss comes from the larger noise pool, not from
   end-to-end training.** M3-narrow (end-to-end BCH with M2's 6-layer pool)
   reaches 5.39% at JPEG Q50, statistically indistinguishable from M2 + BCH
   (5.18%). Against M2 + BCH it is significantly worse on 6/17 attacks and
   significantly better on 2 (salt & pepper 0.05 / 0.1), so bolt-on ECC
   remains the stronger default.

3. **BatchNorm mode changes the numbers dramatically.** Early M2 logs were
   produced without `.eval()`; with batch size 1, BatchNorm then normalises
   each image by its own statistics and inflates apparent robustness to
   additive noise by 2.4–6.7×. Every number in this repository uses eval mode
   (`analysis/bn_mode_table.py`).

4. **Why ECC stops helping at high BER: Hamming(7,4) is a perfect code.**
   Hard-decision decoding never reports failure — at ≥ 2 errors in a block it
   silently returns the nearest (wrong) codeword. The residual message-bit BER
   inside failed blocks is a constant, **κ = 0.482 ± 0.029** (n = 15 cells,
   two models), so corrected BER ≈ κ · P(≥ 2 errors per block). This predicts a
   crossover at ≈ 18.8% raw BER (analytic) / [21.95%, 23.76%] (empirical
   bracket), above which ECC hurts (`analysis/miscorrection_model.py`).

5. **Payload accounting does not explain the M2/M3 gap.** Restricting M2's own
   errors to the same 36 message positions changes its BER by ≤ 0.4 pp on
   every attack (`analysis/report_table.py`, payload-fairness table).

6. **Across other BCH codes, θ = t/n is a coarse proxy; κ is the second
   factor.** Feeding six BCH codes to the same M2 weights shows the corrected
   BER is not strictly ordered by θ; more aggressive codes miscorrect more
   (mean κ from 0.17 for BCH(63,39) to 0.47 for Hamming(7,4);
   `analysis/multi_code_eval.py`, `analysis/multi_code_analysis.py`,
   `analysis/multi_code_kappa.py`).

## Repository layout

```
src/
  config.py            paths (env-overridable), hyper-parameters, curriculum schedules
  ecc.py               BCH(7,4,1)x9 codec: encode_36_to_64 / decode_64_to_36 / compute_bch_ber
  prepare_data.py      download COCO val2017 and build the 4000/500/500 split
  train.py             baseline (64 random bits) training, --schedule narrow|full
  train_bch_e2e.py     end-to-end BCH training, --schedule narrow|full
  eval.py              17-attack evaluation, baseline model
  eval_full.py         17-attack evaluation, end-to-end BCH model
  eval_clean.py        clean PSNR / SSIM
  eval_bch.py          post-hoc BCH(63,51,2) reference experiment
  network/             encoder / decoder / discriminator / noise layers (adapted from MBRS)
  utils/               dataset loader
analysis/
  common.py            shared paths for all analysis scripts
  master_eval.py       unified GPU evaluation -> results/master_<arm>.json
  position_wise_ber.py per-bit-position BER (GPU)
  bch_block_analysis.py per-block error histogram (GPU)
  multi_code_eval.py   six BCH codes on one model (GPU)
  report_table.py      corrected tables with paired bootstrap CIs
  equal_payload_finding.py   M2+BCH vs M3 at equal payload
  m3narrow_table.py / m3narrow_analysis.py   M3-narrow comparisons
  miscorrection_model.py     kappa and crossover for Hamming(7,4)
  perfect_code_analysis.py   perfect-code miscorrection analysis
  bn_mode_table.py           BatchNorm eval/train discrepancy
  kappa_stats.py / message_variance.py / make_table.py / report_sweeps.py
  make_figures.py      regenerate the two README figures
  results/             stored JSON results and generated markdown reports
checkpoints/           m2.pth, m3.pth, m3narrow.pth (not tracked in git)
assets/                figures
tests/                 CPU unit tests for the codec
```

## Setup

Python 3.11 is recommended.

```bash
pip install -r requirements.txt
```

**Data.** The COCO 2017 validation set is not redistributed here (~790 MB).
Download it from the official URL and build the deterministic split
(4000 train / 500 validation / 500 test, `random.Random(42)`):

```bash
python src/prepare_data.py
```

This writes to `datasets/` by default. **Checkpoints.** Place `m2.pth`,
`m3.pth`, `m3narrow.pth` in `checkpoints/` (or point `WM_CKPT_DIR` at them).
They are not tracked in git; download them from the
[v1.0 release](https://github.com/JenniferMoon666/ecc-image-watermarking/releases/tag/v1.0).

**Path overrides.** All paths resolve relative to the repository root:

| variable | default | meaning |
|---|---|---|
| `WM_DATA_DIR` | `datasets/` | COCO split (`train/`, `validation/`, `test/`) |
| `WM_CKPT_DIR` | `checkpoints/` | `m2.pth`, `m3.pth`, `m3narrow.pth` |
| `WM_OUT_DIR` | `outputs/` | training / evaluation outputs |

## Reproducing

### Training

```bash
python src/train.py --schedule narrow              # M2
python src/train_bch_e2e.py --schedule narrow      # M3-narrow
python src/train_bch_e2e.py --schedule full        # M3
```

201 epochs, three-phase curriculum switching at epochs 0 / 81 / 141,
Adam lr 1e-3, batch size 16, 128×128 images, seeds fixed at 42. Checkpoints
are saved every 20 epochs as `EC_{epoch}.pth`; `EC_200.pth` is the final model
used throughout the study.

### Evaluation

```bash
python src/eval.py --model_path checkpoints/m2.pth        # M2 raw
python src/eval_full.py --model_path checkpoints/m3.pth   # M3
python src/eval_clean.py --model_path checkpoints/m3.pth  # clean PSNR/SSIM
```

The unified protocol behind every table and figure (GPU):

```bash
python analysis/master_eval.py --arm m2_raw   --device cuda:0 --reps 1
python analysis/master_eval.py --arm m2_bch   --device cuda:0 --reps 1
python analysis/master_eval.py --arm m3narrow --device cuda:0 --reps 1
python analysis/master_eval.py --arm m3       --device cuda:0 --reps 1
```

Each run writes `analysis/results/master_<arm>.json` with per-image BER
records, block error histograms and clean PSNR / SSIM.

### Analysis (CPU only)

```bash
python analysis/report_table.py           # corrected_tables.md
python analysis/equal_payload_finding.py  # equal_payload_finding.md
python analysis/m3narrow_table.py
python analysis/m3narrow_analysis.py
python analysis/miscorrection_model.py    # miscorrection_model.md
python analysis/perfect_code_analysis.py  # perfect_code_finding.md
python analysis/bn_mode_table.py          # bn_mode_finding.md
python analysis/kappa_stats.py
python analysis/message_variance.py
python analysis/make_table.py             # fairness_table.md
python analysis/make_figures.py           # assets/*.png
```

Additional GPU experiments:

```bash
python analysis/bch_block_analysis.py --model all --device cuda:0
python analysis/position_wise_ber.py --device cuda:0
python analysis/multi_code_eval.py --device cuda:0 --reps 3
```

### Tests

```bash
python -m unittest discover -s tests -v
```

## Protocol notes

- **BatchNorm**: every evaluation calls `encoder_decoder.eval()`.
- **Seeds**: split `random.Random(42)`; training seeds `torch/numpy/random = 42`;
  evaluation `BASE_SEED = 20260924`, per-image message RNG
  `np.random.default_rng(BASE_SEED + image_index * 1000 + rep)`.
- **BER definitions**: raw BER = fraction of wrong bits among the 64 embedded
  bits; corrected BER = fraction of wrong bits among the 36 message bits after
  BCH decoding (one error correctable per 7-bit block).
- **Confidence intervals**: 95% percentile bootstrap over images (10,000
  resamples); arm contrasts are paired because all arms share the same
  per-image message stream.
- **JPEG round trip**: PIL encode/decode at the stated quality with
  `subsampling=2`, identical to the MBRS `JpegTest` layer.

## Data and license

- **COCO val2017** is used as the image source and is **not** redistributed.
  Download it from `http://images.cocodataset.org/zips/val2017.zip`; the split
  is generated by `src/prepare_data.py`.
- **Code**: MIT — see [LICENSE](LICENSE). The files under `src/network/` are
  adapted from the MBRS reference implementation
  ([jzyustc/MBRS](https://github.com/jzyustc/MBRS)), which does not ship a
  license file; they are included with attribution for research and
  reproducibility only. See the note at the end of [LICENSE](LICENSE).

## References

Z. Jia, H. Fang, W. Zhang. *MBRS: Enhancing Robustness of DNN-based
Watermarking by Mini-Batch of Real and Simulated JPEG Compression.*
ACM Multimedia 2021.
