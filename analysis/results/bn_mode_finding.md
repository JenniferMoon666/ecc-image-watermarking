# BatchNorm mode mismatch: M2 vs M3

## Status: CONFIRMED

M2 and M3 were **not** measured under the same BatchNorm behavior.

| source | script | BN mode | what BN normalizes by |
|---|---|---|---|
| M2 -> `results_v6.json` (2026-06-26) | early eval script (no `.eval()`) | **train** | per-image spatial stats of that single image |
| M3 -> `v11_eval.json` (2026-07-06) | later eval scripts | **eval** | running stats accumulated in training |

The early M2 eval script contains no `.eval()` call; the only files that do
are `train.py` and `Network.validation()` (unused by that eval script).
Every later evaluation script calls `network.encoder_decoder.eval()`.
The encoder/decoder contain BatchNorm2d in `network/blocks/{ConvNet,ExpandNet,SENet}.py`,
so the two modes genuinely differ.

## Isolated effect on M2 (same model, same data, only the mode changes)

| attack | M2 train mode | M2 eval mode | shift |
|---|---:|---:|---:|
| jpeg_q50 | 7.29% | 8.16% | +0.87pp |
| jpeg_q70 | 2.09% | 2.00% | -0.08pp |
| jpeg_q90 | 0.09% | 0.03% | -0.06pp |
| crop_75 | - | 0.04% | - |
| crop_50 | - | 16.77% | - |
| crop_25 | - | 35.38% | - |
| gaussian_blur_2 | - | 0.12% | - |
| median_filter_5 | - | 0.10% | - |
| salt_pepper_005 | 4.23% | 13.08% | +8.86pp |
| salt_pepper_01 | 10.31% | 24.68% | +14.37pp |
| gaussian_noise_001 | 0.14% | 0.83% | +0.69pp |
| gaussian_noise_005 | 3.79% | 14.64% | +10.86pp |
| clean | 0.01% | 0.00% | -0.01pp |

The shift is **large and one-directional on additive-noise attacks only**
(salt-and-pepper, gaussian noise). Train-mode BN divides by each image's own
variance; a peppered image has inflated variance, so the outliers get squashed
before the decoder sees them. That is an implicit denoiser, not robustness.

## Corrected head-to-head, both models in EVAL mode

| attack | M2 raw (eval) | M3 raw (eval) | M3 corrected | M3/M2 |
|---|---:|---:|---:|---:|
| jpeg_q50 | 8.16% | 22.81% | 22.59% | 2.79x |
| jpeg_q70 | 2.00% | 10.04% | 8.13% | 5.01x |
| jpeg_q90 | 0.03% | 0.20% | 0.01% | 5.73x |
| crop_75 | 0.04% | 0.44% | 0.03% | 11.67x |
| crop_50 | 16.77% | 16.63% | 13.13% | 0.99x |
| crop_25 | 35.38% | 34.13% | 35.56% | 0.96x |
| gaussian_blur_2 | 0.12% | 0.00% | 0.00% | 0.00x |
| median_filter_5 | 0.10% | 0.01% | 0.00% | 0.05x |
| salt_pepper_005 | 13.08% | 10.59% | 8.24% | 0.81x |
| salt_pepper_01 | 24.68% | 23.23% | 23.39% | 0.94x |
| gaussian_noise_001 | 0.83% | 1.48% | 0.37% | 1.80x |
| gaussian_noise_005 | 14.64% | 19.03% | 18.41% | 1.30x |
| clean | 0.00% | 0.00% | 0.00% | nanx |

## Uncorrected vs corrected ratios

| attack | ratio with M2 train-mode log | ratio with both in eval mode | difference |
|---|---:|---:|---|
| jpeg_q50 | 3.13x | 2.79x | consistent |
| jpeg_q70 | 4.81x | 5.01x | consistent |
| jpeg_q90 | 2.13x | 5.73x | weakens |
| salt_pepper_005 | 2.51x | 0.81x | **collapses under eval mode** |
| salt_pepper_01 | 2.25x | 0.94x | **collapses under eval mode** |
| gaussian_noise_001 | 10.79x | 1.80x | weakens |
| gaussian_noise_005 | 5.03x | 1.30x | weakens |

## Reproducibility check: eval-mode rerun vs M3's stored numbers

| attack | v11_eval.json raw | eval-mode rerun raw | diff |
|---|---:|---:|---:|
| jpeg_q50 | 22.81% | 22.10% | -0.71pp |
| jpeg_q70 | 10.04% | 9.97% | -0.08pp |
| jpeg_q90 | 0.20% | 0.18% | -0.02pp |
| crop_75 | 0.44% | 0.37% | -0.08pp |
| crop_50 | 16.63% | 16.94% | +0.32pp |
| crop_25 | 34.13% | 34.69% | +0.56pp |
| gaussian_blur_2 | 0.00% | 0.00% | +0.00pp |
| median_filter_5 | 0.01% | 0.00% | -0.00pp |
| salt_pepper_005 | 10.59% | 10.42% | -0.18pp |
| salt_pepper_01 | 23.23% | 23.82% | +0.59pp |
| gaussian_noise_001 | 1.48% | 1.47% | -0.01pp |
| gaussian_noise_005 | 19.03% | 19.37% | +0.33pp |
| clean | 0.00% | 0.00% | +0.00pp |

The eval-mode pipeline reproduces M3 to within ~1pp, which independently
confirms that `v11_eval.json` was produced in eval mode and that the harness
is faithful. It cannot reproduce M2's stored numbers unless train mode is on.

## What this means

Eval mode is the defensible protocol: it is what the BN buffers were trained
for, it is batch-size independent, and it is what every other script in the
repo already uses. Train mode at batch_size=1 additionally leaks per-image
statistics, i.e. the reported M2 robustness under additive noise depends on
an artifact of the batch size.

All reported comparisons in this repository use eval mode throughout.
