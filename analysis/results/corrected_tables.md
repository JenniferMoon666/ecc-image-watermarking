# Corrected comparison table (single protocol, eval mode)

Every row below is measured under ONE protocol: `encoder_decoder.eval()`,
500 COCO test images, one random message per image. Intervals are 95%
percentile bootstraps over IMAGES. Because the arms share the same per-image
message stream, arm differences are computed PAIRED, which is why those
intervals are much tighter than the marginal ones.

## Image quality (clean)

| arm | PSNR (dB) 95% CI | SSIM 95% CI |
|---|---|---|
| M2 raw (64 info bits) | 34.18 [33.90, 34.47] | 0.8968 [0.8923, 0.9011] |
| M2 + post-hoc BCH (36 info bits) | 34.23 [33.96, 34.51] | 0.8979 [0.8934, 0.9022] |
| M3 e2e BCH (36 info bits) | 37.20 [36.95, 37.45] | 0.9325 [0.9295, 0.9355] |

Earlier comparison: PSNR 32.44 dB -> 37.23 dB, +4.8 dB in favour of M3.
Measured under one protocol: **+3.01 dB [2.88, 3.15]**.

## Robustness BER by arm

| attack | M2 raw 64b 95%CI | M2+BCH corr 36b 95%CI | M3 corr 36b 95%CI | M3 vs M2+BCH (pp) | verdict |
|---|---|---|---|---|---|
| clean | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.00] | +0.00 [+0.00, +0.00] | not distinguishable |
| jpeg_q90 | 0.04% [0.02, 0.06] | 0.01% [0.00, 0.02] | 0.03% [0.00, 0.08] | +0.03 [-0.01, +0.07] | not distinguishable |
| jpeg_q70 | 2.09% [1.92, 2.27] | 0.57% [0.41, 0.74] | 7.41% [6.50, 8.35] | +6.84 [+5.94, +7.73] | M3 worse |
| jpeg_q50 | 8.36% [7.99, 8.74] | 5.18% [4.63, 5.72] | 21.94% [20.69, 23.23] | +16.77 [+15.53, +18.00] | M3 worse |
| crop_75 | 0.07% [0.05, 0.11] | 0.02% [0.00, 0.06] | 0.05% [0.01, 0.10] | +0.03 [-0.02, +0.08] | not distinguishable |
| crop_50 | 17.20% [16.75, 17.66] | 12.57% [11.96, 13.20] | 13.97% [13.31, 14.62] | +1.40 [+0.54, +2.25] | M3 worse |
| crop_25 | 35.03% [34.53, 35.54] | 36.29% [35.54, 37.04] | 36.09% [35.28, 36.89] | -0.21 [-1.27, +0.87] | not distinguishable |
| rotation_3 | 0.00% [0.00, 0.01] | 0.00% [0.00, 0.00] | 0.02% [0.00, 0.06] | +0.02 [+0.00, +0.06] | not distinguishable |
| rotation_5 | 0.01% [0.00, 0.03] | 0.00% [0.00, 0.00] | 1.03% [0.79, 1.28] | +1.03 [+0.79, +1.28] | M3 worse |
| gaussian_blur_1 | 0.00% [0.00, 0.01] | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.00] | +0.00 [+0.00, +0.00] | not distinguishable |
| gaussian_blur_2 | 0.15% [0.09, 0.22] | 0.04% [0.00, 0.09] | 0.00% [0.00, 0.00] | -0.04 [-0.09, +0.00] | not distinguishable |
| median_filter_3 | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.00] | +0.00 [+0.00, +0.00] | not distinguishable |
| median_filter_5 | 0.08% [0.05, 0.12] | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.00] | +0.00 [+0.00, +0.00] | not distinguishable |
| salt_pepper_005 | 13.47% [12.86, 14.10] | 11.12% [10.28, 11.97] | 8.18% [7.45, 8.91] | -2.94 [-3.77, -2.10] | M3 BETTER |
| salt_pepper_01 | 24.76% [24.02, 25.49] | 24.69% [23.64, 25.74] | 24.33% [23.19, 25.48] | -0.36 [-1.54, +0.84] | not distinguishable |
| gaussian_noise_001 | 0.92% [0.80, 1.04] | 0.11% [0.04, 0.18] | 0.34% [0.22, 0.47] | +0.23 [+0.09, +0.38] | M3 worse |
| gaussian_noise_005 | 14.85% [14.30, 15.39] | 13.20% [12.44, 13.98] | 18.29% [17.22, 19.37] | +5.09 [+4.04, +6.14] | M3 worse |

## Payload fairness inside the M2 raw arm

Same run, restrict M2's own bit errors to the 36 positions that carry
M3's payload. If these match, the comparison does not hinge on payload
accounting.

| attack | M2 full 64b | M2 same 36 positions | shift (pp) |
|---|---:|---:|---:|
| clean | 0.00% | 0.00% | +0.00 |
| jpeg_q90 | 0.04% | 0.04% | +0.00 |
| jpeg_q70 | 2.09% | 2.31% | +0.22 |
| jpeg_q50 | 8.36% | 8.38% | +0.02 |
| crop_75 | 0.07% | 0.09% | +0.01 |
| crop_50 | 17.20% | 17.04% | -0.16 |
| crop_25 | 35.03% | 34.71% | -0.33 |
| rotation_3 | 0.00% | 0.01% | +0.00 |
| rotation_5 | 0.01% | 0.01% | -0.01 |
| gaussian_blur_1 | 0.00% | 0.01% | +0.00 |
| gaussian_blur_2 | 0.15% | 0.18% | +0.03 |
| median_filter_3 | 0.00% | 0.00% | +0.00 |
| median_filter_5 | 0.08% | 0.09% | +0.01 |
| salt_pepper_005 | 13.47% | 13.07% | -0.40 |
| salt_pepper_01 | 24.76% | 25.04% | +0.29 |
| gaussian_noise_001 | 0.92% | 0.96% | +0.04 |
| gaussian_noise_005 | 14.85% | 15.04% | +0.20 |

## Earlier numbers (mixed BN modes) vs this measurement (eval mode)

| metric | earlier M2 | remeasured M2 (eval) | earlier M3 | remeasured M3 (eval) |
|---|---:|---:|---:|---:|
| PSNR clean | 32.44 dB | 34.18 dB | 37.23 dB | 37.20 dB |
| jpeg_q50 | 7.29% | 8.36% | 22.59% | 21.94% |
| jpeg_q70 | 2.09% | 2.09% | 8.13% | 7.41% |
| rotation_5 | 0.04% | 0.01% | 1.07% | 1.03% |
| salt_pepper_01 | 10.31% | 24.76% | 23.39% | 24.33% |
| gaussian_blur_2 | 0.03% | 0.15% | 0.00% | 0.00% |
| median_filter_5 | 0.13% | 0.08% | 0.00% | 0.00% |
| crop_75 | 0.08% | 0.07% | 0.03% | 0.05% |
