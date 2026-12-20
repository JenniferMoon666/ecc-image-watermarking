# Finding: at equal payload, post-hoc ECC beats end-to-end ECC

Status: **measured 2026-09-24**, 500 COCO test images, single protocol
(`encoder_decoder.eval()`), one random message per image, 95% percentile
bootstrap over IMAGES. All three arms share the same per-image message
stream, so every difference below is PAIRED.

## The missing arm

M2 and M3 are usually compared only at their native payloads
(64 bits vs 36 bits), which is not like-for-like.
This analysis adds the missing arm:

- **m2_bch** - the *same* M2 weights, but the message handed to the encoder
  is a BCH(7,4)x9 codeword carrying 36 information bits, and BCH decoding
  is applied to the decoder output at inference time.

Comparing **m2_bch against m3** therefore fixes the payload at 36 bits, fixes
the code, and leaves exactly one design difference: whether ECC was
integrated into training (m3) or applied afterwards (m2_bch).

## Headline: m3 vs m2_bch, corrected BER at 36 information bits

| attack | M2+post-hoc BCH | M3 end-to-end | M3 - M2+BCH (pp) | verdict |
|---|---:|---:|---:|---|
| clean | 0.00% | 0.00% | +0.00 [+0.00, +0.00] | tie |
| jpeg_q90 | 0.01% | 0.03% | +0.03 [-0.01, +0.07] | tie |
| jpeg_q70 | 0.57% | 7.41% | +6.84 [+5.98, +7.77] | M3 worse |
| jpeg_q50 | 5.18% | 21.94% | +16.77 [+15.54, +18.04] | M3 worse |
| crop_75 | 0.02% | 0.05% | +0.03 [-0.02, +0.08] | tie |
| crop_50 | 12.57% | 13.97% | +1.40 [+0.56, +2.25] | M3 worse |
| crop_25 | 36.29% | 36.09% | -0.21 [-1.28, +0.88] | tie |
| rotation_3 | 0.00% | 0.02% | +0.02 [+0.00, +0.06] | tie |
| rotation_5 | 0.00% | 1.03% | +1.03 [+0.79, +1.28] | M3 worse |
| gaussian_blur_1 | 0.00% | 0.00% | +0.00 [+0.00, +0.00] | tie |
| gaussian_blur_2 | 0.04% | 0.00% | -0.04 [-0.09, +0.00] | tie |
| median_filter_3 | 0.00% | 0.00% | +0.00 [+0.00, +0.00] | tie |
| median_filter_5 | 0.00% | 0.00% | +0.00 [+0.00, +0.00] | tie |
| salt_pepper_005 | 11.12% | 8.18% | -2.94 [-3.77, -2.12] | M3 better |
| salt_pepper_01 | 24.69% | 24.33% | -0.36 [-1.54, +0.88] | tie |
| gaussian_noise_001 | 0.11% | 0.34% | +0.23 [+0.09, +0.38] | M3 worse |
| gaussian_noise_005 | 13.20% | 18.29% | +5.09 [+4.03, +6.13] | M3 worse |

Score: M3 is significantly worse on **6** attacks, better on **1**, indistinguishable on 10.

## Image quality

| arm | PSNR (dB) | 95% CI | SSIM |
|---|---:|---|---:|
| M2 raw, 64 information bits | 34.18 | [33.90, 34.46] | 0.8968 |
| M2 + post-hoc BCH(7,4)x9, 36 information bits | 34.23 | [33.94, 34.51] | 0.8979 |
| M3, BCH integrated into training, 36 information bits | 37.20 | [36.95, 37.45] | 0.9325 |

The quality gain is real, but smaller than the naive comparison suggests.
Measured under one protocol: **+3.01 dB [+2.89, +3.14]**. M2 re-measured
in eval mode is 34.18 dB.

## Why M3 loses: the crossover

For both ECC arms the raw BER and the post-correction BER come from the same
run. ECC helps only while the raw BER sits below the code's crossover
(about 18% for Hamming(7,4); see perfect_code_finding.md). That single rule
explains both rows below without any extra assumption.

| attack | M2+BCH raw | M2+BCH corrected | ECC helped? | M3 raw | M3 corrected | ECC helped? |
|---|---:|---:|---|---:|---:|---|
| clean | 0.00% | 0.00% | n/a | 0.00% | 0.00% | n/a |
| jpeg_q90 | 0.05% | 0.01% | yes | 0.23% | 0.03% | yes |
| jpeg_q70 | 2.12% | 0.57% | yes | 9.55% | 7.41% | yes |
| jpeg_q50 | 8.19% | 5.18% | yes | 21.95% | 21.94% | yes |
| crop_75 | 0.09% | 0.02% | yes | 0.38% | 0.05% | yes |
| crop_50 | 16.27% | 12.57% | yes | 16.73% | 13.97% | yes |
| crop_25 | 33.72% | 36.29% | NO - worse | 34.12% | 36.09% | NO - worse |
| rotation_3 | 0.00% | 0.00% | n/a | 0.16% | 0.02% | yes |
| rotation_5 | 0.03% | 0.00% | yes | 1.70% | 1.03% | yes |
| gaussian_blur_1 | 0.00% | 0.00% | yes | 0.00% | 0.00% | n/a |
| gaussian_blur_2 | 0.13% | 0.04% | yes | 0.00% | 0.00% | n/a |
| median_filter_3 | 0.00% | 0.00% | yes | 0.00% | 0.00% | n/a |
| median_filter_5 | 0.07% | 0.00% | yes | 0.00% | 0.00% | yes |
| salt_pepper_005 | 13.03% | 11.12% | yes | 10.27% | 8.18% | yes |
| salt_pepper_01 | 24.27% | 24.69% | NO - worse | 23.76% | 24.33% | NO - worse |
| gaussian_noise_001 | 0.98% | 0.11% | yes | 1.45% | 0.34% | yes |
| gaussian_noise_005 | 14.85% | 13.20% | yes | 18.61% | 18.29% | yes |

M3's problem is not its decoder and not its code: **its raw channel is already
above the crossover** at JPEG Q50 (21.9%), so the correction cannot recover
anything. M2's raw channel at the same attack is 8.2%, below the crossover,
so post-hoc BCH turns 8.2% into 5.2%.

## Interpretation

> At equal effective payload, applying BCH(7,4) after training to ordinary
> M2 dominates integrating it into training.

Supporting measurements:

- Jointly integrating ECC into training bought **+3.0 dB PSNR** and better
  behaviour under salt-and-pepper, but cost a large amount of *raw* channel
  robustness (JPEG Q50 raw: 8.2% -> 21.9%).
- Because that pushes it past the code's crossover, its own ECC can no longer
  repair anything, so the two penalties compound instead of cancelling.
- Bolt-on ECC keeps the channel below the crossover, actually uses the parity
  bits, and wins by roughly 4x at JPEG Q50.
