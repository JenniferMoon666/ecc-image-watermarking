# Attack-strength sweeps, three arms, one protocol

500 COCO test images, `eval()` mode, one random message per image.
Paired bootstrap over images for every contrast.

Reading the columns:

- **M2 raw** - plain 64-bit payload, no ECC. The reference channel.
- **M2 + BCH** - same weights, 36-bit payload, BCH applied after decoding.
- **M3 e2e** - 36-bit payload, BCH integrated into training.
- last column - paired difference M3 minus (M2 + BCH), in percentage points.

## JPEG recompression quality

| setting | M2 raw 64b | M2 + BCH 36b | M3 e2e 36b | M3 - (M2+BCH) pp | verdict |
|---|---:|---:|---:|---:|---|
| jpeg_q90 | 0.04% | 0.01% | 0.03% | +0.02 [-0.01, +0.07] | tie |
| jpeg_q80 | 0.55% | 0.05% | 0.92% | +0.87 [+0.61, +1.14] | M3 worse |
| jpeg_q70 | 2.17% | 0.44% | 7.52% | +7.08 [+6.25, +7.96] | M3 worse |
| jpeg_q60 | 4.48% | 1.89% | 15.26% | +13.36 [+12.19, +14.57] | M3 worse |
| jpeg_q50 | 8.10% | 5.27% | 22.26% | +16.99 [+15.81, +18.20] | M3 worse |
| jpeg_q40 | 13.67% | 12.05% | 28.21% | +16.16 [+15.01, +17.32] | M3 worse |
| jpeg_q30 | 21.07% | 20.60% | 36.36% | +15.76 [+14.62, +16.90] | M3 worse |

## Salt-and-pepper noise probability

| setting | M2 raw 64b | M2 + BCH 36b | M3 e2e 36b | M3 - (M2+BCH) pp | verdict |
|---|---:|---:|---:|---:|---|
| sp_p001 | 0.73% | 0.14% | 0.00% | -0.14 [-0.23, -0.06] | M3 better |
| sp_p002 | 2.88% | 1.22% | 0.29% | -0.93 [-1.19, -0.68] | M3 better |
| sp_p005 | 13.23% | 10.91% | 8.24% | -2.67 [-3.49, -1.88] | M3 better |
| sp_p01 | 24.67% | 25.84% | 24.34% | -1.50 [-2.64, -0.34] | M3 better |
| sp_p015 | 29.99% | 32.19% | 32.35% | +0.16 [-1.12, +1.38] | tie |
| sp_p02 | 34.17% | 36.16% | 37.78% | +1.62 [+0.44, +2.78] | M3 worse |

## Additive Gaussian noise variance

| setting | M2 raw 64b | M2 + BCH 36b | M3 e2e 36b | M3 - (M2+BCH) pp | verdict |
|---|---:|---:|---:|---:|---|
| gn_v0005 | 0.10% | 0.00% | 0.00% | +0.00 [+0.00, +0.00] | tie |
| gn_v001 | 0.87% | 0.08% | 0.42% | +0.34 [+0.19, +0.50] | M3 worse |
| gn_v002 | 4.89% | 1.80% | 4.21% | +2.41 [+1.88, +2.94] | M3 worse |
| gn_v005 | 14.83% | 13.00% | 18.54% | +5.54 [+4.45, +6.62] | M3 worse |
| gn_v01 | 23.82% | 24.84% | 30.33% | +5.49 [+4.29, +6.70] | M3 worse |

## Crop fraction retained

| setting | M2 raw 64b | M2 + BCH 36b | M3 e2e 36b | M3 - (M2+BCH) pp | verdict |
|---|---:|---:|---:|---:|---|
| crop_90 | 0.00% | 0.00% | 0.00% | +0.00 [+0.00, +0.00] | tie |
| crop_75 | 0.09% | 0.00% | 0.02% | +0.02 [+0.00, +0.04] | tie |
| crop_50 | 17.12% | 12.96% | 13.53% | +0.57 [-0.26, +1.41] | tie |
| crop_25 | 35.20% | 36.76% | 35.12% | -1.64 [-2.78, -0.53] | M3 better |
| crop_10 | 47.17% | 49.09% | 47.37% | -1.72 [-2.81, -0.59] | M3 better |

## Rotation angle range (deg)

| setting | M2 raw 64b | M2 + BCH 36b | M3 e2e 36b | M3 - (M2+BCH) pp | verdict |
|---|---:|---:|---:|---:|---|
| rot_1 | 0.00% | 0.00% | 0.00% | +0.00 [+0.00, +0.00] | tie |
| rot_3 | 0.00% | 0.00% | 0.02% | +0.02 [+0.00, +0.06] | tie |
| rot_5 | 0.03% | 0.00% | 0.96% | +0.96 [+0.74, +1.19] | M3 worse |
| rot_10 | 12.23% | 10.74% | 14.58% | +3.84 [+1.92, +5.74] | M3 worse |

## Filtering: Gaussian blur sigma / median kernel

| setting | M2 raw 64b | M2 + BCH 36b | M3 e2e 36b | M3 - (M2+BCH) pp | verdict |
|---|---:|---:|---:|---:|---|
| blur_10 | 0.00% | 0.00% | 0.00% | +0.00 [+0.00, +0.00] | tie |
| blur_15 | 0.04% | 0.00% | 0.00% | +0.00 [+0.00, +0.00] | tie |
| blur_20 | 0.16% | 0.01% | 0.00% | -0.01 [-0.03, +0.00] | tie |
| blur_30 | 0.33% | 0.07% | 0.00% | -0.07 [-0.14, -0.01] | M3 better |
| median_3 | 0.00% | 0.00% | 0.00% | +0.00 [+0.00, +0.00] | tie |
| median_5 | 0.07% | 0.00% | 0.00% | +0.00 [+0.00, +0.00] | tie |
| median_7 | 0.73% | 0.21% | 0.02% | -0.19 [-0.30, -0.09] | M3 better |
