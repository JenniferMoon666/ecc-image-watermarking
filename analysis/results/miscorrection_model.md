# Miscorrection model for Hamming(7,4)

Source data: `master_m2_bch.json`, `master_m3.json` (500 COCO test
images, `eval()` mode, one random message per image) and
`v8_bch_eval.json` for the BCH(63,51,2) reference.
Everything below is recomputed by `miscorrection_model.py`; no number
is hand-entered.

## 1. The constant inside failed blocks

For every attack, `hist` records how many of the 9 blocks fell into
each error count (0..7). The measured fraction of blocks with >= 2
errors is `pfail`, and `corr` is the BER over the 36 message bits.
If hard-decision decoding maps a failed block to an essentially
arbitrary other codeword, then `corr ~= kappa * pfail` with kappa
constant across attacks and models.

Attacks with `pfail >= 1%` are used to fit kappa:

| arm | attack | raw BER (63b) | P(fail) | corrected (36b) | kappa |
|---|---|---:|---:|---:|---:|
| M3 end-to-end BCH | rotation_5 | 1.697% | 1.844% | 1.028% | 0.557 |
| M2 + post-hoc BCH | jpeg_q70 | 2.125% | 1.244% | 0.567% | 0.455 |
| M2 + post-hoc BCH | jpeg_q50 | 8.194% | 11.200% | 5.178% | 0.462 |
| M3 end-to-end BCH | jpeg_q70 | 9.553% | 15.800% | 7.406% | 0.469 |
| M3 end-to-end BCH | salt_pepper_005 | 10.266% | 18.156% | 8.178% | 0.450 |
| M2 + post-hoc BCH | salt_pepper_005 | 13.028% | 24.178% | 11.117% | 0.460 |
| M2 + post-hoc BCH | gaussian_noise_005 | 14.847% | 28.578% | 13.200% | 0.462 |
| M2 + post-hoc BCH | crop_50 | 16.269% | 24.778% | 12.572% | 0.507 |
| M3 end-to-end BCH | crop_50 | 16.728% | 27.378% | 13.972% | 0.510 |
| M3 end-to-end BCH | gaussian_noise_005 | 18.609% | 39.111% | 18.294% | 0.468 |
| M3 end-to-end BCH | jpeg_q50 | 21.947% | 45.711% | 21.944% | 0.480 |
| M3 end-to-end BCH | salt_pepper_01 | 23.759% | 51.533% | 24.333% | 0.472 |
| M2 + post-hoc BCH | salt_pepper_01 | 24.272% | 52.067% | 24.694% | 0.474 |
| M2 + post-hoc BCH | crop_25 | 33.716% | 72.444% | 36.294% | 0.501 |
| M3 end-to-end BCH | crop_25 | 34.125% | 71.333% | 36.089% | 0.506 |

**kappa = 0.482 +/- 0.029 (SD, n=15)**, range [0.450, 0.557].

Two independently trained models, 15 attacks, one constant. The value
is close to 1/2, which is what Hamming(7,4) predicts: it is a
*perfect* code, so the radius-1 balls around its 16 codewords tile the
whole 7-bit space. Hard-decision decoding therefore never reports
failure --- at >= 2 errors it silently returns a different codeword,
whose 4 message bits differ from the true ones in about half the
positions.

## 2. What kappa predicts, and where the crossover lands

With P(fail) from the independent-binomial assumption:

| kappa | predicted crossover p* |
|---|---:|
| 0.454 | 23.81% |
| 0.482 | 18.77% |
| 0.511 | 16.19% |

Using the MEASURED P(fail) instead (it sits slightly below the
binomial value because bit errors are mildly clustered), the crossing
moves up:

| evidence | raw BER | corrected | ECC verdict |
|---|---:|---:|---|
| M3 end-to-end BCH / jpeg_q50 | 21.95% | 21.94% | helps |
| M3 end-to-end BCH / gaussian_noise_005 | 18.61% | 18.29% | helps |
| M3 end-to-end BCH / crop_50 | 16.73% | 13.97% | helps |
| M3 end-to-end BCH / salt_pepper_01 | 23.76% | 24.33% | hurts |
| M2 + post-hoc BCH / salt_pepper_01 | 24.27% | 24.69% | hurts |
| M2 + post-hoc BCH / crop_25 | 33.72% | 36.29% | hurts |

Empirical bracket for the crossover:
**[21.95%, 23.76%] raw BER.**

## 3. How this relates to theta = t/n

The simple threshold rule uses theta = t/n = 1/7 = 14.29%.
The observed crossover is higher. theta is therefore a *conservative*
proxy: below theta ECC certainly helps, above the true crossover it
certainly hurts, and the band in between is a transition zone. This is
the honest version of the threshold rule, and it is also why the rule
works at all --- the crossover exists because kappa is a constant near
1/2 rather than something that tracks the channel.

## 4. Contrast: BCH(63,51,2) is not perfect

| attack | raw BER | P(fail) binomial | corrected | kappa |
|---|---:|---:|---:|---:|
| clean | 0.0000% | 0.0000% | 0.0000% | - |
| crop_75 | 0.0275% | 0.0001% | 0.0000% | - |
| median_filter_5 | 0.0667% | 0.0011% | 0.0235% | - |
| gaussian_blur_2 | 0.0980% | 0.0036% | 0.0314% | - |
| jpeg_q70 | 2.0078% | 13.3189% | 1.1765% | 0.088 |
| jpeg_q50 | 7.7686% | 87.6435% | 8.4118% | 0.096 |
| crop_50 | 14.4039% | 99.6284% | 15.5216% | 0.156 |
| salt_pepper_01 | 23.9333% | 99.9993% | 24.7765% | 0.248 |

Here kappa is **not** constant: it rises from ~0.09 to ~0.25 as the
channel degrades. BCH(63,51,2) has d=5 and covers only part of the
space, so a miscorrected block lands on a codeword that is genuinely
close rather than arbitrary, and how many message bits flip depends on
how many errors went in. The clean constant above is a property of the
perfect code, not of ECC in general.

