# Payload fairness check: M2 (64-bit) vs M3 (36-bit)

> **WARNING: the absolute M2 numbers in this table are NOT trustworthy.**
> They came from `position_wise_ber.py`, which was later shown to disagree
> with the eval-mode rerun by 2.4x-8x on the GN/SP attacks
> (see `bn_mode_finding.md`). Only the *relative* comparison between
> the `full64` and `bch36` columns is valid, because both are derived from
> the same per-position error counts within the same run.
> For quotable M2 numbers use the eval-mode `master_*.json` results.

M2 columns come from re-running the M2 checkpoint with per-position
error counting. **bch36** uses exactly the 36 positions that M3 treats
as message bits, so it is the apples-to-apples column.

| Attack | M2 full64 | M2 bch36 (fair) | M3 raw36 | M3 corrected36 | M3/M2 on bch36 |
|---|---|---|---|---|---|
| jpeg_q50 | 8.250% | 8.522% | 22.811% | 22.594% | 2.65x |
| jpeg_q70 | 2.025% | 2.339% | 10.044% | 8.133% | 3.48x |
| rotation_5 | 0.016% | 0.006% | 2.261% | 1.067% | 192.00x |
| salt_pepper_01 | 24.719% | 24.500% | 23.228% | 23.389% | 0.95x |
| gaussian_blur_2 | 0.134% | 0.156% | 0.000% | 0.000% | 0.00x |
| median_filter_5 | 0.103% | 0.144% | 0.006% | 0.000% | 0.00x |
| crop_75 | 0.044% | 0.044% | 0.444% | 0.028% | 0.62x |
| jpeg_q90 | 0.034% | 0.050% | 0.200% | 0.006% | 0.11x |
| crop_50 | 17.191% | 16.844% | 16.628% | 13.128% | 0.78x |
| crop_25 | 35.613% | 35.572% | 34.128% | 35.561% | 1.00x |
| rotation_3 | 0.000% | 0.000% | 0.244% | 0.033% |  |
| salt_pepper_005 | 13.181% | 13.094% | 10.594% | 8.239% | 0.63x |
| gaussian_noise_005 | 14.750% | 14.922% | 19.033% | 18.411% | 1.23x |
| gaussian_noise_001 | 0.859% | 0.978% | 1.483% | 0.367% | 0.38x |
| clean | 0.000% | 0.000% | 0.000% | 0.000% |  |

## Verdict

Attacks where the 36-bit accounting changes M2 by <=20% relative: 12 / 15.

If this ratio is high, bit errors are spread evenly across positions,
the payload accounting does NOT explain the M2/M3 gap. One sentence is
then enough: "restricting M2 to the same 36 message positions changes
its BER from X% to Y%; the gap to M3 is unchanged."
