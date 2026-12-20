r"""
Turn master_eval.py output into a corrected comparison table with confidence intervals.

WHY PAIRED BOOTSTRAP
--------------------
All three arms are driven by the same per-image RNG stream, so image i sees the
same cover and the same underlying message draw in every arm. The three BER
vectors are therefore PAIRED. Resampling IMAGES (not bits, not runs) and taking
the difference arm_a - arm_b inside each resample gives a much tighter interval
on the contrast than any comparison of marginal means, and it is the right unit:
images are what was randomised.

Read-only apart from the markdown it writes. Pure CPU.

USAGE
-----
python analysis/report_table.py
"""
import os
import sys
import json
import math

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS_DIR
N_BOOT = 10000
SEED = 20260924

ARMS = {
    "m2_raw": "M2 raw (64 info bits)",
    "m2_bch": "M2 + post-hoc BCH (36 info bits)",
    "m3":     "M3 e2e BCH (36 info bits)",
}

# Earlier comparison numbers (M2 measured in train mode, M3 in eval mode).
EARLIER = {
    "PSNR_clean":   (32.44, 37.23),
    "jpeg_q50":     (7.29, 22.59),
    "jpeg_q70":     (2.09, 8.13),
    "rotation_5":   (0.037, 1.07),
    "salt_pepper_01": (10.31, 23.39),
    "gaussian_blur_2": (0.031, 0.00),
    "median_filter_5": (0.134, 0.00),
    "crop_75":      (0.078, 0.03),
}

ORDER = ["clean", "jpeg_q90", "jpeg_q70", "jpeg_q50", "crop_75", "crop_50", "crop_25",
         "rotation_3", "rotation_5", "gaussian_blur_1", "gaussian_blur_2",
         "median_filter_3", "median_filter_5", "salt_pepper_005", "salt_pepper_01",
         "gaussian_noise_001", "gaussian_noise_005"]


def load(arm):
    p = os.path.join(RESULTS_DIR, "master_%s.json" % arm)
    if not os.path.exists(p):
        return None
    return json.load(open(p))


def boot_mean_ci(x, n_boot=N_BOOT, rng=None):
    """Percentile bootstrap CI for the mean of x, resampling along axis 0."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    if rng is None:
        rng = np.random.default_rng(SEED)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = x[idx].mean(axis=1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def boot_diff_ci(a, b, n_boot=N_BOOT, rng=None):
    """Paired bootstrap CI for mean(a) - mean(b). Positive -> a is WORSE."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = min(len(a), len(b))
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    a, b = a[:n], b[:n]
    if rng is None:
        rng = np.random.default_rng(SEED + 1)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    d = float(a.mean() - b.mean())
    return d, float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def pct(x):
    return "-" if not np.isfinite(x) else "%.2f%%" % (x * 100)


def verdict(lo, hi):
    """Classify a paired difference CI. Units are percentage points."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "-"
    if lo > 0 and hi > 0:
        return "M3 worse"
    if lo < 0 and hi < 0:
        return "M3 BETTER"
    return "not distinguishable"


def main():
    data = {a: load(a) for a in ARMS}
    missing = [a for a, d in data.items() if d is None]
    if missing:
        print("[warning] missing runs: %s" % ", ".join(missing))
    available = [a for a in ARMS if data[a] is not None]
    rng = np.random.default_rng(SEED)

    L = []
    L.append("# Corrected comparison table (single protocol, eval mode)")
    L.append("")
    L.append("Every row below is measured under ONE protocol: `encoder_decoder.eval()`,")
    L.append("500 COCO test images, one random message per image. Intervals are 95%")
    L.append("percentile bootstraps over IMAGES. Because the arms share the same per-image")
    L.append("message stream, arm differences are computed PAIRED, which is why those")
    L.append("intervals are much tighter than the marginal ones.")
    L.append("")

    # ---------- image quality ----------
    L.append("## Image quality (clean)")
    L.append("")
    L.append("| arm | PSNR (dB) 95% CI | SSIM 95% CI |")
    L.append("|---|---|---|")
    for arm in ["m2_raw", "m2_bch", "m3"]:
        if arm not in available:
            continue
        q = data[arm]["quality"]
        p_m, p_lo, p_hi = boot_mean_ci(q["psnr"], rng=rng)
        s_m, s_lo, s_hi = boot_mean_ci(q["ssim"], rng=rng)
        L.append("| %s | %.2f [%.2f, %.2f] | %.4f [%.4f, %.4f] |"
                 % (ARMS[arm], p_m, p_lo, p_hi, s_m, s_lo, s_hi))
    if {"m2_raw", "m3"} <= set(available):
        pm2 = np.array(data["m2_raw"]["quality"]["psnr"])
        pm3 = np.array(data["m3"]["quality"]["psnr"])
        d, lo, hi = boot_diff_ci(pm3, pm2, rng=rng)
        L.append("")
        L.append("Earlier comparison: PSNR 32.44 dB -> 37.23 dB, +4.8 dB in favour of M3.")
        L.append("Measured under one protocol: **%+.2f dB [%.2f, %.2f]**."
                 % (d, lo, hi))
    L.append("")

    # ---------- main BER table ----------
    L.append("## Robustness BER by arm")
    L.append("")
    L.append("| attack | M2 raw 64b 95%CI | M2+BCH corr 36b 95%CI | M3 corr 36b 95%CI | M3 vs M2+BCH (pp) | verdict |")
    L.append("|---|---|---|---|---|---|")
    rows = []
    for atk in ORDER:
        present = [a for a in available
                   if atk in data[a]["attacks"] and data[a]["attacks"][atk]["image_raw"]]
        if not present:
            continue
        cells, vals = [], {}
        for arm in ["m2_raw", "m2_bch", "m3"]:
            if arm not in present:
                cells.append("-")
                continue
            rec = data[arm]["attacks"][atk]
            vec = rec["image_corr"] if arm in ("m2_bch", "m3") else rec["image_raw"]
            vec = np.asarray(vec, dtype=float)
            vals[arm] = vec
            m, lo, hi = boot_mean_ci(vec, rng=rng)
            cells.append("%.2f%% [%.2f, %.2f]" % (m * 100, lo * 100, hi * 100))
        if "m3" in vals and "m2_bch" in vals:
            d, lo, hi = boot_diff_ci(vals["m3"], vals["m2_bch"], rng=rng)
            cells.append("%+.2f [%+.2f, %+.2f]" % (d * 100, lo * 100, hi * 100))
            cells.append(verdict(lo * 100, hi * 100))
        else:
            cells.append("-")
            cells.append("-")
        L.append("| %s | %s |" % (atk, " | ".join(cells)))
        rows.append((atk, vals))
    L.append("")

    # ---------- payload fairness ----------
    if "m2_raw" in available:
        L.append("## Payload fairness inside the M2 raw arm")
        L.append("")
        L.append("Same run, restrict M2's own bit errors to the 36 positions that carry")
        L.append("M3's payload. If these match, the comparison does not hinge on payload")
        L.append("accounting.")
        L.append("")
        L.append("| attack | M2 full 64b | M2 same 36 positions | shift (pp) |")
        L.append("|---|---:|---:|---:|")
        for atk in ORDER:
            rec = data["m2_raw"]["attacks"].get(atk)
            if not rec or not rec["image_raw"]:
                continue
            full = np.asarray(rec["image_raw"], float)
            sub = np.asarray(rec["image_sub36"], float)
            if not np.isfinite(sub).any():
                continue
            L.append("| %s | %.2f%% | %.2f%% | %+.2f |"
                     % (atk, full.mean() * 100, sub.mean() * 100,
                        (sub.mean() - full.mean()) * 100))
        L.append("")

    # ---------- earlier log vs this measurement ----------
    L.append("## Earlier numbers (mixed BN modes) vs this measurement (eval mode)")
    L.append("")
    L.append("| metric | earlier M2 | remeasured M2 (eval) | earlier M3 | remeasured M3 (eval) |")
    L.append("|---|---:|---:|---:|---:|")
    if "m2_raw" in available:
        q = data["m2_raw"]["quality"]
        L.append("| PSNR clean | 32.44 dB | %.2f dB | 37.23 dB | %s |"
                 % (float(np.mean(q["psnr"])),
                    "%.2f dB" % float(np.mean(data["m3"]["quality"]["psnr"]))
                    if "m3" in available else "-"))
    for key in ["jpeg_q50", "jpeg_q70", "rotation_5", "salt_pepper_01",
                "gaussian_blur_2", "median_filter_5", "crop_75"]:
        pub_m2, pub_m3 = EARLIER[key]
        m2v = "-"
        if "m2_raw" in available and key in data["m2_raw"]["attacks"]:
            m2v = "%.2f%%" % (100 * np.mean(data["m2_raw"]["attacks"][key]["image_raw"]))
        m3v = "-"
        if "m3" in available and key in data["m3"]["attacks"]:
            v = np.asarray(data["m3"]["attacks"][key]["image_corr"], float)
            m3v = "%.2f%%" % (100 * v.mean()) if len(v) else "-"
        L.append("| %s | %.2f%% | %s | %.2f%% | %s |" % (key, pub_m2, m2v, pub_m3, m3v))
    L.append("")

    out = os.path.join(RESULTS_DIR, "corrected_tables.md")
    open(out, "w", encoding="utf-8").write("\n".join(L))
    print("[saved] %s" % out)
    print("")
    print("\n".join(L))


if __name__ == "__main__":
    main()
