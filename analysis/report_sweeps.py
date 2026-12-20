r"""
Attack-strength sweep curves across the three arms.

Reads master_<arm>_<preset>.json written by master_eval.py --preset <preset> and
emits sweep_curves.md. Nothing is typed by hand.

    column M2 raw       = m2_raw,  raw 64-bit BER
    column M2 + BCH     = m2_bch,  post-correction 36-bit BER
    column M3 e2e       = m3,      post-correction 36-bit BER

Those three columns answer the two questions that matter at every strength:
how robust the plain model is, and how much each ECC strategy actually buys.

Pure CPU.

USAGE
-----
& "C:\Users\502\AppData\Local\Programs\Python\Python311\python.exe" report_sweeps.py
"""
import os
import sys
import json

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS_DIR
SEED = 20260924
N_BOOT = 10000

PRESETS = [
    ("jpeg", "JPEG recompression quality"),
    ("sp", "Salt-and-pepper noise probability"),
    ("gn", "Additive Gaussian noise variance"),
    ("crop", "Crop fraction retained"),
    ("rot", "Rotation angle range (deg)"),
    ("filter", "Filtering: Gaussian blur sigma / median kernel"),
]


def load(arm, preset):
    p = os.path.join(RESULTS_DIR, "master_%s_%s.json" % (arm, preset))
    return json.load(open(p)) if os.path.exists(p) else None


def paired_diff(a, b, rng, n_boot=N_BOOT):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    idx = rng.integers(0, n, size=(n_boot, n))
    d = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    return (float(a.mean() - b.mean()),
            float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))


def col(data, arm, atk, field):
    return np.asarray(data[arm]["attacks"][atk][field], float)


def main():
    rng = np.random.default_rng(SEED)
    out = []
    out.append("# Attack-strength sweeps, three arms, one protocol")
    out.append("")
    out.append("500 COCO test images, `eval()` mode, one random message per image.")
    out.append("Paired bootstrap over images for every contrast.")
    out.append("")
    out.append("Reading the columns:")
    out.append("")
    out.append("- **M2 raw** - plain 64-bit payload, no ECC. The reference channel.")
    out.append("- **M2 + BCH** - same weights, 36-bit payload, BCH applied after decoding.")
    out.append("- **M3 e2e** - 36-bit payload, BCH integrated into training.")
    out.append("- last column - paired difference M3 minus (M2 + BCH), in percentage points.")
    out.append("")

    for preset, title in PRESETS:
        d = {a: load(a, preset) for a in ("m2_raw", "m2_bch", "m3")}
        if any(v is None for v in d.values()):
            out.append("## %s  --  INCOMPLETE, re-run missing arms" % title)
            out.append("")
            continue
        attacks = list(d["m3"]["attacks"].keys())
        out.append("## %s" % title)
        out.append("")
        out.append("| setting | M2 raw 64b | M2 + BCH 36b | M3 e2e 36b | M3 - (M2+BCH) pp | verdict |")
        out.append("|---|---:|---:|---:|---:|---|")
        for atk in attacks:
            a = col(d, "m2_raw", atk, "image_raw")
            b = d["m2_bch"]["attacks"][atk]["image_corr"]
            c = d["m3"]["attacks"][atk]["image_corr"]
            bv = np.asarray(b, float)
            cv = np.asarray(c, float)
            diff, lo, hi = paired_diff(cv, bv, rng)
            if lo > 0 and hi > 0:
                v = "M3 worse"
            elif lo < 0 and hi < 0:
                v = "M3 better"
            else:
                v = "tie"
            out.append("| %s | %.2f%% | %.2f%% | %.2f%% | %+.2f [%+.2f, %+.2f] | %s |"
                       % (atk, a.mean() * 100, bv.mean() * 100, cv.mean() * 100,
                          diff * 100, lo * 100, hi * 100, v))
        out.append("")

    path = os.path.join(RESULTS_DIR, "sweep_curves.md")
    open(path, "w", encoding="utf-8").write("\n".join(out))
    print("[saved] %s" % path)


if __name__ == "__main__":
    main()
