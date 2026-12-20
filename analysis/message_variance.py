r"""
Message-level randomness check.

Compares the single-message main-table runs (reps=1, master_<arm>.json) with
multi-message runs (reps=5, master_<arm>_r5.json), and decomposes the variance of
the per-image BER into a within-image (message-draw) part and a between-image part.
Reports both the raw 64-bit BER and the ECC-corrected BER (BCH arms only).
ASCII output only.

Run:
    python analysis/message_variance.py
"""
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS_DIR
ARMS = ["m2_raw", "m2_bch", "m3"]
R5 = 5
rng = np.random.default_rng(20260926)

METRICS = [("raw", "image_raw", "image_raw_reps"),
           ("corr", "image_corr", "image_corr_reps")]


def load(path):
    with open(path) as f:
        return json.load(f)


def boot_ci(x, n=20000):
    x = np.asarray(x, dtype=float)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    summary = {}
    for arm in ARMS:
        d1 = load(os.path.join(RESULTS_DIR, "master_%s.json" % arm))
        d5 = load(os.path.join(RESULTS_DIR, "master_%s_r5.json" % arm))
        assert d1["meta"]["reps"] == 1 and d5["meta"]["reps"] == R5
        summary[arm] = {}
        for mname, key1, key5 in METRICS:
            summary[arm][mname] = {}
            for atk in d1["attacks"]:
                r1 = np.asarray(d1["attacks"][atk][key1], dtype=float) * 100
                r5 = np.asarray(d5["attacks"][atk][key1], dtype=float) * 100
                reps = np.asarray(d5["attacks"][atk][key5], dtype=float) * 100
                if r1.size == 0:
                    continue
                within = float(reps.std(axis=1, ddof=1).mean()) if reps.ndim == 2 else float("nan")
                between = float(r5.std(ddof=1))
                lo, hi = boot_ci(r5)
                summary[arm][mname][atk] = {
                    "r1": float(r1.mean()), "r5": float(r5.mean()),
                    "delta": float(r5.mean() - r1.mean()),
                    "within_sd": within, "between_sd": between,
                    "ci_lo": lo, "ci_hi": hi}

    for mname in ("raw", "corr"):
        print("=" * 100)
        print("metric = %s BER   (reps=1 main table vs reps=5 multi-message), all in percent"
              % mname.upper())
        print("=" * 100)
        print("%-8s %-20s %8s %8s %8s | %9s %9s | %8s %8s" %
              ("arm", "attack", "r1", "r5", "delta", "within_SD", "between_SD", "CI_lo", "CI_hi"))
        for arm in ARMS:
            if not summary[arm][mname]:
                continue
            for atk, v in summary[arm][mname].items():
                print("%-8s %-20s %8.3f %8.3f %+8.3f | %9.3f %9.3f | %8.3f %8.3f" %
                      (arm, atk, v["r1"], v["r5"], v["delta"],
                       v["within_sd"], v["between_sd"], v["ci_lo"], v["ci_hi"]))
        deltas = [abs(v["delta"]) for arm in ARMS for v in summary[arm][mname].values()]
        if deltas:
            print("-> cells=%d  max|delta|=%.3f pp  median|delta|=%.3f pp"
                  % (len(deltas), max(deltas), float(np.median(deltas))))
        print()

    print("=" * 100)
    print("HEADLINE (corrected BER, jpeg_q50):  m2_bch vs m3")
    for src, tag in (("r1", "reps=1"), ("r5", "reps=5")):
        a = summary["m2_bch"]["corr"]["jpeg_q50"][src]
        b = summary["m3"]["corr"]["jpeg_q50"][src]
        print("  %-7s  m2_bch=%.3f%%  m3=%.3f%%   ratio m3/m2bch=%.2fx" % (tag, a, b, b / a))

    with open(os.path.join(RESULTS_DIR, "message_variance.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n[saved] message_variance.json")


if __name__ == "__main__":
    main()
