"""Effective kappa per code from multi_code_eval.json.

kappa_eff(code) = corrected_BER / P_fail(raw), with P_fail from the iid model
(see perfect_code_analysis.py).  Reported per attack and averaged over the
informative cells.  Tests the claim that kappa is the "second factor":
the more aggressive codes (perfect Hamming, large-t BCH) miscorrect more.
"""
import json
import os
import sys
from math import comb

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS_DIR

ATTACKS = ["jpeg_q50", "crop_50", "salt_pepper_005",
           "gaussian_noise_005", "crop_25"]


def p_fail(raw_pct, n, t):
    """iid block-failure probability: >= t+1 errors in n bits."""
    p = raw_pct / 100.0
    return sum(comb(n, i) * p ** i * (1 - p) ** (n - i)
               for i in range(t + 1, n + 1))


def main():
    d = json.load(open(os.path.join(RESULTS_DIR, "multi_code_eval.json")))
    print("%-9s %4s %4s %4s | %s" % ("code", "n", "k", "t",
          " ".join("%8s" % a[:8] for a in ATTACKS)))
    for c in d["meta"]["codes"]:
        n, t, lab = c["n"], c["t"], c["label"]
        ks = []
        for a in ATTACKS:
            raw = 100 * np.mean(d["attacks"][lab][a]["raw"])
            corr = 100 * np.mean(d["attacks"][lab][a]["corr"])
            pf = p_fail(raw, n, t)
            ks.append(corr / (100 * pf) if pf > 1e-6 else float("nan"))
        v = [x for x in ks if x == x and 0.01 < x < 1.5]
        print("%-9s %4d %4d %4d | %s   theta=%.1f%%  mean kappa=%.3f (n=%d)"
              % (lab, n, c["k"], t, " ".join("%8.3f" % x for x in ks),
                 100 * c["theta"], np.mean(v), len(v)))


if __name__ == "__main__":
    main()
