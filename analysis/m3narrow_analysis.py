r"""Two-factor analysis for the M3-narrow retrain.

Arms (all at matched 36-bit payload, same BCH(7,4)x9 code):
    M2^dagger : post-hoc BCH on M2 weights         (master_m2_bch.json)
    M3-narrow : e2e BCH trained with M2's EXACT Phase-3 pool   (master_m3narrow.json)
    M3        : e2e BCH trained with the wider 10-layer pool    (master_m3.json)

Contrasts (paired over the 500 test images):
    (a) M3-narrow - M2^dagger  -> effect of integrating ECC into training,
                                  with the Phase-3 noise pool held FIXED.
    (b) M3-narrow - M3         -> effect of the Phase-3 noise pool,
                                  with e2e integration held FIXED.

A positive value means the first arm has higher corrected BER (worse).
ASCII only.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS_DIR
RNG = np.random.default_rng(20260926)
NBOOT = 20000


def load(name):
    path = os.path.join(RESULTS_DIR, name)
    if not os.path.exists(path):
        raise SystemExit("missing %s (run master_eval.py --arm %s first)"
                         % (name, name.replace("master_", "").replace(".json", "")))
    with open(path) as f:
        return json.load(f)


def corr(d, atk):
    return np.asarray(d["attacks"][atk]["image_corr"], dtype=float)


def paired(a, b):
    """Return (mean diff a-b, lo, hi) from a paired bootstrap over images."""
    n = len(a)
    idx = RNG.integers(0, n, size=(NBOOT, n))
    diffs = (a - b)[idx].mean(axis=1)
    return float(np.mean(a - b)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def fmt(d):
    return "%+.2f [%+.2f,%+.2f]" % d


def main():
    A = load("master_m2_bch.json")     # M2^dagger
    B = load("master_m3.json")         # M3
    C = load("master_m3narrow.json")   # M3-narrow

    attacks = list(A["attacks"].keys())
    print("%-22s %9s %9s %9s   %-22s %-22s" % (
        "attack", "M2dag", "M3nar", "M3", "m3nar-M2dag", "m3nar-M3"))
    print("-" * 96)
    n_a = n_b = 0
    for atk in attacks:
        a, b, c = corr(A, atk), corr(B, atk), corr(C, atk)
        ca = 100 * a.mean()
        cc = 100 * c.mean()
        cb = 100 * b.mean()
        d1 = paired(c, a)   # e2e effect at fixed pool
        d2 = paired(c, b)   # pool effect at fixed e2e
        sig1 = "" if (d1[1] <= 0 <= d1[2]) else ("  *" if d1[0] > 0 else "  +")
        sig2 = "" if (d2[1] <= 0 <= d2[2]) else ("  *" if d2[0] > 0 else "  +")
        if sig1:
            n_a += 1
        if sig2:
            n_b += 1
        print("%-22s %8.2f%% %8.2f%% %8.2f%%   %-20s %-20s" % (
            atk, ca, cc, cb,
            "%.2f [%.2f,%.2f]%s" % (d1[0], d1[1], d1[2], sig1),
            "%.2f [%.2f,%.2f]%s" % (d2[0], d2[1], d2[2], sig2)))
    print("-" * 96)
    print("(* = significantly worse for the first arm; + = significantly better)")
    print("ECC effect (m3nar-M2dag) significant on %d/%d attacks" % (n_a, len(attacks)))
    print("Pool effect (m3nar-M3)   significant on %d/%d attacks" % (n_b, len(attacks)))


if __name__ == "__main__":
    main()
