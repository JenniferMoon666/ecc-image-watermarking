r"""Clean two-factor table for the M3-narrow retrain, in percentage points.

Arms (matched 36-bit payload, same BCH(7,4)x9 code):
    M2^dagger : post-hoc BCH on frozen M2 weights        (master_m2_bch.json)
    M3-narrow : e2e BCH trained with M2's 6-layer pool    (master_m3narrow.json)
    M3        : e2e BCH trained with the wider 10-layer   (master_m3.json)

Contrasts (paired bootstrap over the 500 test images, 95% percentile):
    (a) M3-narrow - M2^dagger  -> e2e-integration effect at FIXED noise pool
    (b) M3-narrow - M3         -> noise-pool effect at FIXED e2e integration

Positive = first arm worse (higher BER). Everything printed in percentage points.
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
        raise SystemExit("missing %s" % name)
    with open(path) as f:
        return json.load(f)


def arr(d, atk, key):
    return np.asarray(d["attacks"][atk][key], dtype=float)


def paired_pp(a, b):
    """mean(a-b) in pp, with 95% CI, from a paired bootstrap over images."""
    n = len(a)
    idx = RNG.integers(0, n, size=(NBOOT, n))
    diffs = (a - b)[idx].mean(axis=1) * 100.0
    return float(np.mean(a - b) * 100.0), float(np.percentile(diffs, 2.5)), \
        float(np.percentile(diffs, 97.5))


def tag(d):
    if d[1] <= 0 <= d[2]:
        return " "
    return "*" if d[0] > 0 else "+"


def main():
    A = load("master_m2_bch.json")     # M2^dagger
    B = load("master_m3.json")         # M3
    C = load("master_m3narrow.json")   # M3-narrow

    attacks = list(A["attacks"].keys())
    hdr = ("%-20s %8s %8s %8s | %8s %8s %8s | %-18s %-18s"
           % ("attack", "M2dag", "M3nar", "M3", "raw-M2d", "raw-M3n", "raw-M3",
              "M3n-M2d (a)", "M3n-M3 (b)"))
    print(hdr)
    print("-" * len(hdr))
    na = nb = 0
    for atk in attacks:
        ca = 100 * arr(A, atk, "image_corr").mean()
        cc = 100 * arr(C, atk, "image_corr").mean()
        cb = 100 * arr(B, atk, "image_corr").mean()
        ra = 100 * arr(A, atk, "image_raw").mean()
        rc = 100 * arr(C, atk, "image_raw").mean()
        rb = 100 * arr(B, atk, "image_raw").mean()
        d1 = paired_pp(arr(C, atk, "image_corr"), arr(A, atk, "image_corr"))
        d2 = paired_pp(arr(C, atk, "image_corr"), arr(B, atk, "image_corr"))
        t1, t2 = tag(d1), tag(d2)
        if t1 != " ":
            na += 1
        if t2 != " ":
            nb += 1
        print("%-20s %7.2f%% %7.2f%% %7.2f%% | %7.2f%% %7.2f%% %7.2f%% | "
              "%+6.2f[%+5.2f,%+5.2f]%s %+6.2f[%+5.2f,%+5.2f]%s"
              % (atk, ca, cc, cb, ra, rc, rb,
                 d1[0], d1[1], d1[2], t1, d2[0], d2[1], d2[2], t2))
    print("-" * len(hdr))
    print("(* = first arm significantly WORSE; + = first arm significantly BETTER)")
    print("(a) e2e effect (M3n-M2d) significant on %d/%d attacks" % (na, len(attacks)))
    print("(b) pool effect (M3n-M3) significant on %d/%d attacks" % (nb, len(attacks)))

    # headline
    print()
    print("HEADLINE (JPEG Q50, corrected BER %):")
    print("  M2^dagger = %.2f   M3-narrow = %.2f   M3 = %.2f"
          % (100 * arr(A, "jpeg_q50", "image_corr").mean(),
             100 * arr(C, "jpeg_q50", "image_corr").mean(),
             100 * arr(B, "jpeg_q50", "image_corr").mean()))
    print("HEADLINE (JPEG Q50, raw BER %):")
    print("  M2^dagger = %.2f   M3-narrow = %.2f   M3 = %.2f"
          % (100 * arr(A, "jpeg_q50", "image_raw").mean(),
             100 * arr(C, "jpeg_q50", "image_raw").mean(),
             100 * arr(B, "jpeg_q50", "image_raw").mean()))


if __name__ == "__main__":
    main()
