r"""
Analysis of multi_code_eval.json.

Checks the claim that, at a given channel, the corrected BER of a code is
ordered by theta = t/n against *measured* data on the same model (M2), and
compares the measurement with the iid-model prediction
    P_fail(p) = 1 - sum_{i=0}^{t} C(n,i) p^i (1-p)^{n-i}
    corrected BER ~ kappa * P_fail
using the kappa measured in `miscorrection_model.py`.

ASCII only.

Run:
    python analysis/multi_code_analysis.py
"""
import json
import os
import sys
from math import comb

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS_DIR
KAPPA = 0.482
KAPPA_SD = 0.029


def pfail(n, t, p):
    s = 0.0
    for i in range(t + 1):
        s += comb(n, i) * (p ** i) * ((1 - p) ** (n - i))
    return 1.0 - s


def main():
    with open(os.path.join(RESULTS_DIR, "multi_code_eval.json")) as f:
        d = json.load(f)
    codes = d["meta"]["codes"]
    by = {c["label"]: c for c in codes}
    attacks = list(d["attacks"][codes[0]["label"]].keys())

    # order codes by theta descending
    order = sorted(codes, key=lambda c: -c["theta"])

    print("=" * 104)
    print("MEASURED corrected BER vs theta, per attack (same model M2, same channel)")
    print("  raw = 64-bit channel BER (%%); corr = corrected info-bit BER (%%); "
          "pred = 100*kappa*P_fail(raw)")
    print("=" * 104)
    pooled_rho, pooled_p = [], []
    for atk in attacks:
        print("\n### %s" % atk)
        print("  %-6s %6s %7s %8s %8s %9s" %
              ("code", "theta", "n/k/t", "raw", "corr", "pred"))
        th, cc = [], []
        for c in order:
            raw = 100 * np.mean(d["attacks"][c["label"]][atk]["raw"])
            corr = 100 * np.mean(d["attacks"][c["label"]][atk]["corr"])
            pred = 100 * KAPPA * pfail(c["n"], c["t"], raw / 100.0)
            print("  %-6s %5.1f%% %3d/%2d/%d %8.3f %8.3f %9.3f" %
                  (c["label"], 100 * c["theta"], c["n"], c["k"], c["t"], raw, corr, pred))
            th.append(c["theta"]); cc.append(corr)
        # only score attacks where the channel is non-trivial
        if max(cc) > 0.5:
            rho, p = spearmanr(th, cc)
            print("  -> Spearman(theta, corrected BER) = %+.3f  (p=%.4f)  "
                  "[expect strongly negative]" % (rho, p))
            pooled_rho.append(rho); pooled_p.append(p)

    print("\n" + "=" * 104)
    if pooled_rho:
        print("Spearman over %d non-trivial attacks: mean rho = %+.3f "
              "(min %+.3f, max %+.3f); #(rho<0) = %d/%d"
              % (len(pooled_rho), np.mean(pooled_rho), min(pooled_rho), max(pooled_rho),
                 sum(1 for r in pooled_rho if r < 0), len(pooled_rho)))
        print("  (a perfect theta-ordering would give rho = -1 on every attack)")

    # global check: for each attack, is corrected BER monotone decreasing in theta?
    mono = 0; tot = 0
    for atk in attacks:
        cc = [100 * np.mean(d["attacks"][c["label"]][atk]["corr"]) for c in order]
        if max(cc) > 0.5:
            tot += 1
            if all(cc[i] <= cc[i - 1] + 1e-9 for i in range(1, len(cc))):
                mono += 1
    print("Strictly monotone (corr decreasing in theta) on %d/%d non-trivial attacks"
          % (mono, tot))

    # iid prediction accuracy on the crossover region
    print("\n" + "=" * 104)
    print("iid-model check: predicted vs measured corrected BER (attacks with 2%%<raw<25%%)")
    errs = []
    for atk in attacks:
        for c in order:
            raw = 100 * np.mean(d["attacks"][c["label"]][atk]["raw"])
            corr = 100 * np.mean(d["attacks"][c["label"]][atk]["corr"])
            if 2.0 < raw < 25.0:
                pred = 100 * KAPPA * pfail(c["n"], c["t"], raw / 100.0)
                errs.append((atk, c["label"], raw, corr, pred, corr - pred))
    if errs:
        e = np.array([x[5] for x in errs])
        print("  n=%d cells; mean(measured-predicted)=%+.2f pp; "
              "median abs err=%.2f pp; max abs err=%.2f pp"
              % (len(e), e.mean(), np.median(np.abs(e)), np.abs(e).max()))


if __name__ == "__main__":
    main()
