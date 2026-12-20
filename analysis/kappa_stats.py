"""Kappa statistics for the miscorrection model (pure CPU, read-only).

Besides the mean +/- SD: OLS slope/intercept/R^2, bootstrap 95% CI for kappa
(resampling the attack x arm points), residual spread, and a test of whether
kappa tracks raw BER (it should not: it is a property of the code).
"""
import json, os
import sys
from math import comb
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS_DIR
ARMS = [("m2_bch", "M2 + post-hoc BCH"), ("m3", "M3 end-to-end BCH")]
MIN_PFAIL = 0.01
rng = np.random.default_rng(0)


def rows():
    out = []
    for arm, label in ARMS:
        d = json.load(open(os.path.join(RESULTS_DIR, "master_%s.json" % arm)))
        for atk, v in d["attacks"].items():
            hist = np.asarray(v["hist"], float)
            pfail = hist[2:].sum() / hist.sum()
            raw = float(np.mean(v["image_raw"]))
            corr = float(np.mean(v["image_corr"]))
            if pfail >= MIN_PFAIL:
                out.append((label, atk, raw, pfail, corr))
    return out


R = rows()
lab = [r[0] for r in R]; atk = [r[1] for r in R]
raw = np.array([r[2] for r in R]); pf = np.array([r[3] for r in R]); co = np.array([r[4] for r in R])
k = co / pf
n = len(k)

# --- point estimates -------------------------------------------------------
mean_ratio = float(k.mean()); sd_ratio = float(k.std(ddof=1))
# OLS: corr = a + b*pfail
b, a = np.polyfit(pf, co, 1)
pred = a + b * pf
ss_res = float(((co - pred) ** 2).sum()); ss_tot = float(((co - co.mean()) ** 2).sum())
r2 = 1 - ss_res / ss_tot
# through-origin slope (the "kappa as a single slope" reading)
b0 = float((co * pf).sum() / (pf * pf).sum())

# --- bootstrap CI ----------------------------------------------------------
B = 20000
boot_ratio = np.empty(B); boot_slope = np.empty(B)
for i in range(B):
    idx = rng.integers(0, n, n)
    boot_ratio[i] = k[idx].mean()
    bb = np.polyfit(pf[idx], co[idx], 1)[0]
    boot_slope[i] = bb
ci_ratio = np.percentile(boot_ratio, [2.5, 97.5])
ci_slope = np.percentile(boot_slope, [2.5, 97.5])

# --- does kappa track the channel? ----------------------------------------
def spearman(x, y):
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])

rho_raw = spearman(k, raw)
# OLS of kappa on raw BER
kb, ka = np.polyfit(raw, k, 1)
# split by attack family
fam = np.array([a.split("_")[0] for a in atk])
print("kappa (mean of ratios)      = %.3f +/- %.3f (SD, n=%d)" % (mean_ratio, sd_ratio, n))
print("OLS slope b (corr~pfail)    = %.3f   intercept a = %.3f   R^2 = %.4f" % (b, a, r2))
print("through-origin slope        = %.3f" % b0)
print("bootstrap 95%% CI ratio     = [%.3f, %.3f]" % tuple(ci_ratio))
print("bootstrap 95%% CI slope     = [%.3f, %.3f]" % tuple(ci_slope))
print("residual SD (corr - fit)    = %.4f (max |resid| = %.4f)" % (np.std(co - pred, ddof=2), np.abs(co - pred).max()))
print("Spearman(kappa, raw BER)    = %.3f  (slope of kappa~rawBER = %.4f)" % (rho_raw, kb))
print()
print("per-attack-family kappa:")
for f in sorted(set(fam)):
    m = fam == f
    print("  %-14s n=%d  kappa=%.3f +/- %.3f" % (f, m.sum(), k[m].mean(), k[m].std(ddof=1) if m.sum() > 1 else 0))
print()
print("full table (sorted by raw BER):")
for i in np.argsort(raw):
    print("  %-20s %-6s raw=%.2f%%  pfail=%.2f%%  corr=%.3f%%  kappa=%.3f  resid=%+.4f"
          % (lab[i], atk[i], 100 * raw[i], 100 * pf[i], 100 * co[i], k[i], co[i] - pred[i]))
