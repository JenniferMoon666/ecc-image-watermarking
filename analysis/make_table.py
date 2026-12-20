"""
Merge the per-GPU position-wise BER results with the M3 numbers from
`results/v11_eval.json` and emit the payload-fairness table.

M3 side (v11_eval.json, all 36-bit accounting):
  raw_ber            = 36 message bits read straight out of the 64-bit codeword
  bch_corrected_ber  = 36 message bits AFTER BCH decoding

M2 side (position_wise_ber_part*.json):
  full64_ber = 64 bits
  bch36_ber  = the SAME 36 structured positions M3 uses     <-- fair comparison

ASCII output only.

USAGE
-----
python analysis/make_table.py
python analysis/make_table.py -o analysis/results/fairness_table.md
"""
import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS_DIR

V11_EVAL = os.path.join(RESULTS_DIR, "v11_eval.json")

ORDER = ["jpeg_q50", "jpeg_q70", "rotation_5", "salt_pepper_01",
         "gaussian_blur_2", "median_filter_5", "crop_75",
         "jpeg_q90", "crop_50", "crop_25", "rotation_3",
         "salt_pepper_005", "gaussian_noise_005", "gaussian_noise_001", "clean"]


def load_m2():
    out = {}
    for fn in ("position_wise_ber_part0.json", "position_wise_ber_part1.json",
               "position_wise_ber.json"):
        p = os.path.join(RESULTS_DIR, fn)
        if os.path.exists(p):
            with open(p) as f:
                data = json.load(f)
            # skip stale files produced before the bch36 column existed
            good = {k: v for k, v in data.items() if "bch36_ber" in v}
            if not good:
                print("[skipped, no bch36 column] %s" % fn)
                continue
            out.update(good)
            print("[loaded] %s (%d attacks)" % (fn, len(good)))
    return out


def pct(x):
    return "n/a" if x is None else "%.3f%%" % (x * 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default=os.path.join(RESULTS_DIR, "fairness_table.md"))
    args = ap.parse_args()

    m2 = load_m2()
    with open(V11_EVAL) as f:
        m3 = json.load(f)

    names = [n for n in ORDER if n in m2 or n in m3]
    names += [n for n in m2 if n not in names]

    lines = []
    lines.append("# Payload fairness check: M2 (64-bit) vs M3 (36-bit)")
    lines.append("")
    lines.append("> **WARNING: the absolute M2 numbers in this table are NOT trustworthy.**")
    lines.append("> They came from `position_wise_ber.py`, which was later shown to disagree")
    lines.append("> with the eval-mode rerun by 2.4x-8x on the GN/SP attacks")
    lines.append("> (see `bn_mode_finding.md`). Only the *relative* comparison between")
    lines.append("> the `full64` and `bch36` columns is valid, because both are derived from")
    lines.append("> the same per-position error counts within the same run.")
    lines.append("> For quotable M2 numbers use the eval-mode `master_*.json` results.")
    lines.append("")
    lines.append("M2 columns come from re-running the M2 checkpoint with per-position")
    lines.append("error counting. **bch36** uses exactly the 36 positions that M3 treats")
    lines.append("as message bits, so it is the apples-to-apples column.")
    lines.append("")
    lines.append("| Attack | M2 full64 | M2 bch36 (fair) | M3 raw36 | M3 corrected36 | M3/M2 on bch36 |")
    lines.append("|---|---|---|---|---|---|")

    rows = []
    for n in names:
        a = m2.get(n)
        b = m3.get(n)
        if not isinstance(b, dict):
            continue
        f64 = a["full64_ber"] if a else None
        b36 = a["bch36_ber"] if a else None
        raw = b.get("raw_ber")
        cor = b.get("bch_corrected_ber")
        ratio = ""
        if b36 and b36 > 0 and cor is not None:
            ratio = "%.2fx" % (cor / b36)
        rows.append((n, f64, b36, raw, cor, ratio))
        lines.append("| %s | %s | %s | %s | %s | %s |"
                     % (n, pct(f64), pct(b36), pct(raw), pct(cor), ratio))

    lines.append("")
    lines.append("## Verdict")
    ok = 0
    tot = 0
    for n, f64, b36, raw, cor, ratio in rows:
        if f64 is None or b36 is None:
            continue
        tot += 1
        # fair comparison holds if the 36-bit accounting is within
        # 20% relative of the 64-bit accounting
        if abs(b36 - f64) <= 0.2 * max(f64, 1e-9):
            ok += 1
    lines.append("")
    lines.append("Attacks where the 36-bit accounting changes M2 by <=20%% relative: "
                 "%d / %d." % (ok, tot))
    lines.append("")
    lines.append("If this ratio is high, bit errors are spread evenly across positions,")
    lines.append("the payload accounting does NOT explain the M2/M3 gap. One sentence is")
    lines.append("then enough: \"restricting M2 to the same 36 message positions changes")
    lines.append("its BER from X% to Y%; the gap to M3 is unchanged.\"")

    txt = "\n".join(lines) + "\n"
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
