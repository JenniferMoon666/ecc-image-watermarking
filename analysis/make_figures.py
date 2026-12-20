"""Render the summary figures used in the README from the stored result JSONs.

Reads only `analysis/results/*.json` (no model, no GPU) and writes:
    assets/ber_comparison.png
    assets/quality_comparison.png

USAGE
-----
python analysis/make_figures.py
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS_DIR, REPO_DIR

ASSETS = os.path.join(REPO_DIR, "assets")

ATTACKS = ["jpeg_q70", "jpeg_q50", "crop_50", "crop_25",
           "rotation_5", "salt_pepper_005", "salt_pepper_01",
           "gaussian_noise_005"]

LABELS = {
    "jpeg_q70": "JPEG Q70", "jpeg_q50": "JPEG Q50", "crop_50": "Crop 50%",
    "crop_25": "Crop 25%", "rotation_5": "Rotate 5\u00b0",
    "salt_pepper_005": "S&P 0.05", "salt_pepper_01": "S&P 0.1",
    "gaussian_noise_005": "Gauss 0.05",
}

ARMS = [
    ("m2_raw", "image_raw", "M2 raw (64-bit)", "#9e9e9e"),
    ("m2_bch", "image_corr", "M2 + post-hoc BCH", "#4c78a8"),
    ("m3narrow", "image_corr", "M3-narrow (e2e BCH, 6-layer)", "#54a24b"),
    ("m3", "image_corr", "M3 (e2e BCH, 10-layer)", "#e45756"),
]


def load(arm):
    with open(os.path.join(RESULTS_DIR, "master_%s.json" % arm), encoding="utf-8") as f:
        return json.load(f)


def fig_ber(data):
    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    n = len(ATTACKS)
    width = 0.2
    x = np.arange(n)
    for i, (arm, field, label, color) in enumerate(ARMS):
        vals = []
        for atk in ATTACKS:
            v = np.asarray(data[arm]["attacks"][atk][field], float)
            vals.append(v.mean() * 100)
        ax.bar(x + (i - 1.5) * width, vals, width, label=label, color=color,
               edgecolor="white", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[a] for a in ATTACKS])
    ax.set_ylabel("Corrected BER (%)")
    ax.set_title("Robustness at equal 36-bit payload (500 COCO test images, eval mode)")
    ax.legend(frameon=False, ncol=4, fontsize=9, loc="upper center",
              bbox_to_anchor=(0.5, 1.0))
    ax.set_ylim(0, max(40, ax.get_ylim()[1]))
    ax.grid(axis="y", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    out = os.path.join(ASSETS, "ber_comparison.png")
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("[saved] %s" % out)


def fig_quality(data):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    names = [a[2] for a in ARMS]
    colors = [a[3] for a in ARMS]
    for ax, metric, unit in ((axes[0], "psnr", "PSNR (dB)"),
                             (axes[1], "ssim", "SSIM")):
        means, errs = [], []
        for arm, _, _, _ in ARMS:
            v = np.asarray(data[arm]["quality"][metric], float)
            means.append(v.mean())
            errs.append(1.96 * v.std(ddof=1) / np.sqrt(len(v)))
        ax.bar(range(len(names)), means, yerr=errs, color=colors,
               capsize=4, edgecolor="white")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(["M2 raw", "M2+BCH", "M3-narrow", "M3"], fontsize=9)
        ax.set_ylabel(unit)
        ax.set_title(unit + " (mean, 95% CI)")
        if metric == "psnr":
            ax.set_ylim(30, 40)
        else:
            ax.set_ylim(0.8, 1.0)
        ax.grid(axis="y", alpha=0.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    out = os.path.join(ASSETS, "quality_comparison.png")
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("[saved] %s" % out)


def main():
    os.makedirs(ASSETS, exist_ok=True)
    data = {arm: load(arm) for arm, _, _, _ in ARMS}
    fig_ber(data)
    fig_quality(data)


if __name__ == "__main__":
    main()
