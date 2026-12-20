r"""
BCH(7,4) block-level error-structure analysis.

WHY THIS EXPERIMENT EXISTS
--------------------------
A binomial model predicts the benefit of BCH assuming that bit errors inside
one 7-bit block are INDEPENDENT, so
P(block correctable) = C(7,0)(1-p)^7 + C(7,1)p(1-p)^6.

That assumption is not obviously true: JPEG damages images block by block
(8x8 DCT), so errors may be CLUSTERED. If they are, the binomial model
overstates how many blocks are correctable - and the same mechanism decides
whether ECC helps at low BER and hurts at high BER.

WHAT THIS SCRIPT MEASURES
-------------------------
For each attack, over the 500-image COCO test set:

  * per-block error-count histogram   e = 0..7  (9 blocks x 500 images = 4500 obs)
  * the binomial prediction for the same histogram at the observed BER p
  * observed vs predicted fraction of CORRECTABLE blocks (e <= 1)
  * over-dispersion ratio = observed variance / 7p(1-p)
        ~1.0  -> independent, binomial model valid
        >1.0  -> clustered, BCH under-performs the theory
  * chi-square goodness-of-fit against the binomial
  * observed BCH-decoded BER vs the theoretical corrected BER

Two models are compared:
  --model e2e       checkpoints/m3.pth. Messages are real BCH(7,4) x9 codewords
                    (ecc.encode_36_to_64), 63 code bits + 1 pad.
  --model baseline  checkpoints/m2.pth. Messages are 64 random bits; the same
                    9x7 grouping is imposed purely as a control, to see whether
                    clustering is intrinsic to the channel or follows from the
                    code structure.

Usage:
    python analysis/bch_block_analysis.py --model e2e --device cuda:0
    python analysis/bch_block_analysis.py --model baseline --device cuda:0
    python analysis/bch_block_analysis.py --model all --device cuda:0
    python analysis/bch_block_analysis.py --model e2e --device cuda:0 --limit 60 --attacks jpeg_q50 salt_pepper_01
"""
import os
import sys
import json
import time
import math
import argparse
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS_DIR, CHECKPOINTS, add_src_to_path

add_src_to_path()

import torch
from torch.utils.data import DataLoader

from config import H, W, MESSAGE_LENGTH, TEST_NOISE_LAYERS
from config import STRENGTH_FACTOR, DATASET_PATH
from network.Network import Network
from network.noise_layers import JpegTest, Crop, GF, MF, SP, GN, Rotation
from utils.Dataloader import MBRSDataset
from ecc import encode_36_to_64, decode_64_to_36

JPEG_TMP = tempfile.mkdtemp(prefix="mbrs_jpeg_")

N_BLOCKS = 9
BLOCK_LEN = 7
CODE_BITS = 63          # 9 x 7, the pad bit is excluded
SEED = 2026


def build_attacks():
    return {
        "clean":              None,
        "jpeg_q50":           JpegTest(50, path=JPEG_TMP),
        "jpeg_q70":           JpegTest(70, path=JPEG_TMP),
        "jpeg_q90":           JpegTest(90, path=JPEG_TMP),
        "crop_75":            Crop(0.75, 0.75),
        "crop_50":            Crop(0.5, 0.5),
        "crop_25":            Crop(0.25, 0.25),
        "gaussian_blur_2":    GF(2.0),
        "median_filter_5":    MF(5),
        "salt_pepper_01":     SP(0.1),
        "salt_pepper_005":    SP(0.05),
        "gaussian_noise_005": GN(0.05),
        "gaussian_noise_001": GN(0.01),
    }


def binom_pmf(n, p):
    """P(k errors in an n-bit block) under independence."""
    out = np.zeros(n + 1)
    if p <= 0.0:
        out[0] = 1.0
        return out
    if p >= 1.0:
        out[n] = 1.0
        return out
    for k in range(n + 1):
        lp = (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
              + k * math.log(p) + (n - k) * math.log1p(-p))
        out[k] = math.exp(lp)
    return out


def make_message(mode):
    """Return (64-bit tensor fed to the encoder, 36-bit ground truth or None)."""
    if mode == "e2e":
        msg36 = np.random.randint(0, 2, 36).astype(np.float32)
        code = encode_36_to_64(msg36)
        return code, msg36
    msg64 = np.random.randint(0, 2, 64).astype(np.float32)
    return msg64, None


def run(mode, device_str, attacks, limit, out_file):
    device = torch.device(device_str)
    model_path = CHECKPOINTS["m3"] if mode == "e2e" else CHECKPOINTS["m2"]
    print("[mode]   %s" % mode)
    print("[model]  %s" % model_path)
    print("[device] %s" % device)
    print("[jpeg scratch dir] %s" % JPEG_TMP)
    sys.stdout.flush()

    network = Network(H, W, MESSAGE_LENGTH, TEST_NOISE_LAYERS, device, 1, 1e-3, False)
    network.load_model_ed(str(model_path))
    network.encoder_decoder.eval()

    loader = DataLoader(
        MBRSDataset(os.path.join(DATASET_PATH, "test"), H, W),
        batch_size=1, shuffle=False, num_workers=0)

    out = {}
    for name in attacks:
        t0 = time.time()
        try:
            layer = build_attacks()[name]
        except Exception as exc:
            print("[%-20s] SKIP (%s)" % (name, exc))
            continue
        if layer is not None:
            layer.eval()

        np.random.seed(SEED)
        torch.manual_seed(SEED)

        hist = np.zeros(BLOCK_LEN + 1, dtype=np.int64)
        n_blocks = 0
        n_err = 0
        n_bits = 0
        sum_corrected_ber = 0.0
        n_img = 0

        try:
            for img_tensor in loader:
                if limit and n_img >= limit:
                    break
                img = img_tensor.to(device)
                payload, msg36 = make_message(mode)
                msg_t = torch.Tensor(payload.reshape(1, -1)).to(device)
                with torch.no_grad():
                    enc = network.encoder_decoder.module.encoder(img, msg_t)
                    enc = img + (enc - img) * STRENGTH_FACTOR
                    attacked = layer([enc, img]) if layer is not None else enc
                    decoded = network.encoder_decoder.module.decoder(attacked)
                bits = (decoded > 0.5).squeeze().cpu().numpy().astype(int)
                sent = payload.astype(int)

                code_bits = bits[:CODE_BITS]
                sent_bits = sent[:CODE_BITS]
                err = (code_bits != sent_bits).astype(np.int64)
                per_block = err.reshape(N_BLOCKS, BLOCK_LEN).sum(axis=1)
                hist += np.bincount(per_block, minlength=BLOCK_LEN + 1)
                n_blocks += N_BLOCKS
                n_err += int(err.sum())
                n_bits += CODE_BITS

                if msg36 is not None:
                    corrected, _ok, _tot = decode_64_to_36(bits)
                    sum_corrected_ber += float(np.mean(corrected != msg36.astype(int)))
                n_img += 1
        except Exception as exc:
            print("[%-20s] FAILED after %d images: %s" % (name, n_img, exc))
            sys.stdout.flush()
            continue

        p = n_err / max(n_bits, 1)
        obs = hist / max(n_blocks, 1)
        pred = binom_pmf(BLOCK_LEN, p)

        obs_ok = float(obs[0] + obs[1])            # e <= 1 -> BCH(7,4) correctable
        pred_ok = float(pred[0] + pred[1])

        k = np.arange(BLOCK_LEN + 1)
        obs_mean = float((obs * k).sum())
        obs_var = float((obs * (k - obs_mean) ** 2).sum())
        binom_var = BLOCK_LEN * p * (1 - p)
        disp = obs_var / binom_var if binom_var > 1e-12 else float("nan")

        # chi-square, merging the tail so every expected cell is >= 5
        order = np.argsort(-pred)
        cells_o, cells_e, taken = [], [], 0.0
        for idx in order:
            e = pred[idx] * n_blocks
            if taken + pred[idx] < 0.95 or e < 5:
                if cells_o and (cells_e[-1] < 5 or taken + pred[idx] < 0.95):
                    cells_o[-1] += hist[idx]
                    cells_e[-1] += e
                    taken += pred[idx]
                    continue
            cells_o.append(float(hist[idx]))
            cells_e.append(float(e))
            taken += pred[idx]
        chi2 = float(sum((o - e) ** 2 / e for o, e in zip(cells_o, cells_e) if e > 0))
        dof = max(len(cells_o) - 2, 1)

        rec = {
            "images": n_img,
            "blocks": int(n_blocks),
            "raw_ber_63bit": p,
            "obs_hist": [int(x) for x in hist],
            "obs_pmf": [round(float(x), 6) for x in obs],
            "pred_pmf_binomial": [round(float(x), 6) for x in pred],
            "obs_correctable_frac": obs_ok,
            "pred_correctable_frac": pred_ok,
            "correctable_gap_pp": (obs_ok - pred_ok) * 100,
            "overdispersion": round(float(disp), 4),
            "chi2": round(chi2, 2),
            "chi2_dof": dof,
        }
        if msg36 is not None:
            theoretical = (1.0 - pred_ok) * p
            rec["observed_corrected_ber"] = sum_corrected_ber / max(n_img, 1)
            rec["theoretical_corrected_ber"] = theoretical
        out[name] = rec

        extra = ""
        if "observed_corrected_ber" in rec:
            extra = "  corrBER obs=%6.3f%% theo=%6.3f%%" % (
                rec["observed_corrected_ber"] * 100,
                rec["theoretical_corrected_ber"] * 100)
        print("[%-20s] n=%3d p=%7.3f%%  ok obs=%6.2f%% pred=%6.2f%% (gap %+6.2fpp)"
              "  disp=%5.2f  chi2=%8.1f/%d%s  (%.0fs)"
              % (name, n_img, p * 100, obs_ok * 100, pred_ok * 100,
                 rec["correctable_gap_pp"], disp, chi2, dof, extra,
                 time.time() - t0))
        sys.stdout.flush()

    with open(out_file, "w") as f:
        json.dump(out, f, indent=2)
    print("[saved] %s" % out_file)
    return out


def write_markdown(results, path):
    lines = []
    lines.append("# BCH(7,4) block error structure: observed vs binomial")
    lines.append("")
    for mode, data in results.items():
        lines.append("## model = %s" % mode)
        lines.append("")
        lines.append("| attack | raw BER (63b) | correctable obs | correctable pred | gap (pp) | over-dispersion | chi2 |")
        lines.append("|---|---|---|---|---|---|---|")
        for name, r in data.items():
            lines.append("| %s | %.3f%% | %.2f%% | %.2f%% | %+.2f | %.2f | %.1f |" % (
                name, r["raw_ber_63bit"] * 100, r["obs_correctable_frac"] * 100,
                r["pred_correctable_frac"] * 100, r["correctable_gap_pp"],
                r["overdispersion"], r["chi2"]))
        lines.append("")
        lines.append("Over-dispersion = observed variance of the per-block error count "
                     "divided by the binomial variance 7p(1-p). "
                     "1.0 = independent bits; >1 = clustered errors.")
        lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("[saved] %s" % path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="e2e", choices=["e2e", "baseline", "all"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--attacks", nargs="*", default=None)
    args = ap.parse_args()

    if args.attacks:
        names = args.attacks
    else:
        names = list(build_attacks().keys())

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA not available, falling back to CPU")
        args.device = "cpu"

    modes = ["e2e", "baseline"] if args.model == "all" else [args.model]
    here = RESULTS_DIR
    results = {}
    for m in modes:
        out_file = os.path.join(here, "bch_block_%s.json" % m)
        print("[attacks] %s" % ", ".join(names))
        results[m] = run(m, args.device, names, args.limit, out_file)

    md = os.path.join(here, "bch_block_table.md")
    write_markdown(results, md)


if __name__ == "__main__":
    main()
