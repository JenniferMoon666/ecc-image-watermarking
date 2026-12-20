"""
Position-wise BER analysis of the 64 decoder output bits (payload fairness).

QUESTION
--------
The baseline carries 64 information bits; the BCH arms carry 36 information
bits inside a 64-bit codeword. The two numbers therefore use different payload
accounting, and a comparison could be accused of not being apples-to-apples.

WHAT THIS SCRIPT MEASURES
-------------------------
Loads the baseline checkpoint (checkpoints/m2.pth) and records, for every one
of the 64 decoder output positions, how often that position is wrong.

From the per-position error rates it reports several 36-bit accountings:
  full64    : all 64 positions
  bch36     : the EXACT subset the BCH arms use as message bits
              ecc.py maps 36 message bits into the 64-bit codeword as
              block i (i=0..8) occupying codeword bits [i*7, i*7+7), and the
              first 4 bits of each block are the message bits,
              i.e. indices [i*7 + j for i in range(9) for j in range(4)]
  first36   : the first 36 positions (naive accounting)
  random36  : 200 random 36-position subsets, mean +- std
  best36    : the 36 easiest positions (lower bound on any subset choice)
  worst36   : the 36 hardest positions (upper bound)

If bch36 ~= full64, position accounting does not explain the gap between the
baseline and the BCH arms.

Usage:
    python analysis/position_wise_ber.py --device cuda:0 --part 0
    python analysis/position_wise_ber.py --device cuda:1 --part 1
    python analysis/position_wise_ber.py --device cuda:1 --limit 20 --attacks jpeg_q50
    python analysis/position_wise_ber.py --device cpu --limit 50 --part 0
"""
import os
import sys
import json
import time
import argparse
import random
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

# ---- JPEG noise layer writes scratch .jpg files; keep them out of the repo.
JPEG_TMP = tempfile.mkdtemp(prefix="wm_jpeg_")

N_BLOCKS = 9          # ecc.py: BLOCKS = 9
MSG_PER_BLOCK = 4     # ecc.py: first 4 bits of each 7-bit block are data
BCH36_IDX = [i * 7 + j for i in range(N_BLOCKS) for j in range(MSG_PER_BLOCK)]

N_SUBSETS = 200
SEED = 2026


def build_attacks():
    return {
        "clean":             None,
        "jpeg_q50":          JpegTest(50, path=JPEG_TMP),
        "jpeg_q70":          JpegTest(70, path=JPEG_TMP),
        "jpeg_q90":          JpegTest(90, path=JPEG_TMP),
        "crop_75":           Crop(0.75, 0.75),
        "crop_50":           Crop(0.5, 0.5),
        "crop_25":           Crop(0.25, 0.25),
        "gaussian_blur_2":   GF(2.0),
        "median_filter_5":   MF(5),
        "salt_pepper_01":    SP(0.1),
        "salt_pepper_005":   SP(0.05),
        "gaussian_noise_005": GN(0.05),
        "gaussian_noise_001": GN(0.01),
        "rotation_5":        Rotation(5),
        "rotation_3":        Rotation(3),
    }


def summarize(name, per_pos_ber, n_img, rng):
    full64 = float(per_pos_ber.mean())
    bch36 = float(per_pos_ber[BCH36_IDX].mean())
    first36 = float(per_pos_ber[:36].mean())
    sub = np.array([
        per_pos_ber[rng.choice(MESSAGE_LENGTH, 36, replace=False)].mean()
        for _ in range(N_SUBSETS)
    ])
    srt = np.sort(per_pos_ber)
    return {
        "images": n_img,
        "full64_ber": full64,
        "bch36_ber": bch36,
        "first36_ber": first36,
        "random36_ber_mean": float(sub.mean()),
        "random36_ber_std": float(sub.std()),
        "best36_ber": float(srt[:36].mean()),
        "worst36_ber": float(srt[-36:].mean()),
        "per_position_ber_min": float(per_pos_ber.min()),
        "per_position_ber_max": float(per_pos_ber.max()),
        "per_position_ber_std": float(per_pos_ber.std()),
        "per_position_ber": [round(float(x), 6) for x in per_pos_ber],
    }


def run(device_str, attacks, limit, out_file):
    device = torch.device(device_str)
    model_path = CHECKPOINTS["m2"]
    print("[model]  %s" % model_path)
    print("[device] %s" % device)
    print("[jpeg scratch dir] %s" % JPEG_TMP)
    print("[bch36 positions] %s" % BCH36_IDX)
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
            print("[%-20s] SKIP (cannot build: %s)" % (name, exc))
            continue
        if layer is not None:
            layer.eval()

        # deterministic per attack: same images, same messages, same crop rects
        random.seed(SEED)      # RandomCrop in MBRSDataset
        np.random.seed(SEED)   # message bits + Crop noise layer
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)

        err_pos = np.zeros(MESSAGE_LENGTH, dtype=np.int64)
        n_img = 0
        try:
            for img_tensor in loader:
                if limit and n_img >= limit:
                    break
                img = img_tensor.to(device)
                msg = torch.Tensor(
                    np.random.choice([0, 1], (1, MESSAGE_LENGTH))).to(device)
                with torch.no_grad():
                    enc = network.encoder_decoder.module.encoder(img, msg)
                    enc = img + (enc - img) * STRENGTH_FACTOR
                    attacked = layer([enc, img]) if layer is not None else enc
                    decoded = network.encoder_decoder.module.decoder(attacked)
                bits = (decoded > 0.5).squeeze().cpu().numpy().astype(int)
                orig = msg.squeeze().cpu().numpy().astype(int)
                err_pos += (bits != orig).astype(np.int64)
                n_img += 1
        except Exception as exc:
            print("[%-20s] FAILED after %d images: %s" % (name, n_img, exc))
            sys.stdout.flush()
            continue

        rec = summarize(name, err_pos / max(n_img, 1), n_img, rng)
        out[name] = rec
        print("[%-20s] n=%3d  full64=%7.3f%%  bch36=%7.3f%%  "
              "first36=%7.3f%%  rand36=%7.3f%%+-%.3f  "
              "best36=%7.3f%%  worst36=%7.3f%%  posstd=%6.3f  (%.0fs)"
              % (name, n_img, rec["full64_ber"] * 100, rec["bch36_ber"] * 100,
                 rec["first36_ber"] * 100, rec["random36_ber_mean"] * 100,
                 rec["random36_ber_std"] * 100, rec["best36_ber"] * 100,
                 rec["worst36_ber"] * 100, rec["per_position_ber_std"] * 100,
                 time.time() - t0))
        sys.stdout.flush()

    with open(out_file, "w") as f:
        json.dump(out, f, indent=2)
    print("[saved] %s" % out_file)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:1", help="cuda:0 / cuda:1 / cpu")
    ap.add_argument("--limit", type=int, default=0,
                    help="max images, 0 = full test set (500)")
    ap.add_argument("--part", type=int, default=-1,
                    help="0 = first half of attacks, 1 = second half, -1 = all")
    ap.add_argument("--attacks", nargs="*", default=None,
                    help="explicit attack names, overrides --part")
    ap.add_argument("--out", default=None, help="output json path")
    args = ap.parse_args()

    all_names = list(build_attacks().keys())
    if args.attacks:
        names = args.attacks
    elif args.part == 0:
        names = all_names[0::2]
    elif args.part == 1:
        names = all_names[1::2]
    else:
        names = all_names

    if args.out:
        out_file = args.out
    elif args.part in (0, 1):
        out_file = os.path.join(RESULTS_DIR,
                                "position_wise_ber_part%d.json" % args.part)
    else:
        out_file = os.path.join(RESULTS_DIR, "position_wise_ber.json")

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA not available, falling back to CPU")
        args.device = "cpu"

    print("[attacks] %s" % ", ".join(names))
    run(args.device, names, args.limit, out_file)


if __name__ == "__main__":
    main()
