r"""
Unified robustness evaluation: one protocol, four arms, per-image records.

Every arm is evaluated with the same code path - BatchNorm in evaluation mode,
batch size 1, one independently drawn message per image, 500 test images - so
arms differ only in the model weights and in the message coding:

    m2_raw     baseline weights, 64 random information bits, no ECC
    m2_bch     baseline weights, message = 9 x BCH(7,4) codeword carrying 36
               information bits, BCH-decoded at inference (post-hoc ECC)
    m3         ECC-trained weights (10-layer Phase-3 noise pool), 36 bits
    m3narrow   ECC-trained weights (6-layer Phase-3 noise pool, i.e. the
               baseline's pool), 36 bits

Comparing m2_bch with m3 (or m3narrow) isolates whether ECC is integrated into
training or only applied afterwards, at equal 36-bit payload and with the same
code. Comparing m2_raw with m2_bch shows what spending 28 bits on parity costs
with the weights held fixed.

Per attack the script records:
    per-image BER, so bootstrap confidence intervals can be computed over
    images (the unit of randomisation)
    for the BCH arms: a block error-count histogram and the post-correction BER
    for m2_raw: BER restricted to the same 36 payload positions (payload check)
    clean PSNR / SSIM of the encoded image against its cover

JpegTest is replaced by a numerically identical version that reuses one scratch
file instead of writing and deleting a random file for every image.

Usage:
    python analysis/master_eval.py --arm m3 --device cuda:0 --reps 3
    python analysis/master_eval.py --arm m2_bch --device cuda:0 --preset jpeg --reps 1
    python analysis/master_eval.py --arm m3 --device cuda:0 --limit 20 --reps 1 --attacks jpeg_q50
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
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torch.utils.data import DataLoader

from config import H, W, MESSAGE_LENGTH, TEST_NOISE_LAYERS
from config import STRENGTH_FACTOR, DATASET_PATH
from network.Network import Network
from network.noise_layers import Crop, GF, MF, SP, GN, Rotation
from utils.Dataloader import MBRSDataset
from ecc import encode_36_to_64, decode_64_to_36

import kornia.losses

MODEL_PATHS = {
    "m2_raw": str(CHECKPOINTS["m2"]),
    "m2_bch": str(CHECKPOINTS["m2"]),
    "m3": str(CHECKPOINTS["m3"]),
    # ECC trained with the baseline's exact Phase-3 noise pool (6 layers).
    # m2_bch vs m3narrow isolates the e2e-vs-post-hoc effect at a fixed pool;
    # m3narrow vs m3 isolates the pool effect at fixed e2e training.
    "m3narrow": str(CHECKPOINTS["m3narrow"]),
}

N_BLOCKS = 9
BLOCK_LEN = 7
CODE_BITS = 63
MSG36 = 36
BASE_SEED = 20260924

# Per-process scratch directory for the JPEG round trip.
SCRATCH = tempfile.mkdtemp(prefix="wm_jpeg_")


class SafeJpegTest(nn.Module):
    r"""Numerically identical stand-in for JpegTest that never deletes a file.

    Same PIL encode/decode round trip: uint8 conversion, save with the same
    quality and subsampling, reopen, ToTensor, Normalize(0.5, 0.5).
    """

    def __init__(self, Q, subsample=2):
        super(SafeJpegTest, self).__init__()
        self.Q = Q
        self.subsample = subsample
        self.file = os.path.join(SCRATCH, "q%d_ss%d.jpg" % (int(Q), int(subsample)))
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])

    def forward(self, image_and_cover):
        image, cover_image = image_and_cover
        shape = image.shape
        noised_image = torch.zeros_like(image)
        for i in range(shape[0]):
            single = ((image[i].clamp(-1, 1).permute(1, 2, 0) + 1) / 2 * 255) \
                .to("cpu", torch.uint8).numpy()
            im = Image.fromarray(single)
            im.save(self.file, format="JPEG", quality=self.Q, subsampling=self.subsample)
            jpeg = np.array(Image.open(self.file), dtype=np.uint8)
            noised_image[i] = self.transform(jpeg).unsqueeze(0).to(image.device)
        return noised_image


def main_attacks():
    return {
        "clean":              None,
        "jpeg_q90":           SafeJpegTest(90),
        "jpeg_q70":           SafeJpegTest(70),
        "jpeg_q50":           SafeJpegTest(50),
        "crop_75":            Crop(0.75, 0.75),
        "crop_50":            Crop(0.5, 0.5),
        "crop_25":            Crop(0.25, 0.25),
        "rotation_3":         Rotation(3),
        "rotation_5":         Rotation(5),
        "gaussian_blur_1":    GF(1.0),
        "gaussian_blur_2":    GF(2.0),
        "median_filter_3":    MF(3),
        "median_filter_5":    MF(5),
        "salt_pepper_005":    SP(0.05),
        "salt_pepper_01":     SP(0.1),
        "gaussian_noise_001": GN(0.01),
        "gaussian_noise_005": GN(0.05),
    }


def sweep_attacks(preset):
    sweeps = {
        "jpeg": [("jpeg_q%d" % q, SafeJpegTest(q)) for q in (90, 80, 70, 60, 50, 40, 30)],
        "sp":   [("sp_p%s" % str(p).replace(".", ""), SP(p))
                 for p in (0.01, 0.02, 0.05, 0.1, 0.15, 0.2)],
        "gn":   [("gn_v%s" % str(v).replace(".", ""), GN(v))
                 for v in (0.005, 0.01, 0.02, 0.05, 0.1)],
        "crop": [("crop_%s" % str(int(r * 100)), Crop(r, r))
                 for r in (0.9, 0.75, 0.5, 0.25, 0.1)],
        "rot":  [("rot_%d" % a, Rotation(a)) for a in (1, 3, 5, 10)],
        "filter": [("blur_%s" % str(s).replace(".", ""), GF(s)) for s in (1.0, 1.5, 2.0, 3.0)]
                  + [("median_%d" % k, MF(k)) for k in (3, 5, 7)],
    }
    return dict(sweeps[preset])


BCH36_IDX = [i * 7 + j for i in range(N_BLOCKS) for j in range(4)]


def build_network(arm, device):
    net = Network(H, W, MESSAGE_LENGTH, list(TEST_NOISE_LAYERS), device, 1, 1e-3, False)
    net.load_model_ed(MODEL_PATHS[arm])
    net.encoder_decoder.eval()
    return net


def make_payloads(arm, rng, pad="zero"):
    """Return (64-bit tensor payload, 36-bit truth or None).

    The same rng stream is shared across arms so the three arms are paired on
    identical underlying randomness.

    ``pad`` controls the 64th channel (index CODE_BITS) of the BCH arms, which
    carries no information. M2 was trained with that channel random, so testing
    ``zero`` (the default, used for the main results), ``one`` and ``random``
    checks whether the fixed padding value biases the comparison. The pad bit is
    never decoded, so this only changes what the frozen encoder receives.
    """
    u = rng.integers(0, 2, MSG36).astype(np.float32)
    v = rng.integers(0, 2, 64).astype(np.float32)
    if arm == "m2_raw":
        return v, None
    code = np.asarray(encode_36_to_64(u), dtype=np.float32)
    if pad == "one":
        code[CODE_BITS] = 1.0
    elif pad == "random":
        code[CODE_BITS] = float(rng.integers(0, 2))
    return code, u.astype(int)


def evaluate(arm, device_str, attacks, limit, reps, out_file, pad="zero"):
    device = torch.device(device_str)
    print("[arm]    %s" % arm)
    print("[model]  %s" % MODEL_PATHS[arm])
    print("[device] %s" % device)
    print("[reps]   %d" % reps)
    print("[pad]    %s" % pad)
    print("[attacks] %s" % ", ".join(attacks))
    sys.stdout.flush()

    net = build_network(arm, device)
    loader = DataLoader(MBRSDataset(os.path.join(DATASET_PATH, "test"), H, W),
                        batch_size=1, shuffle=False, num_workers=0)

    names = list(attacks)
    acc = {}
    for n in names:
        acc[n] = {"image_raw": [], "image_corr": [], "image_sub36": [],
                  "image_raw_reps": [], "image_corr_reps": [],
                  "hist": np.zeros(BLOCK_LEN + 1, dtype=np.int64)}
    psnrs, ssims = [], []
    t_start = time.time()
    n_img = 0

    try:
        for img_tensor in loader:
            if limit and n_img >= limit:
                break
            img = img_tensor.to(device)
            # per-image accumulators, summed over reps
            per_image = {n: {"raw": 0.0, "corr": 0.0, "sub36": 0.0, "n_rep": 0,
                             "raw_reps": [], "corr_reps": [],
                             "hist": np.zeros(BLOCK_LEN + 1, dtype=np.int64)}
                         for n in names}
            p_acc, s_acc = 0.0, 0.0

            for rep in range(reps):
                rng = np.random.default_rng(BASE_SEED + n_img * 1000 + rep)
                payload, truth36 = make_payloads(arm, rng, pad)
                msg_t = torch.Tensor(payload.reshape(1, -1)).to(device)
                with torch.no_grad():
                    enc = net.encoder_decoder.module.encoder(img, msg_t)
                    enc = img + (enc - img) * STRENGTH_FACTOR
                    p_acc += float(-kornia.losses.psnr_loss(enc, img, 2).item())
                    s_acc += float(1 - 2 * kornia.losses.ssim_loss(
                        enc, img, window_size=5, reduction="mean").item())

                    for n in names:
                        layer = attacks[n]
                        attacked = layer([enc, img]) if layer is not None else enc
                        dec = net.encoder_decoder.module.decoder(attacked)
                        bits = (dec > 0.5).squeeze().cpu().numpy().astype(int)
                        sent = payload.astype(int)
                        per_image[n]["n_rep"] += 1

                        # full 64-bit raw BER
                        err = (bits != sent).astype(np.int64)
                        per_image[n]["raw"] += float(err.mean())
                        per_image[n]["raw_reps"].append(float(err.mean()))

                        # BER restricted to the 36 message positions (BCH36_IDX),
                        # same denominator as the corrected BER. Recorded for every
                        # arm so code-bit and message-bit raw BER can be compared.
                        per_image[n]["sub36"] += float(err[BCH36_IDX].mean())

                        # BCH arms: block structure and post-correction BER
                        if truth36 is not None:
                            cb, sb = bits[:CODE_BITS], sent[:CODE_BITS]
                            ecell = (cb != sb).astype(np.int64)
                            per_image[n]["hist"] += np.bincount(
                                ecell.reshape(N_BLOCKS, BLOCK_LEN).sum(axis=1),
                                minlength=BLOCK_LEN + 1)
                            corrected, _ok, _tot = decode_64_to_36(bits)
                            per_image[n]["corr"] += float(
                                np.mean(corrected != truth36))
                            per_image[n]["corr_reps"].append(float(
                                np.mean(corrected != truth36)))

            # average the reps into one number per image
            for n in names:
                r = max(per_image[n]["n_rep"], 1)
                acc[n]["image_raw"].append(round(per_image[n]["raw"] / r, 6))
                acc[n]["image_sub36"].append(round(per_image[n]["sub36"] / r, 6))
                acc[n]["image_corr"].append(round(per_image[n]["corr"] / r, 6))
                acc[n]["image_raw_reps"].append(
                    [round(x, 6) for x in per_image[n]["raw_reps"]])
                acc[n]["image_corr_reps"].append(
                    [round(x, 6) for x in per_image[n]["corr_reps"]])
                acc[n]["hist"] += per_image[n]["hist"]
            psnrs.append(round(p_acc / reps, 4))
            ssims.append(round(s_acc / reps, 6))
            n_img += 1

            if n_img % 100 == 0:
                el = time.time() - t_start
                print("  [%s] %4d images  %.0fs elapsed  (%.1f img/s)"
                      % (arm, n_img, el, n_img / el))
                sys.stdout.flush()

    except Exception as exc:
        print("[%s] ABORTED after %d images: %r" % (arm, n_img, exc))
        sys.stdout.flush()

    print("[%s] finished %d images in %.0fs" % (arm, n_img, time.time() - t_start))
    for n in names:
        print("  [%-20s] raw=%s corr=%s" % (
            n,
            "-" if not acc[n]["image_raw"] else "%.3f%%" % (100 * np.mean(acc[n]["image_raw"])),
            "-" if not np.asarray(acc[n]["image_corr"]).any() else "%.3f%%" % (100 * np.mean(acc[n]["image_corr"]))))
    sys.stdout.flush()

    out = {
        "meta": {
            "arm": arm,
            "model": MODEL_PATHS[arm],
            "reps": reps,
            "images": n_img,
            "eval_mode": True,
            "base_seed": BASE_SEED,
            "bch36_positions": BCH36_IDX,
        },
        "quality": {"psnr": psnrs, "ssim": ssims},
        "attacks": {
            n: {
                "image_raw": acc[n]["image_raw"],
                "image_sub36": acc[n]["image_sub36"],
                "image_corr": acc[n]["image_corr"],
                "image_raw_reps": acc[n]["image_raw_reps"],
                "image_corr_reps": acc[n]["image_corr_reps"],
                "hist": [int(x) for x in acc[n]["hist"]],
            } for n in names
        },
    }
    with open(out_file, "w") as f:
        json.dump(out, f)
    print("[saved] %s" % out_file)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="m3", choices=["m2_raw", "m2_bch", "m3", "m3narrow"])
    ap.add_argument("--pad", default="zero", choices=["zero", "one", "random"],
                    help="value of the non-informative 64th channel in BCH arms")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--preset", default="main",
                    choices=["main", "jpeg", "sp", "gn", "crop", "rot", "filter"])
    ap.add_argument("--attacks", nargs="*", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA not available, falling back to CPU")
        args.device = "cpu"

    if args.attacks:
        pool = main_attacks()
        attacks = {n: pool[n] for n in args.attacks if n in pool}
    elif args.preset == "main":
        attacks = main_attacks()
    else:
        attacks = sweep_attacks(args.preset)

    here = RESULTS_DIR
    suffix = "" if args.preset == "main" else "_%s" % args.preset
    if args.pad != "zero":
        suffix += "_pad%s" % args.pad
    out_file = args.out or os.path.join(here, "master_%s%s.json" % (args.arm, suffix))
    evaluate(args.arm, args.device, attacks, args.limit, args.reps, out_file,
             pad=args.pad)


if __name__ == "__main__":
    main()
