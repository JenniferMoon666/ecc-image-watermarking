r"""
Multi-code real-BER experiment.

At a given channel quality, the corrected BER of a code is ordered by its
correctable fraction theta = t/n (illustrated by an iid model in
`perfect_code_analysis.py`).  This script supplies the *measured* counterpart:
it feeds codewords of several BCH codes to the SAME trained model (M2) and
records the real raw and ECC-corrected BER.

Every code fits the 64-channel payload (codeword bits followed by zero padding):
    h74    9 x BCH(7,4)   = 63 bits  + 1 pad   36 info bits   theta = 14.3%
    b157   4 x BCH(15,7)  = 60 bits  + 4 pad   28 info bits   theta = 13.3%
    b3116  2 x BCH(31,16) = 62 bits  + 2 pad   32 info bits   theta =  9.7%
    b6339  1 x BCH(63,39) = 63 bits  + 1 pad   39 info bits   theta =  6.3%
    b6351  1 x BCH(63,51) = 63 bits  + 1 pad   51 info bits   theta =  3.2%

The payload size differs across codes (a code with more parity carries fewer
information bits); this is inherent to comparing codes of different rate and is
noted in the write-up.

Reuses master_eval.py for the model, attacks and JPEG round trip.  ASCII only.

Run:
    python analysis/multi_code_eval.py --device cuda:0 --reps 3
"""
import os
import sys
import json
import time
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS_DIR  # noqa: E402
import master_eval as me  # noqa: E402  (model, attacks, constants)

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from galois import BCH, GF2  # noqa: E402

from config import H, W, DATASET_PATH, STRENGTH_FACTOR  # noqa: E402
from utils.Dataloader import MBRSDataset  # noqa: E402

CODES = [
    # label, n,  k, t, blocks
    ("h74",    7,  4, 1, 9),   # theta 14.3%
    ("b157",  15,  7, 2, 4),   # theta 13.3%
    ("b3116", 31, 16, 3, 2),   # theta  9.7%
    ("b6339", 63, 39, 4, 1),   # theta  6.3%
    ("b6351", 63, 51, 2, 1),   # theta  3.2%
    ("b6318", 63, 18, 10, 1),  # theta 15.9%
]


class Code(object):
    def __init__(self, label, n, k, t, blocks):
        self.label = label
        self.n, self.k, self.t, self.blocks = n, k, t, blocks
        self.bch = BCH(n, k)
        self.msg_bits = k * blocks
        self.cw_bits = n * blocks
        self.theta = float(t) / n
        assert self.cw_bits <= 64, (label, self.cw_bits)

    def encode(self, msg):
        out = []
        for i in range(self.blocks):
            blk = msg[i * self.k:(i + 1) * self.k]
            out.extend(self.bch.encode(GF2(list(map(int, blk)))).tolist())
        return np.array(out + [0] * (64 - len(out)), dtype=np.float32)

    def decode(self, bits):
        out = []
        for i in range(self.blocks):
            blk = bits[i * self.n:(i + 1) * self.n]
            try:
                dec = self.bch.decode(GF2(list(map(int, blk))))
                out.extend(np.asarray(dec).tolist())
            except Exception:
                out.extend(list(blk[:self.k]))
        return np.array(out, dtype=int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="multi_code_eval.json")
    args = ap.parse_args()

    device = torch.device(args.device)
    print("[model] %s" % me.MODEL_PATHS["m2_raw"])
    print("[device] %s   [reps] %d" % (device, args.reps))
    sys.stdout.flush()

    net = me.build_network("m2_raw", device)          # M2 weights, eval mode
    loader = DataLoader(MBRSDataset(os.path.join(DATASET_PATH, "test"), H, W),
                        batch_size=1, shuffle=False, num_workers=0)
    attacks = me.main_attacks()
    names = list(attacks)
    codes = [Code(*c) for c in CODES]
    for c in codes:
        print("  code %-6s BCH(%d,%d) x%d  info=%d  cw=%d  theta=%.1f%%"
              % (c.label, c.n, c.k, c.blocks, c.msg_bits, c.cw_bits, 100 * c.theta))
    sys.stdout.flush()

    acc = {c.label: {n: {"raw": [], "corr": []} for n in names} for c in codes}
    n_img = 0
    t0 = time.time()
    for img_tensor in loader:
        if args.limit and n_img >= args.limit:
            break
        img = img_tensor.to(device)
        for c in codes:
            per = {n: {"raw": 0.0, "corr": 0.0} for n in names}
            for rep in range(args.reps):
                rng = np.random.default_rng(me.BASE_SEED + n_img * 1000 + rep)
                msg = rng.integers(0, 2, c.msg_bits).astype(int)
                payload = c.encode(msg)
                msg_t = torch.Tensor(payload.reshape(1, -1)).to(device)
                with torch.no_grad():
                    enc = net.encoder_decoder.module.encoder(img, msg_t)
                    enc = img + (enc - img) * STRENGTH_FACTOR
                    for n in names:
                        layer = attacks[n]
                        att = layer([enc, img]) if layer is not None else enc
                        dec = net.encoder_decoder.module.decoder(att)
                        bits = (dec > 0.5).squeeze().cpu().numpy().astype(int)
                        sent = payload.astype(int)
                        per[n]["raw"] += float((bits != sent).mean())
                        corr = c.decode(bits)
                        per[n]["corr"] += float((corr != msg).mean())
            for n in names:
                acc[c.label][n]["raw"].append(per[n]["raw"] / args.reps)
                acc[c.label][n]["corr"].append(per[n]["corr"] / args.reps)
        n_img += 1
        if n_img % 100 == 0:
            el = time.time() - t0
            print("  %4d images  %.0fs elapsed (%.2f img/s)"
                  % (n_img, el, n_img / el))
            sys.stdout.flush()

    print("[done] %d images in %.0fs" % (n_img, time.time() - t0))
    out = {
        "meta": {"model": me.MODEL_PATHS["m2_raw"], "reps": args.reps,
                 "images": n_img, "base_seed": me.BASE_SEED,
                 "codes": [{"label": c.label, "n": c.n, "k": c.k, "t": c.t,
                            "blocks": c.blocks, "info_bits": c.msg_bits,
                            "cw_bits": c.cw_bits, "theta": c.theta}
                           for c in codes]},
        "attacks": {c.label: {n: acc[c.label][n] for n in names} for c in codes},
    }
    with open(os.path.join(RESULTS_DIR, args.out), "w") as f:
        json.dump(out, f)
    print("[saved] %s" % args.out)

    # quick console summary (mean corrected BER per attack)
    for c in codes:
        print("  %-6s theta=%.1f%%  " % (c.label, 100 * c.theta)
              + " ".join("%s=%.2f" % (n, 100 * np.mean(acc[c.label][n]["corr"]))
                         for n in names))


if __name__ == "__main__":
    main()
