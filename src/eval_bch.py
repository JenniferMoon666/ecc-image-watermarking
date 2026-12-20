"""Post-hoc BCH(63,51,2) reference experiment.

The message is a 51-bit payload encoded to a 63-bit BCH(63,51,2) codeword
(plus one pad bit) and handed to a baseline model that was never trained with
it. Used as the "larger, stronger code" reference point; the 36-bit study in
ecc.py uses nine BCH(7,4,1) blocks instead.
"""
import os, sys, json, torch, numpy as np
from torch.utils.data import DataLoader
from galois import BCH, GF2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *
from network.Network import Network
from network.noise_layers import *
from utils.Dataloader import MBRSDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BCH63 = BCH(63, 51)
MSG_BITS_BCH63 = 51


def generate_bch63_codeword(msg_51=None):
    if msg_51 is None:
        msg_51 = np.random.randint(0, 2, MSG_BITS_BCH63).astype(int)
    codeword_63 = np.asarray(BCH63.encode(msg_51), dtype=np.float32)
    return np.concatenate([codeword_63, np.array([0], dtype=np.float32)]), msg_51


def compute_bch63_ber(msg_51, decoded_64):
    decoded_bits = np.asarray(decoded_64, dtype=int)
    raw_msg = decoded_bits[:MSG_BITS_BCH63]
    raw_ber = float(np.mean(np.asarray(msg_51, dtype=int) != raw_msg))

    try:
        corrected_msg = np.asarray(BCH63.decode(GF2(decoded_bits[:63])), dtype=int)
    except Exception:
        corrected_msg = raw_msg

    bch_ber = float(np.mean(np.asarray(msg_51, dtype=int) != corrected_msg))
    block_ok = int(np.array_equal(np.asarray(msg_51, dtype=int), corrected_msg))
    return bch_ber, raw_ber, block_ok, 1

def evaluate(model_path):
    network = Network(H, W, MESSAGE_LENGTH, TEST_NOISE_LAYERS, device, BATCH_SIZE, LR, False)
    network.load_model_ed(model_path)
    network.encoder_decoder.eval()

    test_loader = DataLoader(MBRSDataset(os.path.join(DATASET_PATH, "test"), H, W),
                             batch_size=1, shuffle=False, num_workers=0)

    attacks = {
        "clean": None,
        "jpeg_q50": JpegTest(50),
        "jpeg_q70": JpegTest(70),
        "jpeg_q90": JpegTest(90),
        "crop_75": Crop(0.75, 0.75),
        "crop_50": Crop(0.5, 0.5),
        "crop_25": Crop(0.25, 0.25),
        "gaussian_blur_1": GF(1.0),
        "gaussian_blur_2": GF(2.0),
        "median_filter_3": MF(3),
        "median_filter_5": MF(5),
        "salt_pepper_005": SP(0.05),
        "salt_pepper_01": SP(0.1),
        "gaussian_noise_001": GN(0.01),
        "gaussian_noise_005": GN(0.05),
    }

    results = {}
    for atk_name, atk_layer in attacks.items():
        if atk_layer: atk_layer.eval()
        bers_raw, bers_bch, block_oks, block_tots = [], [], [], []

        for idx, img_tensor in enumerate(test_loader):
            img = img_tensor.to(device)
            codeword_64, msg_51 = generate_bch63_codeword()
            msg = torch.from_numpy(codeword_64).unsqueeze(0).to(device)

            with torch.no_grad():
                enc = network.encoder_decoder.module.encoder(img, msg)
                enc = img + (enc - img) * STRENGTH_FACTOR
                if atk_layer:
                    attacked = atk_layer([enc, img])
                else:
                    attacked = enc
                decoded = network.encoder_decoder.module.decoder(attacked)

            decoded_bits = (decoded > 0.5).squeeze().cpu().numpy().astype(int)
            bch_ber, raw_ber, ok, total = compute_bch63_ber(msg_51, decoded_bits)

            bers_raw.append(raw_ber)
            bers_bch.append(bch_ber)
            block_oks.append(ok)
            block_tots.append(total)

            if (idx + 1) % 200 == 0:
                print(f"  {atk_name}: {idx+1}/500")

        avg_raw = np.mean(bers_raw)
        avg_bch = np.mean(bers_bch)
        avg_blocks = np.sum(block_oks) / max(np.sum(block_tots), 1)

        results[atk_name] = {
            "raw_ber": float(avg_raw),
            "bch_corrected_ber": float(avg_bch),
            "block_correction_rate": float(avg_blocks)
        }
        imp = avg_raw / avg_bch if avg_bch > 0 else float("inf")
        print(f"  {atk_name}: raw={avg_raw*100:.4f}% -> BCH={avg_bch*100:.4f}% (corr={avg_blocks*100:.0f}%, {imp:.1f}x)")

    return results

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    results = evaluate(args.model_path)

    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {args.output}")

    print("\n" + "=" * 60)
    print(f"{'Attack':20s} {'Raw BER':>10s} {'BCH BER':>10s} {'Improv':>8s}")
    print("-" * 60)
    for k, v in results.items():
        imp = v["raw_ber"] / v["bch_corrected_ber"] if v["bch_corrected_ber"] > 0 else float("inf")
        imp_str = f"{imp:.1f}x" if imp < 1000 else "∞"
        print(f"{k:20s} {v['raw_ber']*100:>8.4f}% {v['bch_corrected_ber']*100:>8.4f}% {imp_str:>8s}")
