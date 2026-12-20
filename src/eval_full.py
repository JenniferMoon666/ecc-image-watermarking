"""17-attack evaluation of an end-to-end BCH(7,4) model.

A 36-bit message is BCH-encoded into a 64-bit codeword before embedding; at
decode time each 7-bit block is BCH-decoded (up to one bit error per block).
Reports raw BER (before correction) and corrected BER (36 message bits).
"""
import os, sys, json, torch, numpy as np
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *
from network.Network import Network
from network.noise_layers import *
from utils.Dataloader import MBRSDataset
from ecc import generate_bch_codeword, compute_bch_ber, MSG_BITS
import kornia.losses

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def evaluate(model_path):
    network = Network(H, W, MESSAGE_LENGTH, TEST_NOISE_LAYERS, device, BATCH_SIZE, LR, False)
    network.load_model_ed(model_path)
    network.encoder_decoder.eval()

    loader = DataLoader(MBRSDataset(os.path.join(DATASET_PATH, "test"), H, W),
                        batch_size=1, shuffle=False, num_workers=0)

    # All 17 attacks
    attacks = {
        "clean": None,
        "jpeg_q50": JpegTest(50), "jpeg_q70": JpegTest(70), "jpeg_q90": JpegTest(90),
        "crop_75": Crop(0.75, 0.75), "crop_50": Crop(0.5, 0.5), "crop_25": Crop(0.25, 0.25),
        "rotation_3": Rotation(3), "rotation_5": Rotation(5),
        "gaussian_blur_1": GF(1.0), "gaussian_blur_2": GF(2.0),
        "gaussian_noise_001": GN(0.01), "gaussian_noise_005": GN(0.05),
        "median_filter_3": MF(3), "median_filter_5": MF(5),
        "salt_pepper_005": SP(0.05), "salt_pepper_01": SP(0.1),
    }

    results = {}
    for atk_name, atk_layer in attacks.items():
        if atk_layer: atk_layer.eval()
        bers_raw, bers_bch, n_total = [], [], 0
        clean_psnrs = []

        for idx, img_tensor in enumerate(loader):
            img = img_tensor.to(device)
            codeword_64, msg_36 = generate_bch_codeword()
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
            bch_ber, raw_ber, ok, total = compute_bch_ber(msg_36, decoded_bits)

            bers_raw.append(raw_ber)
            bers_bch.append(bch_ber)
            n_total += total

            if atk_name == "clean":
                psnr = -kornia.losses.psnr_loss(enc, img, 2).item()
                clean_psnrs.append(psnr)

            if (idx + 1) % 200 == 0:
                print(f"  {atk_name}: {idx+1}/500")

        avg_raw = float(np.mean(bers_raw))
        avg_bch = float(np.mean(bers_bch))
        results[atk_name] = {"raw_ber": avg_raw, "bch_corrected_ber": avg_bch}

        imp = avg_raw / avg_bch if avg_bch > 0 else float("inf")
        print(f"  {atk_name:20s} raw={avg_raw*100:.4f}%  BCH={avg_bch*100:.4f}%  ({imp:.1f}x)")

    if clean_psnrs:
        results["clean_psnr"] = float(np.mean(clean_psnrs))
        print(f"  Clean PSNR = {np.mean(clean_psnrs):.2f} dB")

    return results

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to a checkpoint, e.g. checkpoints/m3.pth")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    results = evaluate(args.model_path)

    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved to {args.output}")
