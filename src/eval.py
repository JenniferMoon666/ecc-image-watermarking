"""17-attack evaluation of a baseline (no-ECC) model.

BatchNorm is kept in evaluation mode. This matters: leaving it in training
mode with batch size 1 normalises each image by its own statistics and
inflates apparent robustness to additive noise by 2.4-6.7x
(see analysis/bn_mode_table.py).
"""
import os, sys, json, torch, numpy as np
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *
from network.Network import Network
from network.noise_layers import *
from utils.Dataloader import MBRSDataset
import kornia.losses

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@torch.no_grad()
def evaluate(model_path, H=H, W=W, msg_len=MESSAGE_LENGTH):
    """Evaluate a trained model on all robustness attacks."""
    network = Network(H, W, msg_len, TEST_NOISE_LAYERS, device, 1, 1e-3, False)
    network.load_model_ed(model_path)
    network.encoder_decoder.eval()

    test_loader = DataLoader(
        MBRSDataset(os.path.join(DATASET_PATH, "test"), H, W),
        batch_size=1, shuffle=False, num_workers=0, pin_memory=True)

    results = {}

    # ── Clean (no attack) ──
    print("Evaluating: clean ...")
    clean_ber, clean_psnr, clean_ssim = [], [], []
    for images in test_loader:
        img = images.to(device)
        msg = torch.Tensor(np.random.choice([0, 1], (1, msg_len))).to(device)
        encoded = network.encoder_decoder.module.encoder(img, msg)
        encoded = img + (encoded - img) * STRENGTH_FACTOR
        decoded = network.encoder_decoder.module.decoder(encoded)
        ber = network.decoded_message_error_rate_batch(msg, decoded)
        psnr = -kornia.losses.psnr_loss(encoded, img, 2).item()
        ssim = 1 - 2 * kornia.losses.ssim_loss(encoded, img, window_size=5, reduction="mean").item()
        clean_ber.append(ber); clean_psnr.append(psnr); clean_ssim.append(ssim)
    results["clean"] = {
        "ber": float(np.mean(clean_ber)),
        "psnr": float(np.mean(clean_psnr)),
        "ssim": float(np.mean(clean_ssim)),
    }
    print(f"  BER={results['clean']['ber']:.4f}  PSNR={results['clean']['psnr']:.2f}  SSIM={results['clean']['ssim']:.4f}")

    # ── Build attack noise layers ──
    attack_map = {}
    for name, params in ROBUSTNESS_ATTACKS.items():
        t = params["type"]
        if t == "jpeg":
            attack_map[name] = JpegTest(params["quality"])
        elif t == "crop":
            attack_map[name] = Crop(params["height_ratio"], params["width_ratio"])
        elif t == "gaussian_filter":
            attack_map[name] = GF(params["sigma"])
        elif t == "gaussian_noise":
            attack_map[name] = GN(params["var"])
        elif t == "median_filter":
            attack_map[name] = MF(params["kernel"])
        elif t == "salt_pepper":
            attack_map[name] = SP(params["prob"])
        elif t == "rotation":
            attack_map[name] = Rotation(params["angle"])
        else:
            raise ValueError(f"Unknown attack type: {t}")

    # ── Evaluate each attack ──
    for atk_name, atk_layer in attack_map.items():
        print(f"Evaluating: {atk_name} ...")
        bers = []
        for images in test_loader:
            img = images.to(device)
            msg = torch.Tensor(np.random.choice([0, 1], (1, msg_len))).to(device)
            encoded = network.encoder_decoder.module.encoder(img, msg)
            encoded = img + (encoded - img) * STRENGTH_FACTOR
            noised = atk_layer([encoded, img])
            decoded = network.encoder_decoder.module.decoder(noised)
            ber = network.decoded_message_error_rate_batch(msg, decoded)
            bers.append(ber)
        results[atk_name] = {"ber": float(np.mean(bers))}
        print(f"  BER={results[atk_name]['ber']:.4f}")

    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to a checkpoint, e.g. checkpoints/m2.pth")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path")
    args = parser.parse_args()

    results = evaluate(args.model_path)

    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {args.output}")
    else:
        print("\n" + "=" * 60)
        print(f"{'Attack':25s} | {'BER':>8s}")
        print("-" * 36)
        for k, v in results.items():
            print(f"{k:25s} | {v['ber']:.4f}")
