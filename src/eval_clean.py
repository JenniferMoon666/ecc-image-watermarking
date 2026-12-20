"""Clean-image quality (PSNR / SSIM) of an end-to-end BCH model."""
import argparse, os, sys
import torch, numpy as np
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *
from network.Network import Network
from utils.Dataloader import MBRSDataset
from ecc import generate_bch_codeword
import kornia.losses

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main(model_path):
    network = Network(H, W, MESSAGE_LENGTH, TEST_NOISE_LAYERS, device, 1, 1e-3, False)
    network.load_model_ed(model_path)
    network.encoder_decoder.eval()

    loader = DataLoader(MBRSDataset(os.path.join(DATASET_PATH, "test"), H, W),
                        batch_size=1, shuffle=False)
    psnrs, ssims = [], []
    for img_tensor in loader:
        img = img_tensor.to(device)
        codeword, msg36 = generate_bch_codeword()
        msg = torch.from_numpy(codeword).unsqueeze(0).to(device)
        with torch.no_grad():
            enc = network.encoder_decoder.module.encoder(img, msg)
            enc = img + (enc - img) * STRENGTH_FACTOR
        psnr = -kornia.losses.psnr_loss(enc, img, 2).item()
        ssim = 1 - 2 * kornia.losses.ssim_loss(enc, img, window_size=5, reduction="mean").item()
        psnrs.append(psnr)
        ssims.append(ssim)

    print(f"Clean: PSNR={np.mean(psnrs):.2f} dB, SSIM={np.mean(ssims):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default=str(CKPT_DIR / "m3.pth"),
                        help="Checkpoint of an end-to-end BCH model")
    main(parser.parse_args().model_path)
