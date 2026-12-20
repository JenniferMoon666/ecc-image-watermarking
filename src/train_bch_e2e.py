"""BCH(7,4,1) End-to-End Training.

36-bit original message -> BCH(7,4) x 9 blocks = 63-bit codeword + 1 padding
= 64-bit embedding. The model still embeds 64 bits (MESSAGE_LENGTH=64), but
those bits are BCH codewords. At decode time, BCH decoding corrects up to one
bit error per 7-bit block.

--schedule full    Phase-3 pool of ten layers (default; M3)
--schedule narrow  Phase-3 pool of six layers, M2's pool (M3-narrow)
"""
import argparse
import os, sys, time, json, random, torch, numpy as np
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *
from network.Network import Network
from utils.Dataloader import MBRSDataset
from ecc import generate_bch_codeword, decode_64_to_36, compute_bch_ber, MSG_BITS
import kornia.losses

RUN_NAME = "bch_e2e"

def main(args):
    global CURRICULUM_SCHEDULE
    CURRICULUM_SCHEDULE = SCHEDULES[args.schedule]

    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{PROJECT_NAME} {RUN_NAME} ({args.schedule})] Device: {device}")
    if torch.cuda.is_available():
        print(f"           GPU: {torch.cuda.get_device_name(0)}")

    timestamp = time.strftime("%Y_%m_%d__%H_%M_%S", time.localtime())
    result_folder = os.path.join(RESULTS_DIR, f"{PROJECT_NAME}_{RUN_NAME}_{args.schedule}_train_{timestamp}")
    os.makedirs(os.path.join(result_folder, "models"), exist_ok=True)
    os.makedirs(os.path.join(result_folder, "images"), exist_ok=True)

    cfg = {k: v for k, v in globals().items()
           if k.isupper() and not k.startswith("_") and not callable(v)}
    cfg["schedule"] = args.schedule
    with open(os.path.join(result_folder, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2, default=str)

    # Network (MESSAGE_LENGTH=64 unchanged)
    network = Network(H, W, MESSAGE_LENGTH, TRAIN_NOISE_LAYERS,
                      device, BATCH_SIZE, LR, WITH_DIFFUSION, ONLY_DECODER)

    # Data
    train_loader = DataLoader(
        MBRSDataset(os.path.join(DATASET_PATH, "train"), H, W),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(
        MBRSDataset(os.path.join(DATASET_PATH, "validation"), H, W),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    # Curriculum schedule
    current_noise_idx = 0
    def get_noise_for_epoch(ep):
        idx = 0
        for i, (start_ep, cfg) in enumerate(CURRICULUM_SCHEDULE):
            if ep >= start_ep:
                idx = i
        return CURRICULUM_SCHEDULE[idx][1], idx

    phase_names = [
        f"Phase 1 (e0-{CURRICULUM_SCHEDULE[1][0]-1}):  JPEG only",
        f"Phase 2 (e{CURRICULUM_SCHEDULE[1][0]}-{CURRICULUM_SCHEDULE[2][0]-1}): +Crop",
        f"Phase 3 (e{CURRICULUM_SCHEDULE[2][0]}-{EPOCHS-1}): +Rotation",
    ]
    print(f"\nTraining for {EPOCHS} epochs with BCH(7,4) end-to-end encoding...\n")
    for p in phase_names:
        print(f"  {p}")
    print()

    for epoch in range(EPOCHS):
        t0 = time.time()

        # ── Curriculum switch ──
        new_cfg, new_idx = get_noise_for_epoch(epoch)
        if new_idx != current_noise_idx:
            print(f"  >>> Curriculum phase change at epoch {epoch}: {new_cfg}")
            current_noise_idx = new_idx
            network.encoder_decoder.module.update_noise([new_cfg])

        # ── Train ──
        train_result = {k: 0.0 for k in [
            "error_rate", "psnr", "ssim", "g_loss",
            "g_loss_on_discriminator", "g_loss_on_encoder", "g_loss_on_decoder",
            "d_cover_loss", "d_encoded_loss"]}
        n_train = 0
        for images in train_loader:
            image = images.to(device)
            bs = image.shape[0]
            # Generate BCH-encoded messages: 36-bit original → 64-bit codeword
            msgs_36 = [generate_bch_codeword() for _ in range(bs)]
            msg = torch.from_numpy(np.stack([m[0] for m in msgs_36])).to(device)
            res = network.train(image, msg) if not ONLY_DECODER else network.train_only_decoder(image, msg)
            for k in train_result:
                v = res[k]
                train_result[k] += float(v) if not isinstance(v, torch.Tensor) else v.item()
            n_train += 1
        for k in train_result: train_result[k] /= n_train

        # ── Validate (with BCH decoding for BER) ──
        val_ber_bch, val_ber_raw, val_psnr, val_ssim = 0.0, 0.0, 0.0, 0.0
        n_val = 0
        network.encoder_decoder.eval()
        network.discriminator.eval()
        with torch.no_grad():
            for images in val_loader:
                image = images.to(device)
                bs = image.shape[0]
                msgs_36 = [generate_bch_codeword() for _ in range(bs)]
                msg = torch.from_numpy(np.stack([m[0] for m in msgs_36])).to(device)
                msg_36_orig = np.stack([m[1] for m in msgs_36])

                encoded = network.encoder_decoder.module.encoder(image, msg)
                encoded = image + (encoded - image) * STRENGTH_FACTOR
                noised = network.encoder_decoder.module.noise([encoded, image])
                decoded = network.encoder_decoder.module.decoder(noised)
                decoded_bits = (decoded > 0.5).cpu().numpy().astype(int)

                # BCH decode each sample
                for b in range(bs):
                    bch_ber, raw_ber, _, _ = compute_bch_ber(msg_36_orig[b], decoded_bits[b])
                    val_ber_bch += bch_ber
                    val_ber_raw += raw_ber

                psnr = -kornia.losses.psnr_loss(encoded, image, 2).item()
                ssim = 1 - 2 * kornia.losses.ssim_loss(encoded, image, window_size=5, reduction="mean").item()
                val_psnr += psnr
                val_ssim += ssim
                n_val += bs

        val_ber_bch /= n_val if n_val else 1
        val_ber_raw /= n_val if n_val else 1
        val_psnr /= n_val if n_val else 1
        val_ssim /= n_val if n_val else 1

        wall = time.time() - t0

        line = (f"E{epoch:3d} | TRAIN BER={train_result['error_rate']:.4f} "
                f"PSNR={train_result['psnr']:.2f} SSIM={train_result['ssim']:.4f} | "
                f"VAL BER(bch)={val_ber_bch:.6f} RAW={val_ber_raw:.6f} "
                f"PSNR={val_psnr:.2f} SSIM={val_ssim:.4f} | {wall:.0f}s")
        print(line)
        with open(os.path.join(result_folder, "log.txt"), "a", encoding="utf-8") as f:
            f.write(line + "\n")

        if epoch % 20 == 0 or epoch == EPOCHS - 1:
            ec_path = os.path.join(result_folder, "models", f"EC_{epoch}.pth")
            d_path = os.path.join(result_folder, "models", f"D_{epoch}.pth")
            network.save_model(ec_path, d_path)
            print(f"  -> Saved {ec_path}")

    print("\nTraining complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--schedule", choices=sorted(SCHEDULES), default="full",
                        help="Phase-3 noise pool: full (10 layers, M3) or narrow (6 layers, M3-narrow)")
    main(parser.parse_args())
