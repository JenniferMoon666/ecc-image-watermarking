"""Baseline (no ECC) training: 64 random message bits, three-phase curriculum.

The Phase-3 noise pool is chosen with --schedule:
    --schedule narrow   six layers  (default; the M2 baseline)
    --schedule full     ten layers  (same pool as M3)
"""
import argparse
import os, sys, time, json, random, torch, numpy as np
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *
from network.Network import Network
from utils.Dataloader import MBRSDataset
import kornia.losses

RUN_NAME = "baseline_curriculum"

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

    # Create result folder
    timestamp = time.strftime("%Y_%m_%d__%H_%M_%S", time.localtime())
    result_folder = os.path.join(RESULTS_DIR, f"{PROJECT_NAME}_{RUN_NAME}_{args.schedule}_train_{timestamp}")
    os.makedirs(os.path.join(result_folder, "models"), exist_ok=True)
    os.makedirs(os.path.join(result_folder, "images"), exist_ok=True)

    # Save config
    cfg = {k: v for k, v in globals().items()
           if k.isupper() and not k.startswith("_") and not callable(v)}
    cfg["schedule"] = args.schedule
    with open(os.path.join(result_folder, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2, default=str)

    # Network
    network = Network(H, W, MESSAGE_LENGTH, TRAIN_NOISE_LAYERS,
                      device, BATCH_SIZE, LR, WITH_DIFFUSION, ONLY_DECODER)

    # Data
    train_loader = DataLoader(
        MBRSDataset(os.path.join(DATASET_PATH, "train"), H, W),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(
        MBRSDataset(os.path.join(DATASET_PATH, "validation"), H, W),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    # Curriculum schedule: determine current noise config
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
    print(f"\nTraining for {EPOCHS} epochs with curriculum schedule...\n")
    for p in phase_names:
        print(f"  {p}")
    print()

    for epoch in range(EPOCHS):
        t0 = time.time()

        # ── Curriculum: switch noise layer at phase boundaries ──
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
            msg = torch.Tensor(np.random.choice([0, 1], (image.shape[0], MESSAGE_LENGTH))).to(device)
            res = network.train(image, msg) if not ONLY_DECODER else network.train_only_decoder(image, msg)
            for k in train_result: train_result[k] += float(res[k]) if not isinstance(res[k], torch.Tensor) else res[k].item()
            n_train += 1
        for k in train_result: train_result[k] /= n_train

        # ── Validate ──
        val_result = {k: 0.0 for k in [
            "error_rate", "psnr", "ssim", "g_loss",
            "g_loss_on_discriminator", "g_loss_on_encoder", "g_loss_on_decoder",
            "d_cover_loss", "d_encoded_loss"]}
        n_val = 0
        network.encoder_decoder.eval()
        network.discriminator.eval()
        with torch.no_grad():
            for images in val_loader:
                image = images.to(device)
                msg = torch.Tensor(np.random.choice([0, 1], (image.shape[0], MESSAGE_LENGTH))).to(device)
                encoded = network.encoder_decoder.module.encoder(image, msg)
                encoded = image + (encoded - image) * STRENGTH_FACTOR
                noised = network.encoder_decoder.module.noise([encoded, image])
                decoded = network.encoder_decoder.module.decoder(noised)
                ber = network.decoded_message_error_rate_batch(msg, decoded)
                psnr = -kornia.losses.psnr_loss(encoded, image, 2).item()
                ssim = 1 - 2 * kornia.losses.ssim_loss(encoded, image, window_size=5, reduction="mean").item()
                val_result["error_rate"] += ber
                val_result["psnr"] += psnr
                val_result["ssim"] += ssim
                n_val += 1
        for k in val_result: val_result[k] /= n_val if n_val else 1

        wall = time.time() - t0

        # ── Log ──
        line = (f"E{epoch:3d} | TRAIN BER={train_result['error_rate']:.4f} "
                f"PSNR={train_result['psnr']:.2f} SSIM={train_result['ssim']:.4f} | "
                f"VAL BER={val_result['error_rate']:.4f} PSNR={val_result['psnr']:.2f} "
                f"SSIM={val_result['ssim']:.4f} | {wall:.0f}s")
        print(line)
        with open(os.path.join(result_folder, "log.txt"), "a") as f:
            f.write(line + "\n")

        # ── Save model at milestones ──
        if epoch % 20 == 0 or epoch == EPOCHS - 1:
            ec_path = os.path.join(result_folder, "models", f"EC_{epoch}.pth")
            d_path = os.path.join(result_folder, "models", f"D_{epoch}.pth")
            network.save_model(ec_path, d_path)
            print(f"  -> Saved {ec_path}")

    print("\nTraining complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--schedule", choices=sorted(SCHEDULES), default="narrow",
                        help="Phase-3 noise pool: narrow (6 layers, M2) or full (10 layers)")
    main(parser.parse_args())
