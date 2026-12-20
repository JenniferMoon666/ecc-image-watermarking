"""Central configuration: paths, hyper-parameters and noise schedules.

All paths resolve relative to the repository root and can be overridden with
environment variables:

    WM_DATA_DIR   directory holding the COCO subset (default: <repo>/datasets)
    WM_CKPT_DIR   directory holding the checkpoints  (default: <repo>/checkpoints)
    WM_OUT_DIR    directory for training / evaluation outputs (default: <repo>/outputs)
"""
import os
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
REPO_DIR = SRC_DIR.parent

DATA_DIR = Path(os.environ.get("WM_DATA_DIR", str(REPO_DIR / "datasets")))
CKPT_DIR = Path(os.environ.get("WM_CKPT_DIR", str(REPO_DIR / "checkpoints")))
OUT_DIR = Path(os.environ.get("WM_OUT_DIR", str(REPO_DIR / "outputs")))

# Names kept for the training / evaluation scripts.
BASE_DIR = str(SRC_DIR)
DATASET_PATH = str(DATA_DIR)
RESULTS_DIR = str(OUT_DIR)

PROJECT_NAME = "MBRS"
H = 128
W = 128
MESSAGE_LENGTH = 64
WITH_DIFFUSION = False
ONLY_DECODER = False
STRENGTH_FACTOR = 1.0

BATCH_SIZE = 16
EPOCHS = 201
LR = 1e-3
TRAIN_CONTINUE = False
TRAIN_CONTINUE_PATH = ""
TRAIN_CONTINUE_EPOCH = 0

TRAIN_NOISE_LAYERS = [
    "Combined([JpegMask(50),Jpeg(50),Identity()])"
]

# Three-phase curriculum (phase boundaries at epochs 0 / 81 / 141).
# Phase 3 exists in two variants, which is the only difference between the
# training pools used in the study:
#   narrow - six layers  (JPEG, crop, rotation)            -> M2 baseline, M3-narrow
#   full   - ten layers  (adds Gaussian blur, median filter) -> M3
SCHEDULE_NARROW = [
    (0,   "Combined([JpegMask(50),Jpeg(50),Identity()])"),
    (81,  "Combined([JpegMask(50),Jpeg(50),Crop(0.9,0.9),Crop(0.75,0.75),Identity()])"),
    (141, "Combined([JpegMask(50),Jpeg(50),Crop(0.9,0.9),Crop(0.75,0.75),Rotation(5),Identity()])"),
]
SCHEDULE_FULL = [
    (0,   "Combined([JpegMask(50),Jpeg(50),Identity()])"),
    (81,  "Combined([JpegMask(50),Jpeg(50),Crop(0.9,0.9),Crop(0.75,0.75),Identity()])"),
    (141, "Combined([JpegMask(50),Jpeg(50),Crop(0.9,0.9),Crop(0.75,0.75),Rotation(5),GF(1.0),GF(2.0),MF(3),MF(5),Identity()])"),
]
SCHEDULES = {"full": SCHEDULE_FULL, "narrow": SCHEDULE_NARROW}

# Default schedule; train.py / train_bch_e2e.py override it from --schedule.
CURRICULUM_SCHEDULE = SCHEDULE_FULL

TEST_NOISE_LAYERS = ["JpegTest(50)"]
SAVE_IMAGES_NUMBER = 4

ROBUSTNESS_ATTACKS = {
    "jpeg_q50":            {"type": "jpeg", "quality": 50},
    "jpeg_q70":            {"type": "jpeg", "quality": 70},
    "jpeg_q90":            {"type": "jpeg", "quality": 90},
    "crop_keep_0_75":      {"type": "crop", "height_ratio": 0.75, "width_ratio": 0.75},
    "crop_keep_0_50":      {"type": "crop", "height_ratio": 0.50, "width_ratio": 0.50},
    "crop_keep_0_25":      {"type": "crop", "height_ratio": 0.25, "width_ratio": 0.25},
    "rotation_3":          {"type": "rotation", "angle": 3},
    "rotation_5":          {"type": "rotation", "angle": 5},
    "gaussian_blur_s1":    {"type": "gaussian_filter", "sigma": 1.0},
    "gaussian_blur_s2":    {"type": "gaussian_filter", "sigma": 2.0},
    "gaussian_noise_001":  {"type": "gaussian_noise", "var": 0.01},
    "gaussian_noise_005":  {"type": "gaussian_noise", "var": 0.05},
    "median_filter_k3":    {"type": "median_filter", "kernel": 3},
    "median_filter_k5":    {"type": "median_filter", "kernel": 5},
    "salt_pepper_005":     {"type": "salt_pepper", "prob": 0.05},
    "salt_pepper_01":      {"type": "salt_pepper", "prob": 0.1},
}
