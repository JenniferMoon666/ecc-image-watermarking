"""Shared path helpers for the analysis scripts.

Layout assumed (every path can be overridden with an environment variable):

    <repo>/src                 core training / evaluation code
    <repo>/checkpoints         m2.pth, m3.pth, m3narrow.pth
    <repo>/datasets            COCO subset (see src/prepare_data.py)
    <repo>/analysis/results    JSON results read and written by these scripts
"""
import os
import sys
from pathlib import Path

ANALYSIS_DIR = Path(__file__).resolve().parent
REPO_DIR = ANALYSIS_DIR.parent
SRC_DIR = REPO_DIR / "src"
RESULTS_DIR = ANALYSIS_DIR / "results"

CKPT_DIR = Path(os.environ.get("WM_CKPT_DIR", str(REPO_DIR / "checkpoints")))
DATA_DIR = Path(os.environ.get("WM_DATA_DIR", str(REPO_DIR / "datasets")))

CHECKPOINTS = {
    "m2": CKPT_DIR / "m2.pth",            # baseline, 64-bit message, no ECC
    "m3": CKPT_DIR / "m3.pth",            # BCH(7,4) end-to-end, full noise pool
    "m3narrow": CKPT_DIR / "m3narrow.pth",  # BCH(7,4) end-to-end, M2's noise pool
}


def add_src_to_path():
    """Make the core package importable (``import config``, ``network``, ...)."""
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))
