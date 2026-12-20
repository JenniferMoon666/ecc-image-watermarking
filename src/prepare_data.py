"""Download the COCO 2017 validation set and split it into train/validation/test.

All reported numbers use a 5,000-image subset of COCO 2017 val (128x128 crops
at training time), split deterministically with ``random.Random(42)``:

    train       4,000 images
    validation    500 images
    test          500 images   <- every reported number uses these 500 images

The images themselves are not redistributed here (about 790 MB). Run this
script once; it writes to ``datasets/`` (or ``$WM_DATA_DIR``).
"""
import os
import random
import shutil
import sys
import urllib.request
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DATA_DIR

DST = str(DATA_DIR)
ZIP_PATH = os.path.join(os.path.dirname(DST), "val2017.zip")
URL = "http://images.cocodataset.org/zips/val2017.zip"

SPLIT = {"train": 4000, "validation": 500, "test": 500}  # total = 5000


def download_progress(url, path):
    """Download with progress bar."""
    def report(block, total, size):
        downloaded = block * size / (1024 * 1024)
        total_mb = total * size / (1024 * 1024) if total > 0 else 0
        if total > 0:
            pct = min(block * size / (total * size) * 100, 100)
            print(f"\r  Downloading: {downloaded:.0f}/{total_mb:.0f} MB ({pct:.0f}%)", end="")
        else:
            print(f"\r  Downloading: {downloaded:.0f} MB ...", end="")

    print(f"Downloading COCO 2017 val from:\n  {url}")
    urllib.request.urlretrieve(url, path, reporthook=report)
    print()


def extract_and_split(zip_path, dst, split):
    """Extract the zip and split the images into train/validation/test."""
    extract_dir = os.path.join(os.path.dirname(dst), "val2017_extracted")
    os.makedirs(extract_dir, exist_ok=True)

    print(f"\nExtracting {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    src_dir = os.path.join(extract_dir, "val2017")
    all_images = sorted([f for f in os.listdir(src_dir)
                         if f.lower().endswith((".jpg", ".jpeg", ".png"))])
    total = len(all_images)
    print(f"  Found {total} images")

    # Shuffle deterministically
    rng = random.Random(42)
    rng.shuffle(all_images)

    os.makedirs(os.path.join(dst, "train"), exist_ok=True)
    os.makedirs(os.path.join(dst, "validation"), exist_ok=True)
    os.makedirs(os.path.join(dst, "test"), exist_ok=True)

    idx = 0
    for folder, count in split.items():
        for f in all_images[idx:idx + count]:
            shutil.copy2(os.path.join(src_dir, f), os.path.join(dst, folder, f))
        print(f"  {folder}: {count} images -> datasets/{folder}/")
        idx += count

    # Any leftover images join the training split
    for f in all_images[idx:]:
        shutil.copy2(os.path.join(src_dir, f), os.path.join(dst, "train", f))
    remaining = total - idx
    if remaining > 0:
        print(f"  train (extra): {remaining} images -> datasets/train/")

    shutil.rmtree(extract_dir)


def main():
    print("=" * 56)
    print("COCO 2017 data preparation")
    print("=" * 56)

    if os.path.exists(DST) and len(os.listdir(os.path.join(DST, "train"))) > 0:
        cnt = sum(len(os.listdir(os.path.join(DST, d))) for d in ["train", "validation", "test"])
        print(f"Dataset already present ({cnt} images), skipping download.")
        print(f"  Delete {DST} to rebuild it.")
        return

    if not os.path.exists(ZIP_PATH):
        download_progress(URL, ZIP_PATH)
    else:
        print("ZIP already present, skipping download.")

    extract_and_split(ZIP_PATH, DST, SPLIT)

    os.remove(ZIP_PATH)
    print(f"\nDone. Dataset saved to: {DST}")
    print(f"  train:      {len(os.listdir(os.path.join(DST, 'train')))}")
    print(f"  validation: {len(os.listdir(os.path.join(DST, 'validation')))}")
    print(f"  test:       {len(os.listdir(os.path.join(DST, 'test')))}")
    print("\nNext: python src/train.py")


if __name__ == "__main__":
    main()
