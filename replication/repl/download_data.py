#!/usr/bin/env python3
"""Download the public datasets for the Idis prompt-strategy replication.

  Waterbirds  (group_DRO release, ~490 MB)  -> <data>/waterbird_complete95_forest2water2/
  ImageNet-9  (Backgrounds Challenge, ~280 MB; only original/val is kept) -> <data>/bg_challenge/original/val/

Skips a dataset if it's already present; pass --force to re-download anyway.

Waterbirds mirrors (nlp.stanford.edu has been unreliable):
  --source auto     (default) try nlp.stanford.edu, fall back to WILDS (CodaLab) if that fails.
  --source stanford  nlp.stanford.edu only, no fallback.
  --source wilds      WILDS (CodaLab) only -- `pip install wilds` first.
  --waterbirds-url URL  skip both of the above and fetch this URL instead (e.g. an Academic
                        Torrents direct link or a HuggingFace mirror). Not verified against the
                        official release -- the metadata.csv column check below still applies.
Either way, metadata.csv is checked for the columns prepare_waterbirds.py expects
(img_id, img_filename, y, split, place) right after extraction, so a mismatched mirror fails
loudly here instead of silently downstream.

Usage:
  python -m repl.download_data
  python -m repl.download_data --data /scratch/me/data --force
  python -m repl.download_data --source wilds
  python -m repl.download_data --waterbirds-url https://example.org/mirror/waterbirds.tar.gz
"""
import argparse
import csv
import shutil
import tarfile
import urllib.request
from pathlib import Path
from urllib.error import URLError

WATERBIRDS_URL = "https://nlp.stanford.edu/data/dro/waterbird_complete95_forest2water2.tar.gz"
BG_URL = "https://github.com/MadryLab/backgrounds_challenge/releases/download/data/backgrounds_challenge_data.tar.gz"
REQUIRED_WB_COLUMNS = {"img_id", "img_filename", "y", "split", "place"}


def fetch(url: str, dest: Path):
    print(f"downloading {url}")

    def hook(block_num, block_size, total_size):
        if total_size > 0:
            pct = min(100, block_num * block_size * 100 // total_size)
            print(f"\r  {pct:3d}%", end="", flush=True)

    urllib.request.urlretrieve(url, dest, reporthook=hook)
    print()


def waterbirds_present(data: Path) -> bool:
    return (data / "waterbird_complete95_forest2water2" / "metadata.csv").exists()


def imagenet9_present(data: Path) -> bool:
    return (data / "bg_challenge" / "original" / "val").is_dir()


def verify_waterbirds_metadata(data: Path):
    meta = data / "waterbird_complete95_forest2water2" / "metadata.csv"
    with open(meta, newline="") as f:
        header = next(csv.reader(f))
    missing = REQUIRED_WB_COLUMNS - set(header)
    if missing:
        raise SystemExit(
            f"{meta} is missing column(s) {sorted(missing)} (found {header}). "
            "prepare_waterbirds.py expects img_id,img_filename,y,split,place -- "
            "this mirror doesn't match the official group_DRO release format."
        )


def fetch_waterbirds_direct(data: Path, url: str):
    archive = data / "waterbirds.tar.gz"
    fetch(url, archive)
    with tarfile.open(archive) as tf:
        tf.extractall(data, filter="data")
    archive.unlink()


def fetch_waterbirds_wilds(data: Path):
    try:
        from wilds import get_dataset
    except ImportError:
        raise SystemExit("--source wilds needs the `wilds` package -- pip install wilds")
    print("fetching Waterbirds via WILDS (CodaLab-hosted mirror)...")
    get_dataset(dataset="waterbirds", download=True, root_dir=str(data))
    # WILDS unpacks to <root_dir>/waterbirds_v<version>/, not the group_DRO folder name.
    candidates = sorted(data.glob("waterbirds_v*"))
    if not candidates:
        raise SystemExit(f"WILDS download finished but no waterbirds_v*/ directory appeared under {data}")
    target = data / "waterbird_complete95_forest2water2"
    if target.exists():
        shutil.rmtree(target)
    candidates[-1].rename(target)


def fetch_waterbirds(data: Path, source: str, waterbirds_url: str = None):
    if waterbirds_url:
        fetch_waterbirds_direct(data, waterbirds_url)
    elif source == "wilds":
        fetch_waterbirds_wilds(data)
    elif source == "stanford":
        fetch_waterbirds_direct(data, WATERBIRDS_URL)
    else:  # auto
        try:
            fetch_waterbirds_direct(data, WATERBIRDS_URL)
        except URLError as e:
            print(f"nlp.stanford.edu unreachable ({e}); falling back to WILDS...")
            fetch_waterbirds_wilds(data)
    verify_waterbirds_metadata(data)


def download(data: Path, force: bool = False, source: str = "auto", waterbirds_url: str = None):
    """Fetch whichever of the two datasets is missing under `data`. Callable directly
    (no subprocess needed) -- used both by the `download_data` CLI and by run_replication
    to auto-fetch data it finds missing."""
    data = Path(data)
    data.mkdir(parents=True, exist_ok=True)

    if force or not waterbirds_present(data):
        fetch_waterbirds(data, source, waterbirds_url)

    if force or not imagenet9_present(data):
        archive = data / "bg.tar.gz"
        fetch(BG_URL, archive)
        with tarfile.open(archive) as tf:
            members = [m for m in tf.getmembers() if m.name.startswith("bg_challenge/original")]
            tf.extractall(data, members=members, filter="data")
        archive.unlink()

    bg_val = data / "bg_challenge" / "original" / "val"
    n_wb = sum(1 for _ in (data / "waterbird_complete95_forest2water2").rglob("*.jpg"))
    n_in9 = sum(1 for p in bg_val.rglob("*") if p.is_file())
    print(f"Waterbirds images: {n_wb} (expect 11788)")
    print(f"ImageNet-9 original/val images: {n_in9} (expect 4050)")
    if n_wb != 11788 or n_in9 != 4050:
        print(
            f"WARNING: image count doesn't match the expected totals -- extraction is likely incomplete "
            f"(common when `data` is a Google Drive FUSE mount: writing ~16k small files to Drive drops "
            f"some silently). Point --data at local disk instead (e.g. /content/data on Colab) and rerun "
            f"with --force."
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data", help="output data directory (default: data)")
    ap.add_argument("--force", action="store_true", help="re-download even if already present")
    ap.add_argument("--source", choices=["auto", "stanford", "wilds"], default="auto",
                    help="Waterbirds source (default: auto, Stanford then WILDS fallback)")
    ap.add_argument("--waterbirds-url", default=None,
                    help="fetch Waterbirds from this URL instead (overrides --source)")
    args = ap.parse_args()
    download(Path(args.data), args.force, args.source, args.waterbirds_url)


if __name__ == "__main__":
    main()
