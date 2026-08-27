#!/usr/bin/env python3
"""Download MAG title/abstract TSV for the Streamlit paper explorer."""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import TITLEABS_URL, extract_titleabs, titleabs_path
from src.utils import load_config


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Already present: {dest}")
        return dest
    print(f"Downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    print(f"Saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    url = cfg["data"].get("titleabs_url", TITLEABS_URL)
    dest = titleabs_path(cfg["data"]["root"])
    download(url, dest)
    extracted = extract_titleabs(cfg["data"]["root"])
    if extracted is not None:
        print(f"Titles TSV: {extracted}")


if __name__ == "__main__":
    main()
