"""Download, load and clean the credit card fraud dataset (ULB Machine Learning Group, via Kaggle)."""
from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from . import config
from mltoolkit.utils import ensure_dir, get_logger

log = get_logger(config.PROJECT_NAME)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(force: bool = False) -> Path:
    """Fetch the zipped CSV (69 MB), verify both checksums and extract to data/raw/creditcard.csv."""
    if config.RAW_DATA.is_file() and not force:
        log.info("raw data already present: %s", config.RAW_DATA)
        return config.RAW_DATA
    ensure_dir(config.RAW_DIR)
    zpath = config.RAW_DIR / "creditcard.csv.zip"
    try:
        log.info("downloading %s", config.DATA_URL)
        with urllib.request.urlopen(config.DATA_URL, timeout=120) as r, open(zpath, "wb") as f:
            shutil.copyfileobj(r, f)
    except Exception as exc:
        raise RuntimeError(f"download failed ({exc}). Download creditcard.csv manually from "
                           f"{config.KAGGLE_URL} and place it in {config.RAW_DIR}.") from exc
    if sha256(zpath) != config.ZIP_SHA256:
        raise RuntimeError("checksum mismatch for the downloaded archive; refusing to use it")
    with zipfile.ZipFile(zpath) as z:
        z.extract("creditcard.csv", config.RAW_DIR)
    zpath.unlink()
    if sha256(config.RAW_DATA) != config.CSV_SHA256:
        log.warning("extracted CSV checksum differs from the reference file")
    return config.RAW_DATA


def load_raw(path: str | Path = config.RAW_DATA) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.data --download` or download "
                                f"creditcard.csv from {config.KAGGLE_URL}.")
    try:
        df = pd.read_csv(path)
    except Exception as exc:  # pragma: no cover - corrupt file
        raise ValueError(f"could not parse {path}: {exc}") from exc
    missing = [c for c in config.NUMERIC_FEATURES + [config.TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing expected columns: {missing}")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Validate the target and drop exact duplicate rows.

    The file holds 1,081 exact duplicates (19 of them frauds). Left in, a copy could land in the
    training set and its twin in the test set, which inflates test scores; they are removed before
    the split. No duplicate has conflicting labels.
    """
    df = df.copy()
    if not set(df[config.TARGET].unique()) <= {0, 1}:
        raise ValueError(f"{config.TARGET} must be 0/1")
    if df[config.NUMERIC_FEATURES].isna().any().any():
        raise ValueError("unexpected missing values in the feature columns")
    if (df["Amount"] < 0).any():
        raise ValueError("Amount must be non-negative")
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log.info("removed %d duplicate rows", before - len(df))
    return df


def load_dataset(path: str | Path = config.RAW_DATA) -> tuple[pd.DataFrame, pd.Series]:
    df = clean(load_raw(path))
    return df[config.NUMERIC_FEATURES].copy(), df[config.TARGET].astype(int)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download / inspect the credit card fraud dataset.")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.download:
        download(force=args.force)
    X, y = load_dataset()
    print(f"{len(X):,} transactions, {int(y.sum())} frauds ({y.mean():.4%})")
