"""Download the dataset once, verify it, and split it."""

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from credit.features import PROTECTED, RAW_COLUMNS
from credit.quality import COLUMNS, LABEL

URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
SHA256 = "30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933"
DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "credit.xls"
SPLIT_SEED = 42


def download() -> Path:
    """Fetch the file with normal certificate checks; refuse it if the hash is not the known one."""
    if not DATA_FILE.exists():
        with urllib.request.urlopen(URL, timeout=120) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        content = archive.read(archive.namelist()[0])
        DATA_FILE.parent.mkdir(exist_ok=True)
        DATA_FILE.write_bytes(content)
    digest = hashlib.sha256(DATA_FILE.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"unexpected data file, SHA-256 {digest}")
    return DATA_FILE


def load() -> pd.DataFrame:
    """Read the whole file with the label renamed."""
    df = pd.read_excel(download(), header=1, engine="xlrd")
    return df.rename(columns={"default payment next month": LABEL})


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop repeated rows, then cut off a stratified 20% test set."""
    df = df.drop_duplicates(subset=[c for c in COLUMNS if c != "ID"])
    dev, test = train_test_split(df, test_size=0.2, stratify=df[LABEL], random_state=SPLIT_SEED)
    return dev.reset_index(drop=True), test.reset_index(drop=True)


def raw_matrix(df: pd.DataFrame):
    """The 19 input columns. The protected attributes are left behind here."""
    assert not set(RAW_COLUMNS) & set(PROTECTED)
    return df[RAW_COLUMNS].to_numpy(dtype=float)


if __name__ == "__main__":
    data = load()
    dev_part, test_part = split(data)
    print(f"{len(data)} rows; development {len(dev_part)}, test {len(test_part)}")
