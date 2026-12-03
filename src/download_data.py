"""Download freMTPL2freq and freMTPL2sev from OpenML into data/raw/fremtpl2/.

Run from the repo root:  python -m src.download_data
"""

import urllib.request

from src.config import RAW

FILES = {
    "freMTPL2freq.pq": "https://openml.org/datasets/0004/41214/dataset_41214.pq",
    "freMTPL2sev.pq": "https://openml.org/datasets/0004/41215/dataset_41215.pq",
}

if __name__ == "__main__":
    out = RAW / "fremtpl2"
    out.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        print(f"Downloading {name} ...")
        urllib.request.urlretrieve(url, out / name)
    print(f"Saved to {out}")
