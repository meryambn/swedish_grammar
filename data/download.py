"""Download the raw data into data/raw/.

    python -m data.download

- The assignment's starter files (toy data + scripts), from a fixed commit of the
  starter repository, so every run gets exactly the same data.
- DaLAJ-GED (SuperLim 2.0, CC BY 4.0, Språkbanken): Swedish learner sentences with one
  marked error each, plus correct sentences.
- ScaLA (CC BY-SA 4.0, Alexandra Institute): acceptability data made from Universal Dependencies
  treebanks by deleting a word or swapping two neighbouring words. Swedish, Danish, Norwegian (E7).
"""

import hashlib
import urllib.request
import zipfile
from pathlib import Path

STARTER_COMMIT = "a3f4f81b16694473f528975f20939e4ca586c88a"
STARTER_URL = f"https://raw.githubusercontent.com/nicher92/swedish_correctness_classifier/{STARTER_COMMIT}/"
STARTER_FILES = [
    "data/train.jsonl",
    "data/test.jsonl",
    "data/test_labels.jsonl",
    "evaluate.py",
    "train.py",
    "predict.py",
]

DALAJ_URL = "https://svn.spraakbanken.gu.se/sb-arkiv/pub/dalaj/dalaj-ged-superlim/dalaj-ged-superlim.zip"
DALAJ_SHA256 = "7f40e1ea3ac11bb33263d1b81f4158ff9b438d3263006362247072acf95f0146"   # the version we used

SCALA_COMMIT = "890966a73ecdad5dc3d59777a162e5843e2d9e02"
SCALA_URL = f"https://huggingface.co/datasets/alexandrainst/scala/resolve/{SCALA_COMMIT}/"
SCALA_LANGUAGES = ["sv", "da", "nb", "nn"]

RAW_DIR = Path(__file__).parent / "raw"


def fetch(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"already have {dest.relative_to(RAW_DIR)}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {dest.relative_to(RAW_DIR)}")
    urllib.request.urlretrieve(url, dest)


def main() -> None:
    for name in STARTER_FILES:
        fetch(STARTER_URL + name, RAW_DIR / "starter" / name)

    dalaj_zip = RAW_DIR / "dalaj-ged-superlim.zip"
    fetch(DALAJ_URL, dalaj_zip)
    digest = hashlib.sha256(dalaj_zip.read_bytes()).hexdigest()
    if digest != DALAJ_SHA256:
        raise SystemExit(f"{dalaj_zip} has sha256 {digest}, expected {DALAJ_SHA256}: the file has changed upstream")
    with zipfile.ZipFile(dalaj_zip) as z:
        z.extractall(RAW_DIR / "dalaj")

    for lang in SCALA_LANGUAGES:
        name = f"{lang}/full_train-00000-of-00001.parquet"   # the largest split; disjoint from ScaLA test
        fetch(SCALA_URL + name, RAW_DIR / "scala" / name)


if __name__ == "__main__":
    main()
