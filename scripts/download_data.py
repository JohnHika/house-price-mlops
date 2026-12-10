"""Download the UCI house valuation spreadsheet into data/raw/."""
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

URL = "https://archive.ics.uci.edu/static/public/477/real+estate+valuation+data+set.zip"
ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "data" / "raw" / "real_estate_valuation.xlsx"
MEMBER = "Real estate valuation data set.xlsx"


def main() -> None:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    archive = TARGET.with_suffix(".zip")
    urlretrieve(URL, archive)
    with ZipFile(archive) as bundle:
        TARGET.write_bytes(bundle.read(MEMBER))
    archive.unlink()
    print(f"Saved dataset to {TARGET}")


if __name__ == "__main__":
    main()
