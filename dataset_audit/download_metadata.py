"""Download only the small, allowlisted REHAB24-6 annotation files."""

from __future__ import annotations

import hashlib
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "data" / "raw" / "rehab24_6"
BASE_URL = "https://zenodo.org/records/13305826/files/"
MAX_BYTES = 1_000_000
FILES = {
    "Segmentation.csv": "90b8fbd7445dd050bf27b17126c78fbe",
    "Segmentation.txt": "5f2a5b886c6f794f03e1a8f642738c86",
    "joints_names.txt": "3f04a37cce43086b1ea1fa49f1e4514f",
}


def download_file(name: str, expected_md5: str, destination: Path = DESTINATION) -> Path:
    """Fetch one approved annotation, enforcing a size limit and official checksum."""
    if name not in FILES or FILES[name] != expected_md5:
        raise ValueError("File is not in the approved annotation allowlist")
    path = destination / name
    if path.exists() and hashlib.md5(path.read_bytes()).hexdigest() == expected_md5:
        return path
    with urlopen(BASE_URL + name + "?download=1", timeout=30) as response:
        data = response.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError(f"{name} exceeds the annotation size limit")
    if hashlib.md5(data).hexdigest() != expected_md5:
        raise ValueError(f"Checksum mismatch for {name}")
    destination.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


if __name__ == "__main__":
    for filename, checksum in FILES.items():
        print(download_file(filename, checksum))
