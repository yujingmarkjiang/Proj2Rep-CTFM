"""Fetch the acquired full/quarter-dose ACR phantom and matched 1 mm B30 images."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/raw/public/aapm_2016_acr"
SHARE = "eaw4jddb53keg1bptavvvd1sf4x3pe9h"
FILES = [
    ("provider_readme.pdf", "858370564530", 141418),
    ("images_full.zip", "854889782838", 82800536),
    ("images_quarter.zip", "853989773793", 95133026),
    ("projections_full.zip", "857579812737", 2461151771),
    ("projections_quarter.zip", "857583746021", 2533165365),
]


def fetch(record, previous):
    name, file_id, size = record
    path = OUT / name
    part = path.with_suffix(path.suffix + ".part")
    if not path.exists():
        with requests.Session() as session:
            session.mount(
                "https://",
                HTTPAdapter(
                    max_retries=Retry(total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
                ),
            )
            for attempt in range(3):
                try:
                    with session.get(
                        "https://aapm.app.box.com/index.php",
                        params={
                            "rm": "box_download_shared_file",
                            "shared_name": SHARE,
                            "file_id": "f_" + file_id,
                        },
                        stream=True,
                        timeout=(20, 120),
                    ) as r:
                        r.raise_for_status()
                        with part.open("wb") as stream:
                            for chunk in r.iter_content(2**20):
                                stream.write(chunk)
                    if part.stat().st_size != size:
                        raise OSError(f"Size mismatch for {name}")
                    break
                except (OSError, requests.RequestException):
                    if attempt == 2:
                        raise
    local = path if path.exists() else part
    if local.stat().st_size != size:
        raise OSError(f"Size mismatch for {name}")
    if name.endswith(".zip"):
        with ZipFile(local) as z:
            if z.testzip() is not None:
                raise OSError(f"Archive CRC check failed for {name}")
    with local.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if name in previous and digest != previous[name]:
        raise ValueError(f"{name}: SHA-256 differs from the verified manifest")
    if local == part:
        part.replace(path)
    print(f"Verified {name} ({size:,} bytes)", flush=True)
    return {"file": name, "box_file_id": file_id, "bytes": size, "sha256": digest}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = ROOT / "data/manifests/aapm_2016_acr.json"
    previous = (
        {f["file"]: f["sha256"] for f in json.loads(manifest.read_text())["files"]}
        if manifest.exists()
        else {}
    )
    with ThreadPoolExecutor(max_workers=len(FILES)) as pool:
        records = list(pool.map(lambda item: fetch(item, previous), FILES))
    manifest.with_suffix(".tmp").write_text(
        json.dumps(
            {
                "source": f"https://aapm.app.box.com/s/{SHARE}",
                "protocol": "https://www.aapm.org/GrandChallenge/LowDoseCT/",
                "cohort": "one ACR phantom",
                "dose_effective_mas": [200, 50],
                "kvp": 120,
                "image_kernel": "B30",
                "image_thickness_mm": 1,
                "files": records,
            },
            indent=2,
        )
        + "\n"
    )
    manifest.with_suffix(".tmp").replace(manifest)
