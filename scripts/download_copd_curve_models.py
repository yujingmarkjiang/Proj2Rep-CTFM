"""Fetch the pinned TabICL model weights and verify their SHA-256 checksums."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests
from copd_curve_model import REVISION, ROOT, WEIGHTS, weights_path


def download(kind):
    filename = f"tabicl-{kind}-v2-20260212.ckpt"
    folder = ROOT / "models/tabicl"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / filename
    if path.exists():
        return weights_path(kind)
    url = f"https://huggingface.co/jingang/TabICL/resolve/{REVISION}/{filename}"
    keyfile = Path.home() / "huggingface.key"
    headers = (
        {"Authorization": "Bearer " + keyfile.read_text().strip()}
        if keyfile.is_file()
        else {}
    )
    with requests.get(url, headers=headers, stream=True, timeout=(20, 120)) as res:
        res.raise_for_status()
        with NamedTemporaryFile(dir=folder, delete=False) as tmp:
            temp = Path(tmp.name)
            try:
                sha = hashlib.sha256()
                for block in res.iter_content(1 << 20):
                    tmp.write(block)
                    sha.update(block)
                if sha.hexdigest() != WEIGHTS[kind]:
                    raise ValueError(f"Incorrect checksum for {filename}")
                tmp.flush()
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
    return path


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as ex:
        for result in ex.map(download, WEIGHTS):
            print(result)
