"""Download and validate a DianMed research checkpoint (Python 3.9+)."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
import urllib.request
import zipfile

RELEASE = "https://github.com/haoyu1863-create/DianMed/releases/download/research-v0.2.0/"
MANIFEST = Path(__file__).with_name("weights.json")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fetch(folder, name, expected, offline):
    dest = folder / name
    if dest.exists():
        if digest(dest) != expected:
            raise ValueError(f"Bad SHA-256 for {dest}. Check or move that file before retrying.")
        return dest
    if offline:
        raise FileNotFoundError(dest)
    partial = dest.with_suffix(dest.suffix + ".downloading")
    for attempt in range(4):
        try:
            print("Downloading", name, flush=True)
            with urllib.request.urlopen(RELEASE + name, timeout=120) as response:
                with partial.open("wb") as out:
                    shutil.copyfileobj(response, out, 1024 * 1024)
            if digest(partial) != expected:
                raise OSError("Checksum mismatch for " + name)
            partial.replace(dest)
            return dest
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["w50", "w100"])
    parser.add_argument("--cache", type=Path, default=Path("DianMed-parts"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--offline", action="store_true", help="Only read existing files in --cache")
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    target = args.output or Path("DianMed-" + args.arm)
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    model = data[args.arm]
    if target.exists():
        raise FileExistsError(f"Choose an unused output directory with --output. Found {target}")
    cfg = fetch(args.cache, "DianMed-config.zip", data["config"], args.offline)
    parts = [fetch(args.cache, name, sha, args.offline) for name, sha in sorted(model["parts"].items())]
    target.mkdir(parents=True)
    weights = target / "model.safetensors"
    temp = target / "model.safetensors.partial"
    with temp.open("xb") as out:
        for part in parts:
            with part.open("rb") as src:
                shutil.copyfileobj(src, out, 1024 * 1024)
    if digest(temp) != model["sha256"]:
        raise ValueError("Unexpected checkpoint digest")
    with zipfile.ZipFile(cfg) as archive:
        archive.extractall(target)
    temp.rename(weights)
    print("Verified", weights, model["sha256"])


if __name__ == "__main__":
    main()
