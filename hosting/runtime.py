"""Fetch and verify the browser-only CPython runtime at build time. No user data."""
from base64 import b64encode
from hashlib import sha256, sha512
from io import BytesIO
import json
from pathlib import Path
import shutil
import sys
import tarfile
from urllib.request import urlopen
from zipfile import ZipFile, ZIP_DEFLATED

VERSION = "0.27.7"
NPM = f"https://registry.npmjs.org/pyodide/-/pyodide-{VERSION}.tgz"
INTEGRITY = "RUSVJlhQdfWfgO9hVHCiXoG+nVZQRS5D9FzgpLJ/VcgGBLSAKoPL8kTiOikxbHQm1kRISeWUBdulEgO26qpSRA=="
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".runtime-cache"
FILES = ("pyodide.js", "pyodide.asm.js", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json")


def verified(url, valid):
    path = CACHE / url.split("/")[-1]
    if path.is_file() and valid(data := path.read_bytes()):
        return data
    with urlopen(url, timeout=50) as response:
        data = response.read(30_000_000)
    if not valid(data):
        raise ValueError(f"Runtime integrity check failed for {url}")
    path.write_bytes(data)
    return data


def build_runtime(target=None):
    CACHE.mkdir(exist_ok=True)
    archive = verified(NPM, lambda data: b64encode(sha512(data).digest()).decode() == INTEGRITY)
    with tarfile.open(fileobj=BytesIO(archive)) as bundle:
        assets = {name: bundle.extractfile("package/" + name).read() for name in FILES}
    lock = json.loads(assets["pyodide-lock.json"])
    wheel = lock["packages"]["sqlite3"]
    name = wheel["file_name"]
    assets[name] = verified(f"https://cdn.jsdelivr.net/pyodide/v{VERSION}/full/{name}",
                            lambda data: sha256(data).hexdigest() == wheel["sha256"])
    if target is None:
        print("Verified Pyodide", VERSION, "and", name)
        return
    target.mkdir()
    for name, data in assets.items():
        (target / name).write_bytes(data)
    # Ship the same published Python modules used by the online sample. Never
    # package an input archive, an annotation database or a developer directory.
    with ZipFile(target / "studio-core.zip", "w", ZIP_DEFLATED) as bundle:
        for module in sorted((ROOT / "n1_02b").glob("*.py")):
            bundle.write(module, module.relative_to(ROOT))
        for model in sorted((ROOT / "n1_02b/data/models").glob("*.json")):
            bundle.write(model, model.relative_to(ROOT))
        bundle.write(ROOT / "hosting/api/studio.py", "studio_api.py")
        bundle.write(ROOT / "hosting/local_scene.py", "local_scene.py")
    shutil.copyfile(ROOT / "hosting/NOTICE.txt", target / "NOTICE.txt")


if __name__ == "__main__":
    build_runtime()
