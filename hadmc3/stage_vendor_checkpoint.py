"""Download and verify a pinned public ModelScope snapshot without starting a GPU job."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
MODEL = "hygon/Qwen4-35B-A3B-channel-w8a8-slimquant"
REVISION = "1bc336de1ec1367dd1a706290a74c7b0948d6585"


def checksum(file):
    digest = hashlib.sha256()
    with file.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stage(entry):
    relative = Path(entry["Path"])
    if relative.is_absolute() or ".." in relative.parts or not entry["Sha256"]:
        raise ValueError(f"Invalid manifest path or digest: {relative}")
    dst = HERE / "checkpoint" / relative
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size == entry["Size"] and checksum(dst) == entry["Sha256"]:
        print(f"verified {relative}", flush=True)
        return
    part = dst.with_name(dst.name + ".part")
    url = f"https://www.modelscope.cn/models/{MODEL}/resolve/{REVISION}/{quote(str(relative))}"
    if not part.exists() or part.stat().st_size != entry["Size"]:
        subprocess.run([
            "curl", "-fLsS", "--retry", "3", "--connect-timeout", "15",
            "--speed-time", "90", "--speed-limit", "4096", "--limit-rate", "18M",
            "--continue-at", "-", "--output", str(part), url,
        ], check=True)
    if part.stat().st_size != entry["Size"] or checksum(part) != entry["Sha256"]:
        raise ValueError(f"Archive integrity mismatch: {relative}")
    part.replace(dst)
    print(f"verified {relative}", flush=True)


def main():
    data = json.loads((HERE / "hygon-revision.json").read_text())
    if data["Code"] != 200:
        raise ValueError("Missing historical manifest.")
    files = [item for item in data["Data"]["Files"] if item["Type"] != "tree"]
    files.sort(key=lambda item: item["Size"])
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(stage, files))
    (HERE / "checkpoint.ready.json").write_text(json.dumps({
        "model": MODEL, "revision": REVISION, "file_count": len(files),
        "size_bytes": sum(item["Size"] for item in files),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
