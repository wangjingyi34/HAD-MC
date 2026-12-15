"""Verify the 16 readout-layout shards against the canonical singleton study."""
import argparse
import json
from pathlib import Path

from merge_study_shards import digest, metrics, read_progress, run_identity
from verify_study import DATASET_HASHES, IMAGE_DIGEST, WEIGHT_REVISIONS, read_json_lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("heldout", type=Path)
    parser.add_argument("shards", type=Path, help="Folders 00 through 15 with progress and codec files.")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    content = args.heldout.read_bytes()
    lines = content.splitlines(keepends=True)
    if len(lines) != 12032 or digest(content) != DATASET_HASHES["result"]:
        raise ValueError("Wrong canonical held-out file.")
    rows, provenance = [], []
    codec = None
    expected = None
    for shard in range(16):
        folder = args.shards / f"{shard:02d}"
        chunk = lines[shard * 752:(shard + 1) * 752]
        progress = folder / "readout-full.progress.jsonl"
        identity, completed = read_progress(progress, map(json.loads, chunk), digest(b"".join(chunk)))
        r = identity["provenance"]
        if (r["image_digest"] != IMAGE_DIGEST or r["model_revision"] != WEIGHT_REVISIONS["W8A8"]
                or r["bridge_mode"] != "readout" or identity["max_tokens"] != 12
                or not identity["structured_prefix"]):
            raise ValueError(f"{folder}: run configuration mismatch")
        run_key = run_identity(identity)
        argv = r["serve_argv"]
        if argv[argv.index("--moe-backend") + 1] != "triton" or argv[argv.index("--max-num-seqs") + 1] != "1":
            raise ValueError(f"{folder}: backend or scheduler mismatch")
        events = read_json_lines(folder / "codec-events.jsonl")
        if (len({x["layer"] for x in events}) != 30 or len(events) != 30
                or any(x["policy"] != "readout" or not x["native_arena_retained"] for x in events)
                or sum(x["packed_payload_bytes"] for x in events) != 23823360):
            raise ValueError(f"{folder}: missing or invalid readout codec evidence")
        if codec is None:
            codec = events
            expected = run_key
        if codec != events or expected != run_key:
            raise ValueError(f"{folder}: inconsistent codec or runtime")
        rows.extend(completed)
        provenance.append({**identity, **metrics(completed)})
    if len({x["id"] for x in rows}) != len(rows):
        raise ValueError("Duplicate result rows.")
    args.out.write_text(json.dumps({
        "heldout_sha256": digest(content),
        "concurrency": 1,
        "structured_prefix": True,
        "weight": "W8A8",
        "state": "Readout-weighted mixed rows",
        "active_state_payload_bytes": sum(x["packed_payload_bytes"] for x in codec),
        "codec_events": codec,
        "shards": provenance,
        **metrics(rows),
        "requests": rows,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
