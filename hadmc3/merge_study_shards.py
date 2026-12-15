"""Join predefined singleton test shards using the canonical question order."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics


def digest(content):
    return hashlib.sha256(content).hexdigest()


def read_progress(path, selected, expected_hash):
    with path.open() as stream:
        identity = json.loads(stream.readline())
        if identity["heldout_sha256"] != expected_hash:
            raise ValueError(f"{path}: held-out file hash mismatch")
        rows = []
        for item in selected:
            line = stream.readline()
            if not line.endswith("\n"):
                raise ValueError(f"{path}: missing complete request for {item['id']}")
            row = json.loads(line)
            if row["id"] != item["id"] or row["correct"] != (row["prediction"] == item["answer"]):
                raise ValueError(f"{path}: incorrect ID or score at {item['id']}")
            rows.append(row)
    return identity, rows


def metrics(rows):
    latencies = sorted(row["latency_ms"] for row in rows)
    p95 = (95 * len(rows) + 99) // 100 - 1
    return {
        "scored_rows": len(rows),
        "accuracy": statistics.mean(row["correct"] for row in rows),
        "mean_latency_ms": statistics.mean(latencies),
        "p95_latency_ms_nearest_rank": latencies[p95],
        "median_first_visible_text_ms": statistics.median(
            row["ttft_first_visible_text_ms"] for row in rows
        ),
        "output_tokens_per_request_second": (
            1000 * sum(row["output_tokens"] for row in rows) / sum(latencies)
        ),
    }


def run_identity(identity):
    record = {key: value for key, value in identity["provenance"].items() if key != "physical_bus"}
    argv = record["serve_argv"].copy()
    argv[argv.index("--port") + 1] = ""
    return {**record, "serve_argv": argv}, identity["max_tokens"], identity["structured_prefix"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("heldout", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("first", type=Path, help="Progress JSONL against the canonical full file.")
    parser.add_argument("second", type=Path, help="Progress JSONL against the canonical second half.")
    parser.add_argument("out", type=Path)
    parser.add_argument("--extra", type=Path,
                        help="Progress JSONL for a suffix extracted from one of the two halves.")
    parser.add_argument("--extra-start", type=int, help="Zero-based start index of the extra shard.")
    parser.add_argument("--tail", type=Path,
                        help="Optional independent suffix of the second half when the first half has an extra shard.")
    parser.add_argument("--tail-start", type=int, help="Zero-based start index of the tail.")
    args = parser.parse_args()
    content = args.heldout.read_bytes()
    lines = content.splitlines(keepends=True)
    dataset = json.loads(args.manifest.read_text())["full_test"]
    if len(lines) != dataset["count"] or digest(content) != dataset["sha256"]:
        raise ValueError("The held-out file does not match its manifest.")
    midpoint = len(lines) // 2
    shards = [
        (args.first, 0, midpoint, digest(content)),
        (args.second, midpoint, len(lines), digest(b"".join(lines[midpoint:]))),
    ]
    if args.extra is not None or args.extra_start is not None:
        split = args.extra_start
        if args.extra is None or split is None or not 0 < split < len(lines) or split == midpoint:
            raise ValueError("An extra shard must split the interior of exactly one half.")
        base_index = int(split > midpoint)
        base_path, start, end, full_hash = shards[base_index]
        extra_hash = digest(b"".join(lines[split:end]))
        shards[base_index:base_index + 1] = [
            (base_path, start, split, full_hash), (args.extra, split, end, extra_hash),
        ]
    if args.tail is not None or args.tail_start is not None:
        split = args.tail_start
        if args.tail is None or split is None or not midpoint < split < len(lines) or len(shards) != 3:
            raise ValueError("A tail must split the second half after using an extra first-half shard.")
        base_path, start, end, full_hash = shards[-1]
        if start != midpoint:
            raise ValueError("The second half must be intact before splitting off the tail.")
        shards[-1:] = [
            (base_path, start, split, full_hash),
            (args.tail, split, end, digest(b"".join(lines[split:end]))),
        ]
    verified = [
        read_progress(path, map(json.loads, lines[start:end]), full_hash)
        for path, start, end, full_hash in shards
    ]
    first, _ = verified[0]
    if any(run_identity(identity) != run_identity(first) for identity, _ in verified[1:]):
        raise ValueError("Checkpoint, backend or request settings differ across the shards.")
    rows = [row for _, group in verified for row in group]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate request IDs in the held-out dataset.")
    args.out.write_text(json.dumps({
        **first,
        "concurrency": 1,
        **metrics(rows),
        "shards": [
            {**identity, **metrics(group)}
            for identity, group in verified
        ],
        "requests": rows,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
