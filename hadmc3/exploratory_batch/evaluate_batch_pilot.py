"""Run an exploratory concurrent pilot using the singleton request format."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sys
import time

from evaluate_local_endpoint import request

port, workers = map(int, sys.argv[1:3])
items_path, output_path = map(Path, sys.argv[3:5])
items = [json.loads(line) for line in items_path.read_text().splitlines()]
suffix = "\nReply in exactly this form, replacing X with the option letter: The correct option is X."
pattern = re.compile(r"\s*The correct option is\s+\(?([A-Z])\)?[.。]?\s*")


def score(item):
    text, n_in, n_out, ttft, latency = request(port, "qwen4-study", item["prompt"] + suffix, 12)
    match = pattern.fullmatch(text)
    prediction = match.group(1) if match else None
    return {
        "id": item["id"],
        "prediction": prediction,
        "correct": prediction == item["answer"],
        "prompt_tokens": n_in,
        "output_tokens": n_out,
        "ttft_first_visible_text_ms": ttft,
        "latency_ms": latency,
    }


with ThreadPoolExecutor(workers) as executor:
    start = time.perf_counter()
    rows = list(executor.map(score, items))
    elapsed = time.perf_counter() - start
output_path.write_text(json.dumps({
    "concurrency": workers,
    "request_wall_seconds": elapsed,
    "requests": rows,
}, indent=2) + "\n")
