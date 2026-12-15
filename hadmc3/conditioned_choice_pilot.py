"""A grammar-constrained sensitivity check on the fixed MMLU-Pro pilot."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen

parser = argparse.ArgumentParser()
parser.add_argument("port", type=int)
parser.add_argument("pilot", type=Path)
parser.add_argument("record", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
pilot = args.pilot.read_bytes()
answer_pattern = r"The correct option is [A-J]\."
rows = []
for item in map(json.loads, pilot.splitlines()):
    prompt = item["prompt"] + "\nReply in exactly this form, replacing X with the option letter: The correct option is X."
    body = {
        "model": "qwen4-study", "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "top_p": 1, "max_tokens": 12,
        "chat_template_kwargs": {"enable_thinking": False},
        "structured_outputs": {"regex": answer_pattern},
    }
    request = Request(f"http://127.0.0.1:{args.port}/v1/chat/completions",
                      json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.perf_counter()
    with urlopen(request, timeout=300) as response:
        response_body = json.load(response)
    elapsed_ms = 1000 * (time.perf_counter() - start)
    text = response_body["choices"][0]["message"]["content"]
    if not re.fullmatch(answer_pattern, text):
        raise ValueError(f"Invalid grammar-constrained response for item {item['id']}: {text!r}")
    prediction = text[-2]
    rows.append({
        "id": item["id"],
        "prediction": prediction,
        "correct": prediction == item["answer"],
        "latency_ms": elapsed_ms,
        "output_tokens": response_body["usage"]["completion_tokens"],
    })
args.output.write_text(json.dumps({
    "scope": "exploratory constrained generation pilot",
    "provenance": json.loads(args.record.read_text()),
    "heldout_sha256": hashlib.sha256(pilot).hexdigest(),
    "structured_regex": answer_pattern,
    "requests": rows,
}, indent=2) + "\n")
