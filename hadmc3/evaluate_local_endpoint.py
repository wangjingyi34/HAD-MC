"""Evaluate a frozen multiple-choice held-out file on a loopback vLLM endpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics
import time
from urllib.request import Request, urlopen


def request(port, model, prompt, max_tokens):
    body = json.dumps({
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "top_p": 1, "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False}, "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    query = Request(f"http://127.0.0.1:{port}/v1/chat/completions", body,
                    {"Content-Type": "application/json"})
    output = []
    token_count = input_count = None
    first_text = None
    start = time.perf_counter()
    with urlopen(query, timeout=300) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            event = line[6:].strip()
            if event == b"[DONE]":
                break
            item = json.loads(event)
            if item.get("usage"):
                token_count = item["usage"]["completion_tokens"]
                input_count = item["usage"]["prompt_tokens"]
            for choice in item.get("choices", ()):
                text = choice.get("delta", {}).get("content")
                if text:
                    if first_text is None:
                        first_text = time.perf_counter()
                    output.append(text)
    elapsed = time.perf_counter() - start
    if token_count is None or input_count is None or first_text is None:
        raise ValueError("The backend did not return text with a valid token usage record.")
    return "".join(output), input_count, token_count, (first_text - start) * 1000, elapsed * 1000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--run-record", type=Path, required=True,
                        help="JSON containing model revision, image digest, device, and serving arguments.")
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=12)
    parser.add_argument("--structured-prefix", action="store_true",
                        help="Request a fixed multi-token lead-in before the option.")
    args = parser.parse_args()
    immutable_run_record = json.loads(args.run_record.read_text())
    for field in ("model_revision", "image_digest", "device", "serve_argv"):
        if not immutable_run_record.get(field):
            raise ValueError(f"Run record requires {field}")
    content = args.heldout.read_bytes()
    items = [json.loads(line) for line in content.splitlines() if line.strip()]
    if not items or len({item["id"] for item in items}) != len(items):
        raise ValueError("Held-out IDs must be unique and nonempty.")
    if any(not re.fullmatch(r"[A-Z]", item["answer"]) or not item["prompt"].strip()
           for item in items):
        raise ValueError("Each case requires a prompt and one uppercase answer label.")
    heldout_hash = hashlib.sha256(content).hexdigest()
    identity = {
        "provenance": immutable_run_record, "heldout_sha256": heldout_hash,
        "max_tokens": args.max_tokens, "structured_prefix": args.structured_prefix,
    }
    partial = args.out.with_suffix(".progress.jsonl")
    rows = []
    if partial.exists():
        with partial.open() as stream:
            if json.loads(stream.readline()) != identity:
                raise ValueError("Existing result progress has a different run identity.")
            rows = [json.loads(line) for line in stream]
        if [row["id"] for row in rows] != [item["id"] for item in items[:len(rows)]]:
            raise ValueError("Existing progress contains unexpected item IDs.")
    else:
        partial.write_text(json.dumps(identity, sort_keys=True) + "\n")
    request(args.port, args.model, "Quick warm-up: reply OK.", 4)
    for item in items[len(rows):]:
        suffix = ('\nReply in exactly this form, replacing X with the option letter: The correct option is X.'
                  if args.structured_prefix else "\nReply with only the option letter.")
        text, n_in, n_out, ttft, latency = request(
            args.port, args.model, item["prompt"] + suffix, args.max_tokens
        )
        if args.structured_prefix:
            match = re.fullmatch(r"\s*The correct option is\s+\(?([A-Z])\)?[.。]?\s*", text)
        else:
            match = re.fullmatch(r"\s*\(?([A-Z])\)?[.。]?\s*", text)
        prediction = match.group(1) if match else None
        rows.append({
            "id": item["id"], "prediction": prediction, "correct": prediction == item["answer"],
            "prompt_tokens": n_in, "output_tokens": n_out,
            "ttft_first_visible_text_ms": ttft, "latency_ms": latency,
        })
        with partial.open("a") as stream:
            stream.write(json.dumps(rows[-1]) + "\n")
    ordered = sorted(row["latency_ms"] for row in rows)
    p95_position = (95 * len(ordered) + 99) // 100 - 1
    result = {
        **identity, "concurrency": 1, "scored_rows": len(rows), "accuracy": statistics.mean(row["correct"] for row in rows),
        "mean_latency_ms": statistics.mean(ordered), "p95_latency_ms_nearest_rank": ordered[p95_position],
        "median_first_visible_text_ms": statistics.median(row["ttft_first_visible_text_ms"] for row in rows),
        "output_tokens_per_request_second": 1000 * sum(row["output_tokens"] for row in rows) / sum(ordered),
        "requests": rows,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
