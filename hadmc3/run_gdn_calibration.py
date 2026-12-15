"""Drive native Qwen decode on calibration-only prompts."""
import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    for line in args.calibration.read_text().splitlines():
        row = json.loads(line)
        request = Request(f"http://127.0.0.1:{args.port}/v1/completions", data=json.dumps({
            "model": "qwen4-study", "prompt": row["prompt"] + "\nExplain how to reason about the choices.\n",
            "temperature": 0, "max_tokens": 20, "min_tokens": 16, "ignore_eos": True,
        }).encode(), headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=150) as response:
            record = json.load(response)
        if record["usage"]["completion_tokens"] < 16:
            raise ValueError(f"Calibration for {row['id']} did not complete enough decode steps.")
        print(f"calibration {row['id']} accepted", flush=True)

if __name__ == "__main__":
    main()
