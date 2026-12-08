"""Stream fixed-length QSA requests and resume each prefix with a tool result (dedicated server)."""
import argparse
import json
import time

import requests
from tokenizers import Tokenizer


def request(url, text, output, *, timeout=3600):
    params = dict(model="model", prompt=text, temperature=0, max_tokens=output, ignore_eos=True,
                  stream=True, stream_options=dict(include_usage=True, continuous_usage_stats=True))
    started = time.monotonic()
    arrivals, chunks, timings = [], [], {}
    with requests.post(url + "/v1/completions", json=params, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        for line in response.iter_lines(chunk_size=1):
            if not line.startswith(b"data: {"):
                continue
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(event["error"])
            count = event.get("usage", {}).get("completion_tokens", 0)
            if count and (not arrivals or count > arrivals[-1][0]):
                arrivals.append((count, time.monotonic()))
            if event["choices"]:
                chunks.append(event["choices"][0]["text"])
            if "timings" in event:
                timings = event["timings"]
    elapsed = time.monotonic() - started
    if not arrivals or arrivals[-1][0] != output:
        raise RuntimeError(f"incomplete response: expected {output} tokens")
    # Exclude aggregated events rather than inventing timestamps for hidden tokens.
    itl = [(y-x)*1000 for (a, x), (b, y) in zip(arrivals, arrivals[1:]) if b == a + 1]
    return dict(ttft_ms=(arrivals[0][1]-started)*1000, itl_ms=itl, elapsed_s=elapsed, output_tokens=output,
                text="".join(chunks), timings=timings)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:18746")
    p.add_argument("--dataset", required=True, help="GSM8K JSONL with question strings.")
    p.add_argument("--tokenizer", required=True, help="Path to tokenizer-compat/tokenizer.json.")
    p.add_argument("--length", nargs="+", type=int, default=[8192])
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--output", type=int, default=64)
    p.add_argument("--resume-output", type=int, default=16)
    args = p.parse_args()
    tokenizer = Tokenizer.from_file(args.tokenizer)
    with open(args.dataset) as f:
        examples = [tokenizer.encode(json.loads(row)["question"]).ids for row in f]
    if not examples or min(map(len, examples)) == 0:
        raise ValueError("empty benchmark corpus")
    for size in args.length:
        for rep in range(-1, args.reps):
            requests.post(args.url + "/v1/cache/flush?timeout=60", timeout=70).raise_for_status()
            i = max(rep, 0)
            ids = examples[i % len(examples)]
            text = tokenizer.decode(([20+i] + ids*(size//len(ids)+1))[:size])
            for resume in [False, True]:
                if resume:
                    time.sleep(0.2)
                    text += " The tool returned 73429. Continue the explanation."
                result = request(args.url, text, 4 if rep < 0 else (args.resume_output if resume else args.output))
                print(json.dumps(dict(input_length=size, rep=rep, warmup=rep < 0, resume=resume, **result)), flush=True)
        requests.post(args.url + "/v1/cache/flush?timeout=60", timeout=70).raise_for_status()


if __name__ == "__main__":
    main()
