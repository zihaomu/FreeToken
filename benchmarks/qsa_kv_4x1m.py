"""Measure four independent long QSA prompts and two waves of cached continuations."""
import argparse
import json
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import accumulate, islice

import requests
from tokenizers import Tokenizer

from qsa_kv_serve import request


def make_prompts(dataset, tokenizer_path, length):
    tokenizer = Tokenizer.from_file(tokenizer_path)
    prompts = []
    with open(dataset) as source:
        for i, line in enumerate(islice(source, 4)):
            ids = tokenizer.encode(json.loads(line)["question"]).ids
            if not ids:
                raise ValueError("empty question in dataset")
            # Distinct first tokens keep the four requests from sharing a prefix page.
            tokens = [20 + i] + (ids * (1 + length // len(ids)))[:length - 1]
            text = tokenizer.decode(tokens)
            encoded = tokenizer.encode(text).ids
            if len(encoded) != length or encoded[0] != tokens[0]:
                raise ValueError(f"question {i + 1} did not preserve its length and prefix after decoding")
            prompts.append(text)
    if len(prompts) != 4:
        raise ValueError("expected four JSONL rows with a question field")
    return prompts


def wave(clients, url, prompts, output, stage):
    ready = threading.Barrier(len(prompts))

    def send(client):
        ready.wait()
        start = time.monotonic()
        result = request(url, prompts[client], output, timeout=(30, 43200))
        return dict(client=client, start=start, **result)

    rows = list(clients.map(send, range(len(prompts))))
    print(json.dumps(dict(stage=stage, rows=rows)), flush=True)
    return rows


def summarize(waves):
    elapsed = 0.0
    tokens = 0
    intervals = []
    for rows in waves:
        streams = []
        for row in rows:
            itl = row["itl_ms"]
            if len(itl) != row["output_tokens"] - 1:
                raise RuntimeError("missing individual token timestamps in the stream")
            first = row["start"] + row["ttft_ms"] / 1000
            streams.append([first] + [first + ms / 1000 for ms in accumulate(itl)])
            intervals.extend(itl)
        left = max(stream[0] for stream in streams)
        right = min(stream[-1] for stream in streams)
        if right <= left:
            raise RuntimeError("the four requests did not overlap during decode")
        elapsed += right - left
        tokens += sum(left < event <= right for stream in streams for event in stream)
    return dict(overlap_tokens=tokens, overlap_seconds=elapsed, decode_tok_s=tokens / elapsed,
                itl_p99_ms=statistics.quantiles(intervals, n=100, method="inclusive")[98])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18746")
    parser.add_argument("--dataset", required=True, help="GSM8K JSONL with at least four questions")
    parser.add_argument("--tokenizer", required=True, help="Path to tokenizer-compat/tokenizer.json")
    parser.add_argument("--length", type=int, default=1048448, help="Input tokens per client")
    args = parser.parse_args()
    if args.length < 128:
        parser.error("--length must be at least 128 tokens")
    prompts = make_prompts(args.dataset, args.tokenizer, args.length)

    def flush():
        requests.post(args.url + "/v1/cache/flush?timeout=60", timeout=70).raise_for_status()

    with ThreadPoolExecutor(4) as clients:
        flush()
        list(clients.map(lambda text: request(args.url, text[:4096], 8), prompts))
        flush()
        fresh = wave(clients, args.url, prompts, 32, "fresh")
        if any(r["timings"]["cache_n"] != 0 or r["timings"]["prompt_n"] != args.length for r in fresh):
            raise RuntimeError("fresh requests did not process the requested number of uncached tokens")
        resumes = []
        for label in ("A", "B"):
            suffix = f" Continue with detail {label}."
            rows = wave(clients, args.url, [text + suffix for text in prompts], 64, "resume_" + label)
            if any(r["timings"]["cache_n"] < args.length - 64 for r in rows):
                raise RuntimeError("a continuation lost its long prefix")
            resumes.append(rows)
        flush()
    print(json.dumps(summarize(resumes)), flush=True)


if __name__ == "__main__":
    main()
