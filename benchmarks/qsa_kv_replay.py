"""Replay a sampled decode request on one GPU and one preallocated file (or RAM).

Example: python benchmarks/qsa_kv_replay.py trace.jsonl --backing /mnt/nvme --hot 1024
"""
import argparse
import json
import os
import time
from pathlib import Path
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from freetoken.kvcache.qsa_tier import GroupStore, LayerSlots, PAYLOAD


def read_request(path, uid):
    # Stream the trace: long prefill samples are numerous and do not enter decode replay.
    counts = Counter()
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if row["decode"]:
                counts[row["request"]] += 1
    if not counts:
        raise ValueError("trace has no decode selections")
    uid = counts.most_common(1)[0][0] if uid is None else uid
    rows = []
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if row["decode"] and row["request"] == uid:
                rows.append(row)
    if not rows:
        raise ValueError(f"no decode rows for request {uid}")
    return rows


def capacity_curve(rows, capacities):
    """Selected-group LRU reuse. Exclude the first observation in each layer."""
    for capacity in capacities:
        resident = defaultdict(OrderedDict)
        previous = {}
        counts = defaultdict(Counter)
        for row in rows:
            layer = row["layer"]
            keys = row["groups"]
            if len(keys) > capacity:
                raise ValueError("capacity must fit the native selection")
            hot = resident[layer]
            if layer in previous:
                counts[layer]["required"] += len(keys)
                counts[layer]["hits"] += sum(key in hot for key in keys)
                counts[layer]["overlap"] += len(set(keys) & previous[layer])
            for key in keys:
                hot[key] = None
                hot.move_to_end(key)
            while len(hot) > capacity:
                hot.popitem(last=False)
            previous[layer] = set(keys)
        yield dict(request=rows[0]["request"], hot=capacity, per_layer=dict(counts))


def replay(args, rows, strategy):
    dims = (1024, 1024, 128, 128)
    ng = max(max(row["groups"], default=0) for row in rows) + 1
    nl = max(r["layer"] for r in rows) + 1
    record = args.record_bytes
    backing = GroupStore(args.backing, ng * nl, record)
    clock = time.monotonic_ns
    page = np.zeros((256, record), dtype=np.uint8)
    # Write initialized codes/scales into the entire file before measuring page reads.
    page[:, :PAYLOAD] = np.arange(PAYLOAD).astype(np.uint8) % 120
    for first in range(0, ng * nl, len(page)):
        backing.transfer(first, page[:min(len(page), ng * nl - first)], write=True)
    if backing.file:
        fd = backing.file.fileno()
        os.fdatasync(fd)
        if args.cold:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        else:
            for first in range(0, ng * nl, len(page)):
                backing.transfer(first, page[:min(len(page), ng * nl - first)])
    backing.stats.clear()
    stage = torch.empty((args.inflight, record), device="cpu", dtype=torch.uint8, pin_memory=True)
    host = stage.numpy()
    slabs = [torch.empty((nl, args.hot, width), dtype=torch.uint8, device="cuda") for width in dims]
    states = [LayerSlots(ng, args.hot, 0) for _ in range(nl)]
    for state in states:
        state.sealed[:] = bytes([1]) * ng
    previous = defaultdict(list)
    slot_ready = np.zeros((nl, args.hot), dtype=np.int64)
    selections = [torch.tensor(row["groups"], device="cuda", dtype=torch.int32) for row in rows]
    # Initialize the GPU copy/scatter path before starting either clock.
    index = torch.tensor([0], dtype=torch.long, device="cuda")
    warm = stage[:1].to("cuda", non_blocking=True)[:, :PAYLOAD]
    for slab, part in zip(slabs, warm.split(dims, dim=1)):
        slab[0].index_copy_(0, index, part)
    torch.cuda.synchronize()
    def physical_reads():
        # Linux accounts storage-layer bytes separately from buffered preadv payload.
        return int(dict(line.split(": ") for line in Path("/proc/self/io").read_text().splitlines())["read_bytes"])

    physical_start = physical_reads()
    ready_ms, late_ms, service_ms, data_ms, data_late = [], [], [], [], []
    hits = required = issued = 0
    start = clock()
    window = int(args.window_ms * 1e6)
    try:
        with ThreadPoolExecutor(max_workers=min(args.inflight, args.workers)) as io:
            for row, selection in zip(rows, selections):
                layer = row["layer"]
                state = states[layer]
                plan = start + row["ns"] - rows[0]["ns"]
                selection_time = plan + window
                deadline = selection_time + int(args.consume_slack_ms * 1e6)
                if args.observed_window:
                    origin = rows[0]["gpu_plan_ms"]
                    plan = start + int((row["gpu_plan_ms"] - origin) * 1e6)
                    selection_time = start + int((row["gpu_select_ms"] - origin) * 1e6)
                    deadline = start + int((row["gpu_consume_ms"] - origin) * 1e6)
                if plan > clock():
                    time.sleep(max(0, plan-clock()) / 1e9)
                actual = clock()

                def load(keys, until=None):
                    nonlocal issued
                    missing = [key for key in keys if state.slots[key] < 0]
                    state.reserve([key for key in keys if state.slots[key] >= 0])
                    for i in range(0, len(missing), args.inflight):
                        if until is not None and i and clock() >= until:
                            break
                        batch = missing[i:i + args.inflight]
                        state.reserve(batch)
                        futures = [io.submit(backing.transfer, layer * ng + key, host[j]) for j, key in enumerate(batch)]
                        for f in futures:
                            f.result()
                        gpu = stage[:len(batch)].to("cuda", non_blocking=True)[:, :PAYLOAD]
                        index = torch.as_tensor(state.slots[batch], dtype=torch.long, device="cuda")
                        for slab, part in zip(slabs, gpu.split(dims, dim=1)):
                            slab[layer].index_copy_(0, index, part)
                        torch.cuda.current_stream().synchronize()
                        slot_ready[layer, state.slots[batch]] = clock()
                        issued += len(batch)

                prediction = row["groups"] if strategy == "oracle" else previous[layer] if strategy == "previous" else []
                if len(row["groups"]) > args.hot:
                    raise ValueError("--hot must fit one native selection")
                if prediction and clock() < selection_time:
                    load(prediction, selection_time)
                if clock() < selection_time:
                    time.sleep(max(0, selection_time-clock()) / 1e9)
                truth = list(dict.fromkeys(selection.cpu().tolist()))
                required += len(truth)
                hits += sum(state.slots[key] >= 0 for key in truth)
                load(truth)
                previous[layer] = truth
                end = clock()
                available = max(slot_ready[layer, state.slots[truth]], default=plan)
                data_ms.append(max(0, int(available) - plan) / 1e6)
                data_late.append(available > deadline)
                ready_ms.append((end-plan)/1e6)
                late_ms.append(max(0, end-deadline)/1e6)
                service_ms.append((end-actual)/1e6)
    finally:
        backing.close()
    def quantiles(data):
        return dict(zip(("p50", "p95", "p99"), np.percentile(data, (50, 95, 99)).tolist()))
    return dict(strategy=strategy, request=rows[0]["request"], samples=len(rows), hot=args.hot, inflight=args.inflight,
                backing=args.backing, cache="cold-start" if args.cold else "warm", record_bytes=record,
                window_ms="observed" if args.observed_window else args.window_ms, batch_ready_ms=quantiles(ready_ms), service_ms=quantiles(service_ms),
                data_ready_ms=quantiles(data_ms), data_late_layers=int(sum(data_late)),
                late_ms=quantiles(late_ms), late_layers=sum(x > 0 for x in late_ms), required=required,
                hits_at_demand=int(hits), submitted_read_bytes=issued*record, pinned_bytes=stage.numel(),
                physical_read_bytes=physical_reads() - physical_start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace")
    parser.add_argument("--backing", help="Directory or ram; required for timed replay.")
    parser.add_argument("--capacity-curve", nargs="+", type=int, help="Report per-layer history overlap and LRU hits.")
    parser.add_argument("--request", type=int)
    parser.add_argument("--hot", type=int, default=1024)
    parser.add_argument("--inflight", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--window-ms", type=float, default=1.0, help="Fixed lead from plan to native selection.")
    parser.add_argument("--consume-slack-ms", type=float, default=0.25, help="Fixed selection-to-consumption budget.")
    parser.add_argument("--record-bytes", choices=[2304,4096], default=4096, type=int)
    parser.add_argument("--observed-window", action="store_true", help="Use GPU selection-to-consumption windows from a resident trace.")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--cold", action="store_true")
    parser.add_argument("--strategy", nargs="+", choices=["demand","previous","oracle"],
                        default=["demand","previous","oracle"])
    args = parser.parse_args()
    if min(args.hot, args.inflight, args.workers, args.repeat) <= 0 or min(args.window_ms, args.consume_slack_ms) < 0:
        parser.error("capacities must be positive and the prefetch window nonnegative")
    rows = read_request(args.trace, args.request)
    if args.capacity_curve:
        for result in capacity_curve(rows, args.capacity_curve):
            print(json.dumps(result))
        raise SystemExit(0)
    if not args.backing:
        parser.error("timed replay requires --backing")
    for trial in range(args.repeat):
        split = trial % len(args.strategy)
        for strategy in args.strategy[split:] + args.strategy[:split]:
            print(json.dumps(dict(trial=trial, **replay(args, rows, strategy))), flush=True)
