"""Bounded eager selection sampling. Scratch is copied on the producer's stream."""
from __future__ import annotations

import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import torch


class SelectionTrace:
    def __init__(self, path):
        self.file = open(path, "x", buffering=1)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qsa-trace")
        self.jobs = deque()
        self.pending = []
        self.dropped = 0
        self.origin = torch.cuda.Event(enable_timing=True)
        self.origin.record()
        self.origin.synchronize()

    def begin_layer(self, tier):
        self.consumption = None
        self.before = tier.stats + tier.store.stats if tier is not None else None
        self.layer_start = torch.cuda.Event(enable_timing=True)
        self.layer_start.record()

    def record(self, layer, blocks, md, start):
        while self.jobs and self.jobs[0].done():
            self.jobs.popleft().result()
        if len(self.jobs) + len(self.pending) >= 32:
            self.dropped += 1
            return
        selected = torch.cuda.Event(enable_timing=True)
        selected.record()
        arrival = time.monotonic_ns()
        count = blocks.shape[0]
        rows = list(range(0, count, 1 if md.is_decode else 64))
        if rows[-1] != count - 1:
            rows.append(count - 1)
        ix = torch.tensor(rows, dtype=torch.long, device=blocks.device)
        payload = torch.cat((md.token_to_req[start + ix, None], md.positions[start + ix, None],
                             blocks.index_select(0, ix)), dim=1).int()
        host = torch.empty_like(payload, device="cpu", pin_memory=True)
        host.copy_(payload, non_blocking=True)
        self.pending.append((layer, md.request_ids, md.is_decode, arrival, self.layer_start, selected, host))

    def consume(self):
        if self.pending and self.consumption is None:
            self.consumption = torch.cuda.Event(enable_timing=True)
            self.consumption.record()

    def finish_layer(self, tier):
        if not self.pending:
            return
        consumption = self.consumption
        layer_io = None
        if tier is not None:
            layer_io = dict(tier.stats + tier.store.stats - self.before)
            layer_io["hot_groups"] = tier.hot
        pending, self.pending = self.pending, []
        dropped = self.dropped

        def export():
            consumption.synchronize()
            for layer, uids, decode, arrival, plan, selected, host in pending:
                plan_ms = self.origin.elapsed_time(plan)
                select_ms = plan_ms + plan.elapsed_time(selected)
                wait_ms = selected.elapsed_time(consumption)
                for req, pos, *ids in host.tolist():
                    data = dict(layer=layer, request=uids[req], position=pos, decode=decode,
                                ns=arrival, gpu_plan_ms=plan_ms, gpu_select_ms=select_ms, gpu_consume_ms=select_ms + wait_ms,
                                groups=[key for key in ids if key >= 0], dropped=dropped)
                    if layer_io is not None:
                        data["layer_batch_io"] = layer_io
                    self.file.write(json.dumps(data, separators=(",", ":")) + "\n")

        self.jobs.append(self.worker.submit(export))

    def discard_pending(self):
        self.dropped += len(self.pending)
        self.pending.clear()

    def close(self):
        self.worker.shutdown(wait=True)
        for job in self.jobs:
            job.result()
        self.file.close()
