"""Eager QSA main-KV tier. The scheduler's physical page owns its 16 file records.

Only closed groups enter the backing store. An open group lives in the request's
dedicated tail slot. Once the scheduler reassigns a page its first write starts at
offset zero; each new group replaces its predecessor before it becomes visible.
"""
from __future__ import annotations

import os
import tempfile
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby

import numpy as np
import torch

from .base import QSAStorageError

RATIO = 4
RECORD = 4096
PAYLOAD = 2304
IO_BATCH = 128
IO_WORKERS = 8


class GroupStore:
    """An anonymous preallocated file or byte-identical host-memory control."""

    def __init__(self, path, count, record_bytes=RECORD):
        self.record_bytes = record_bytes
        self.count = count
        self.file = None
        self.memory = None
        size = count * record_bytes
        if path == "ram":
            self.memory = bytearray(size)
        else:
            self.file = tempfile.TemporaryFile(dir=path)
            try:
                os.posix_fallocate(self.file.fileno(), 0, size)
            except BaseException:
                self.file.close()
                raise
        self.stats = Counter()

    def transfer(self, record, data, write=False):
        view = memoryview(data).cast("B")
        offset = record * self.record_bytes
        if record < 0 or offset + len(view) > self.count * self.record_bytes:
            raise ValueError("QSA transfer outside the backing store")
        if self.memory is not None:
            backing = memoryview(self.memory)[offset:offset + len(view)]
            if write:
                backing[:] = view
            else:
                view[:] = backing
        else:
            op = os.pwritev if write else os.preadv
            done = 0
            retries = 0
            while done < len(view):
                try:
                    n = op(self.file.fileno(), [view[done:]], offset + done)
                    if not n:
                        raise OSError(f"short KV transfer at record {record}")
                except OSError as exc:
                    if retries == 1:
                        raise QSAStorageError(f"QSA record {record}: {exc}") from exc
                    retries += 1
                    continue
                done += n
        self.stats["write_bytes" if write else "read_bytes"] += len(view)

    def resize(self, count):
        size = count * self.record_bytes
        old_size = self.count * self.record_bytes
        if self.file is not None:
            fd = self.file.fileno()
            if size > old_size:
                try:
                    os.posix_fallocate(fd, old_size, size - old_size)
                except OSError:
                    os.ftruncate(fd, old_size)
                    raise
            else:
                os.ftruncate(fd, size)
        elif size != old_size:
            # Rebuild is idle. Allocate before dropping the old RAM backing on failure.
            self.memory = bytearray(size)
        self.count = count

    def close(self):
        if self.file is not None:
            self.file.close()
        self.memory = None


class LayerSlots:
    """Per-layer scheduler-group to hot-slot mapping. Only closed groups enter the LRU."""

    def __init__(self, groups, hot, requests):
        self.hot = hot
        self.slots = np.full(groups, -1, dtype=np.int32)
        self.sealed = bytearray(groups)
        self.versions = np.zeros(groups, dtype=np.uint64)
        self.tails = [-1] * requests
        self.lru = OrderedDict()
        self.free = list(reversed(range(hot)))

    def reserve(self, keys):
        # Touch all hits first. Since the requested set fits, misses cannot evict a hit.
        for key in keys:
            if key in self.lru:
                self.lru.move_to_end(key)
        for key in keys:
            if key in self.lru:
                continue
            if self.free:
                slot = self.free.pop()
            else:
                old = next(iter(self.lru))
                if not self.sealed[old]:
                    raise RuntimeError("would evict unsealed QSA group")
                slot = self.lru.pop(old)
                self.slots[old] = -1
            self.lru[key] = slot
            self.slots[key] = slot

    def drop_hot(self, key):
        if key in self.lru:
            self.free.append(self.lru.pop(key))
        self.slots[key] = -1

    def forget(self, key):
        self.drop_hot(key)
        self.sealed[key] = 0
        self.versions[key] += 1


class QSATier:
    def __init__(self, pool, path, groups, hot, requests, prediction=False):
        self.pool = pool
        self.groups = groups
        self.hot = hot
        self.requests = requests
        self.prediction = prediction
        self.layers = [LayerSlots(groups, hot, requests) for _ in range(pool._num_index_layers)]
        self.store = GroupStore(path, len(self.layers) * groups)
        self.io = ThreadPoolExecutor(max_workers=IO_WORKERS, thread_name_prefix="qsa-kv")
        self.stage = torch.zeros((IO_BATCH, RECORD), dtype=torch.uint8, device="cpu", pin_memory=True)
        self.host = self.stage.numpy()
        self.staging_ready = torch.cuda.Event()
        self.last_use = torch.cuda.Event()
        self.stats = Counter()
        self.previous = [OrderedDict() for _ in self.layers]
        self.pending = {}

    def _views(self, layer):
        pool = self.pool
        sections = (pool._k_buffer[layer], pool._v_buffer[layer],
                    pool._scale_buffer[0, layer], pool._scale_buffer[1, layer])
        return [section.view(self.hot + self.requests, -1) for section in sections]

    def _persist(self, layer, keys):
        if not keys:
            return
        from freetoken.kernel.triton.qsa.tier import copy_records

        state = self.layers[layer]
        views = self._views(layer)
        for start in range(0, len(keys), IO_BATCH):
            batch = keys[start:start + IO_BATCH]
            slots = torch.as_tensor(state.slots[batch], device=self.pool.device)
            packed = torch.empty((len(batch), RECORD), dtype=torch.uint8, device=self.pool.device)
            copy_records(views, slots, packed, pack=True)
            self.staging_ready.synchronize()
            self.stage[:len(batch)].copy_(packed, non_blocking=True)
            self.staging_ready.record()
            self.staging_ready.synchronize()
            for _, run in groupby(enumerate(batch), lambda item: item[1] - item[0]):
                entries = list(run)
                i, first = entries[0]
                self.store.transfer(layer * self.groups + first, self.host[i:i + len(entries)], write=True)
            for key in batch:
                state.sealed[key] = 1

    def write(self, layer_id, k, v, locations, owners, store_kv):
        """Translate logical writes, migrating an existing tail before its owner reuses the slot."""
        layer = self.pool._dense(layer_id)
        state = self.layers[layer]
        self.last_use.wait()
        # One forward runs on the engine stream. Finish outstanding speculative reads before
        # touching a reused record. Reads never publish mappings from a worker thread.
        self._finish_prediction()
        starts = np.r_[0, np.flatnonzero(np.diff(locations // RATIO)) + 1, len(locations)]
        for first in range(0, len(starts) - 1, self.hot):
            bounds = starts[first:first + self.hot + 1]
            left, right = bounds[0], bounds[-1]
            keys = (locations[bounds[:-1]] // RATIO).tolist()
            complete = locations[bounds[1:] - 1] % RATIO == RATIO - 1
            closed = [key for key, full in zip(keys, complete) if full]
            previous = {}
            for key, row in zip(keys, bounds[:-1]):
                if locations[row] % RATIO == 0:
                    state.forget(key)
                else:
                    tail = state.slots[key]
                    if tail < self.hot or state.tails[owners[row]] != key:
                        raise RuntimeError(f"missing QSA tail for group {key}")
                    previous[key] = int(tail)
            state.reserve(closed)
            for key, row, full in zip(keys, bounds[:-1], complete):
                owner = owners[row]
                if full:
                    if key in previous:
                        for view in self._views(layer):
                            view[state.slots[key]].copy_(view[previous[key]])
                        state.tails[owner] = -1
                else:
                    old = state.tails[owner]
                    if old != -1 and old != key:
                        # A cancelled request can leave a partial group in this request slot.
                        if state.slots[old] == self.hot + owner:
                            state.forget(old)
                    state.tails[owner] = key
                    state.slots[key] = self.hot + owner
            loc = locations[left:right]
            dest = state.slots[loc // RATIO] * RATIO + loc % RATIO
            store_kv(k[left:right], v[left:right], torch.as_tensor(dest, device=k.device), layer_id)
            self._persist(layer, closed)

    def prefetch(self, layer, request_ids):
        if not self.prediction:
            return
        state = self.layers[layer]
        for uid in request_ids:
            for key, version in self.previous[layer].get(uid, ()):
                if len(self.pending) >= IO_BATCH:
                    return
                if state.versions[key] == version and state.sealed[key] and state.slots[key] < 0 and key not in self.pending:
                    buf = bytearray(RECORD)
                    future = self.io.submit(self.store.transfer, layer * self.groups + key, buf)
                    self.pending[key] = (future, buf, version)

    def _finish_prediction(self):
        for future, _, _ in self.pending.values():
            # Unused speculative reads cannot fail a request that does not need the page.
            future.exception()
        self.stats["unused_prefetch"] += len(self.pending)
        self.pending.clear()

    def _read_demand(self, layer, demand):
        # A prefetch hit can interrupt either the file extent or the destination rows.
        runs = []
        previous_row = previous_key = -2
        for row, key in demand:
            if row == previous_row + 1 and key == previous_key + 1:
                runs[-1][1] += 1
            else:
                runs.append([row, row + 1, key])
            previous_row, previous_key = row, key

        def read(extents):
            for first, end, key in extents:
                self.store.transfer(layer * self.groups + key, self.host[first:end])

        # Warm page-cache reads usually cost less than a handoff to a worker.
        if len(runs) <= IO_WORKERS or self.store.memory is not None:
            read(runs)
        else:
            width = (len(runs) + IO_WORKERS - 1) // IO_WORKERS
            futures = [self.io.submit(read, runs[i:i + width]) for i in range(0, len(runs), width)]
            # Drain every writer to the pinned stage before exposing an error to the scheduler.
            for future in futures:
                future.exception()
            for future in futures:
                future.result()

    def _restore(self, layer, keys):
        if not keys:
            return
        from freetoken.kernel.triton.qsa.tier import copy_records

        state = self.layers[layer]
        views = self._views(layer)
        for key in keys:
            if not state.sealed[key]:
                raise QSAStorageError(f"unwritten QSA group {key} in layer {layer}")
        for start in range(0, len(keys), IO_BATCH):
            batch = keys[start:start + IO_BATCH]
            self.staging_ready.synchronize()
            demand = []
            for i, key in enumerate(batch):
                prepared = self.pending.pop(key, None)
                if prepared is not None:
                    future, data, version = prepared
                    if future.exception() is None and version == state.versions[key]:
                        memoryview(self.host[i])[:] = data
                        self.stats["prefetch_hits"] += 1
                        continue
                demand.append((i, key))
            self._read_demand(layer, demand)
            packed = self.stage[:len(batch)].to(self.pool.device, non_blocking=True)
            slots = torch.as_tensor(state.slots[batch], device=self.pool.device)
            copy_records(views, slots, packed, pack=False)
            self.staging_ready.record()
        self.stats["miss_groups"] += len(keys)

    def attend(self, layer_id, indices, md, q):
        """Run the resident attention kernel over the original selection and a parallel slot table."""
        from freetoken.kernel.triton.qsa import qsa_sparse_paged_attention
        from freetoken.kernel.triton.qsa.tier import physical_groups

        layer = self.pool._dense(layer_id)
        keys_buffer = self.pool.k_cache(layer_id)
        values_buffer = self.pool.v_cache(layer_id)
        state = self.layers[layer]
        # Expansion emits four consecutive tokens per full group, then the causal tail.
        groups = physical_groups(indices, md.token_to_req, md.block_table,
                                 self.pool._page_size, RATIO).cpu().numpy()
        out = torch.empty_like(q)

        def consume(lo, hi):
            selected = groups[lo:hi]
            keys = np.unique(selected)
            keys = keys[keys >= 0]
            normal = keys[state.slots[keys] < self.hot]
            if len(normal) > self.hot:
                if hi == lo + 1:
                    raise ValueError("QSA hot pool cannot hold one native selection")
                mid = (lo + hi) // 2
                consume(lo, mid)
                consume(mid, hi)
                return
            misses = normal[state.slots[normal] < 0].tolist()
            self.stats["required_groups"] += len(keys)
            state.reserve(normal.tolist())
            try:
                self._restore(layer, misses)
            except BaseException:
                for key in misses:
                    state.drop_hot(key)
                raise
            slots = torch.as_tensor(state.slots[selected], device=q.device)
            tokens = indices[lo:hi]
            if self.pool.trace is not None:
                self.pool.trace.consume()
            qsa_sparse_paged_attention(
                q[lo:hi], keys_buffer, values_buffer, tokens, md.block_table, md.token_to_req[lo:hi], out[lo:hi],
                kv_format=self.pool.kv_format, k_scale=self.pool.k_scale(layer_id), v_scale=self.pool.v_scale(layer_id),
                profile_rows=q.shape[0], hot_slots=slots,
            )

        consume(0, len(q))
        if md.is_decode and self.prediction:
            previous = self.previous[layer]
            for uid, row in zip(md.request_ids, groups):
                keys = row[row >= 0]
                previous[uid] = list(zip(keys.tolist(), state.versions[keys].tolist()))
                previous.move_to_end(uid)
            while len(previous) > self.requests:
                previous.popitem(last=False)
        self._finish_prediction()
        self.last_use.record()
        return out

    def discard_pages(self, bases):
        # The scheduler owns these private pages exclusively. Drain speculative readers
        # before invalidating even dirty groups left behind by a failed write.
        self._finish_prediction()
        if self.pool.trace is not None:
            self.pool.trace.discard_pending()
        per_page = self.pool._page_size // RATIO
        for state in self.layers:
            for base in bases:
                first = base // RATIO
                for key in range(first, first + per_page):
                    state.forget(key)

    def reset(self, groups):
        # An idle rebuild is an epoch boundary. All IO and attention consumers finish
        # before a new layer stride or a fresh group version can reuse an address.
        self._finish_prediction()
        self.staging_ready.synchronize()
        self.last_use.synchronize()
        states = [LayerSlots(groups, self.hot, self.requests) for _ in self.layers]
        self.store.resize(len(states) * groups)
        self.layers = states
        self.groups = groups
        for previous in self.previous:
            previous.clear()

    def metrics(self):
        return dict(**self.stats, **self.store.stats, hot_groups=self.hot,
                    logical_groups=self.groups, hot_bytes=self._views(0)[0].shape[0] * PAYLOAD * len(self.layers),
                    pinned_bytes=self.stage.numel(), backing_bytes=self.groups * RECORD * len(self.layers),
                    gpu_peak_allocated=torch.cuda.max_memory_allocated(self.pool.device))

    def close(self):
        self.io.shutdown(wait=True)
        self.staging_ready.synchronize()
        self.last_use.synchronize()
        self.store.close()
