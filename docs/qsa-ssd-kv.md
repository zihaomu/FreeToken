# Tiered QSA KV on Radeon AI PRO R9700

Serve Qwen4-35B-A3B-NVFP4 with a bounded main KV allocation on a single GPU. Supply a directory on the desired filesystem. The engine creates a private, unlinked file, uses `posix_fallocate` to reserve its space, and releases it when the engine exits.

```sh
python -m freetoken --model /model --text-model-only --moe-strategy fused \
  --ple-backend disk --kv-cache-dtype nvfp4 --qsa-indexer-dtype fp8 \
  --max-running-requests 2 --max-prefill-length 1024 \
  --max-seq-len-override 131072 --num-tokens 131072 --graph 0 \
  --qsa-kv-backing /mnt/nvme --qsa-hot-groups 1536 --enable-timings-report
```

Use the same command with `--qsa-kv-backing ram` for a host-memory control. Omit the two tier options for the resident control. The prototype runs eager text inference with TP=1 and speculative decoding disabled. `--qsa-kv-prefetch` enables the preceding-step predictor. Native QSA always chooses the final read set.

## Layout and lifetime

The scheduler continues to allocate logical 64-token pages. The GPU holds the full FP8 compressed index, position data, GDN state and snapshots. Each of the ten QSA layers has an independent hot pool, plus one slot per request-table row for open groups. The file offset for a four-token group is `4096 * (layer_slot * logical_group_count + physical_token_slot // 4)`. The logical capacity includes one dummy scheduler page.

| Bytes within a record | Contents |
|---|---|
| 0–1023 | K codes |
| 1024–2047 | V codes |
| 2048–2175 | K E4M3 scales |
| 2176–2303 | V E4M3 scales |
| 2304–4095 | Zero padding |

All four sections follow token, head, channel order. A compact GPU group occupies 2,304 bytes. The existing NVFP4 writer quantizes each new row once. After group closure the tier copies the four encoded sections to the backing store. Short transfers are completed and an I/O error is retried once. An unwritten record cannot become an eviction source. A permanent transfer error terminates the affected in-flight batch with a storage error. The scheduler releases its private pages and GDN slots without publishing the partially updated state. The file is a live-engine cache and restarting the server starts a fresh generation.

Shared radix prefixes use the same scheduler physical groups. Writing a new group at offset zero advances that group's generation. Pending reads never publish a GPU mapping from a worker thread. Workers finish before a record is overwritten. The engine stream orders slot reuse after attention, a HIP event guards pinned-buffer reuse, and a failed demand read invalidates the reserved mapping. Idle rebuild drains I/O, resets logical mappings and resizes the backing store. Prefix and GDN snapshot retention continue to follow the scheduler's existing policy.

Prefill groups each chunk's queries by their real selection. When their union exceeds the hot budget the tier recursively splits the query rows. The attention kernel uses the original expanded indices, masks, order and split-K geometry, with one hot-slot lookup per four columns. The hot pool must fit a full selection plus one causal-tail group, or 513 closed groups on this model. The staging buffer holds 128 aligned pages (512 KiB pinned). Up to eight host reader threads submit buffered file reads. Buffered reads may be satisfied by the filesystem cache.

## Reproduce the measurements

Start the resident control with `--qsa-trace /tmp/qsa.jsonl` to collect a new trace. Each record includes request ID, query position, dense QSA layer number, phase, submission time on the host and native logical group IDs. All decode rows are sampled. Prefill samples every 64th query and the last query of each score chunk. The copy runs before the scratch buffer can be reused. A bounded queue drops samples under backpressure and records the drop count. GPU events timestamp the layer plan, selection and first attention consumption. Tiered traces attach the group and I/O counts for the entire layer batch.

```sh
python benchmarks/qsa_kv_serve.py --url http://127.0.0.1:1919 \
  --tokenizer /model/tokenizer-compat/tokenizer.json --dataset /data/gsm8k-8k.jsonl \
  --length 8192 32768 --reps 3 > timings.jsonl
python benchmarks/qsa_kv_replay.py /tmp/qsa.jsonl --backing /mnt/nvme \
  --hot 1536 --inflight 128 --workers 8 --window-ms 1
```

Use a dedicated server for the streaming benchmark. It flushes the prefix cache before each initial request and appends a tool result after a 200 ms pause. It records first-token latency and observed single-token intervals, along with the scheduler's prompt, cached-token and decode timing. The engine logs cumulative KV read/write bytes, PLE requested payload bytes, the hot allocation, peak tensor allocation and pinned staging at a successful cache flush.

Replay uses one request's observed layer arrival times and all its complete-group selections. Each policy starts with empty hot slots. All policies use the same hot capacity, worker count, in-flight limit and prefetch window. The oracle sees the next true selection at the start of that window. Record preparation and page-cache conditioning precede the measured interval. The batch-ready measurement includes accumulated queue delay, selected-ID return, all reads, H2D, scatter and stream completion. Service time excludes inherited queue delay. The window is an experiment parameter. `--cold` requests cold file pages at the start of replay. Pages can warm during the run. `--record-bytes 2304` tests compact records. `--backing ram` measures the host-memory path. Report submitted bytes and Linux process storage-read bytes separately.


Use `--observed-window` to replay the measured plan, selection and attention times from a resident trace. For a fixed window, `--window-ms` sets the lead before selection, and `--consume-slack-ms` sets the additional time until attention. Use `--repeat 3` to rotate policy order across trials. To inspect the per-layer reuse curve for a single request, run the following command.

```sh
python benchmarks/qsa_kv_replay.py /tmp/qsa.jsonl --request 1 \
  --capacity-curve 513 768 1024 1536 2048 4096 8192
```
