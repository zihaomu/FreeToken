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

## Launch four independent 1M contexts on one R9700

The run used the `RadixArk/Qwen4-35B-A3B-NVFP4` checkpoint, a gfx1201 R9700 with 29.86 GiB of VRAM, and an ext4 filesystem on a Samsung 9100 PRO. The server preallocates a 40.04 GiB file for this configuration. Point `QSA_SSD_DIR` at a writable directory on the NVMe drive with at least 41 GiB free.

Run the following from the root of this branch. Mount the complete checkpoint, including its `tokenizer-compat` directory. The benchmark host used a local FreeToken environment with PyTorch 2.14.0+rocm10.1.0, Triton 3.8.0 and the ROCm extensions already built. On that host, the image can be recreated from the stopped environment with `docker commit ft-rdna4-qwen4-test freetoken-qsa-r9700:local`. On another host, set `QSA_IMAGE` to a prepared FreeToken ROCm image with these dependencies and Python at `/opt/venv/bin/python`.

```bash
QSA_IMAGE=${QSA_IMAGE:-freetoken-qsa-r9700:local}
QSA_MODEL_DIR=${QSA_MODEL_DIR:-"$PWD/../hf-models/RadixArk/Qwen4-35B-A3B-NVFP4"}
QSA_SSD_DIR=${QSA_SSD_DIR:-"$PWD/../qsa-ssd-data"}
QSA_RENDER_NODE=${QSA_RENDER_NODE:-/dev/dri/renderD128}
gpu_id=$(cat "/sys/class/drm/${QSA_RENDER_NODE##*/}/device/unique_id")
mkdir -p "$QSA_SSD_DIR"

docker run -d --name ft-qsa-4m --network none --shm-size 16g \
  --device /dev/kfd --device "$QSA_RENDER_NODE" \
  -e "ROCR_VISIBLE_DEVICES=GPU-$gpu_id" \
  -e PYTORCH_ROCM_ARCH=gfx1201 -e FREETOKEN_ROCM_ARCH=gfx1201 \
  -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1 -e PYTHONPATH=/src/python \
  -v "$PWD:/src:ro" -v "$QSA_MODEL_DIR:/model:ro" -v "$QSA_SSD_DIR:/study" \
  "$QSA_IMAGE" /opt/venv/bin/python -m freetoken \
    --model /model --text-model-only --moe-strategy fused --ple-backend disk \
    --graph 0 --enable-timings-report --kv-cache-dtype nvfp4 --qsa-indexer-dtype fp8 \
    --max-prefill-length 512 --max-running-requests 4 \
    --max-seq-len-override 1048576 --num-tokens 4198400 \
    --host 127.0.0.1 --port 18746 --qsa-kv-backing /study --qsa-hot-groups 32768
```

`--max-seq-len-override` sets the per-request window, including output tokens. `--num-tokens` sizes the pool shared by all four requests and includes 4,096 extra tokens for scheduling. The index stays in FP8 on the GPU. Each QSA layer keeps 32,768 hot groups on the GPU and fetches missing main KV from the SSD on demand. In earlier runs, 1,024-token prefill chunks with 65,536 or 98,304 hot groups exhausted GPU memory while allocating the indexer's 128 MiB temporary buffer.

The server listens on the container's loopback interface. After `docker logs ft-qsa-4m` reports that the API is ready, check its health from inside the container. To run the benchmark, place a JSONL file named `corpus.jsonl` with at least four GSM8K-style `{"question": "..."}` records in `QSA_SSD_DIR`. Run the client against a dedicated server because it flushes the prefix cache.

```bash
docker exec ft-qsa-4m curl -fsS http://127.0.0.1:18746/health
docker exec ft-qsa-4m /opt/venv/bin/python /src/benchmarks/qsa_kv_4x1m.py \
  --tokenizer /model/tokenizer-compat/tokenizer.json --dataset /study/corpus.jsonl \
  --length 1048448 > "$QSA_SSD_DIR/four-streams.jsonl"
```

On December 8, 2026, four distinct 1,048,448-token prompts each generated 32 tokens and then resumed twice for 64 tokens per client. Decode throughput during the overlap of all four resumed streams was **44.02 tok/s** (43.79 and 44.43 tok/s by round). Including request submission and first-token waits, the two resumed batches delivered **22.32 output tok/s**. The 504 observed inter-token gaps had P50/P95/P99 of 83.89/102.14/195.22 ms. For the initial uncached batch, the four first tokens arrived 30.1, 59.5, 88.2 and 117.4 minutes after submission.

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

Prefill groups each chunk's queries by their real selection. When their union exceeds the hot budget the tier recursively splits the query rows. The attention kernel uses the original expanded indices, masks, order and split-K geometry, with one hot-slot lookup per four columns. The hot pool must fit a full selection plus one causal-tail group, or 513 closed groups on this model. The staging buffer holds 128 aligned pages (512 KiB pinned). One Triton dispatch translates each layer's expanded selection to 32-bit physical group IDs. A second kernel packs or restores the K/V codes and scales for an entire I/O batch in one dispatch. The host merges reads when both the file records and their destination rows are consecutive. The caller handles RAM reads and file reads with up to eight extents. Larger file reads are divided among up to eight workers. Buffered reads may be satisfied by the filesystem cache.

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

## R9700 measurements, 2026-12-07

One 29.86 GiB Radeon AI PRO R9700 (gfx1201), Samsung 9100 PRO 4 TB on ext4, PyTorch 2.14.0+rocm10.1.0 and Triton 3.8.0. The RadixArk checkpoint revision was `7d83fac3c8f038eebf69d6373e332853fb5001a7`. All tier comparisons used the same fused MoE, disk PLE and NVFP4 main KV with FP8 QSA index.

### End-to-end streaming

Logical capacity was 131,072 tokens, with up to two running requests, 1,024-token prefill chunks and eager decoding. For the serial test the tier held 1,536 closed groups per layer. The benchmark warmed both prompt and resume paths, then sent three GSM8K-derived 8,192-token prompts with 64 output tokens apiece. There were 189 individual inter-token intervals per mode. Each resume added a tool result, reused 8,128 prompt tokens, and generated 16 more tokens. Resume quantiles in this table use three samples.

| Storage | Initial TTFT P50 (s) | Decode tok/s | Token interval P50 / P95 / P99 (ms) | Resume TTFT P50 / P95 / P99 (ms) | Output tok/s incl. initial prompt |
|---|---:|---:|---:|---:|---:|
| GDDR6 | 2.324 | 35.33 | 28.13 / 35.11 / 37.02 | 126.27 / 140.40 / 141.66 | 15.60 |
| RAM | 5.333 | 25.31 | 39.63 / 47.18 / 49.77 | 304.10 / 312.88 / 313.66 | 8.12 |
| SSD demand | 6.225 | 22.62 | 45.78 / 51.56 / 55.77 | 318.01 / 345.30 / 347.73 | 7.19 |
| SSD previous step | 6.101 | 20.23 | 49.05 / 53.88 / 56.79 | 350.06 / 372.95 / 374.99 | 6.92 |

All three tier modes generated the same text as the resident control for all six measured requests. The measured SSD demand requests submitted 1,217,912,832 KV read bytes and 256,327,680 KV write bytes. PLE independently requested 51,290,112 payload bytes. The single-request preceding-step predictor issued no additional reads in this configuration because the previous selection remained hot.

### Faster SSD demand reads and GPU record transfers

Three same-card A/B pairs compared the SSD tier at `d6bc30c` with grouped demand reads and fused GPU address translation and record transfers. Each process warmed up before measuring the same three 8,192-token prompts, 64-token greedy outputs and 16-token continuations. The pooled comparison has nine initial requests, nine resumes and 567 observed inter-token intervals per version. Each pair used eager decoding, a 131,072-token logical pool, 1,536 hot groups per QSA layer and demand reads. The third pair confirmed the final implementation at 22.40 and 23.32 decode tok/s. The larger hot pool and the resident control each used one three-prompt run.

| Configuration | Prefill tok/s | Decode tok/s | Initial TTFT P50 (s) | Token interval P50 / P95 / P99 (ms) | Resume TTFT P50 / P95 / P99 (ms) |
|---|---:|---:|---:|---:|---:|
| Original, 1,536 hot groups | 1,329 | 21.72 | 6.17 | 45.94 / 51.61 / 55.82 | 328.07 / 362.96 / 363.03 |
| Optimized, 1,536 hot groups | 1,886 | 23.59 | 4.36 | 43.13 / 46.79 / 49.26 | 263.89 / 271.79 / 272.38 |
| Optimized, 2,112 hot groups | 2,718 | 26.06 | 3.02 | 39.02 / 41.67 / 42.88 | 167.52 / 169.62 / 169.80 |
| Resident eager control | 3,488 | 30.23 | 2.36 | 33.68 / 34.83 / 35.16 | 142.11 / 143.11 / 143.19 |

In a separate three-prompt run, retaining the GPU changes and reverting only the host reader to one task per record yielded 22.99 decode tok/s, 4.61 s median initial TTFT and 53.36 ms token-interval P99. Both 1,536-group versions in the paired comparison requested 1,161.49 MiB of KV reads per three-prompt run and produced identical greedy text. Adding 576 groups per layer cost 12.66 MiB across ten layers and eliminated KV reads for this serial 8K workload. At concurrency two, `ft bench serve` completed all four GSM8K requests (32,167 input and 256 output tokens) with total output throughput rising from 7.42 to 10.58 tok/s. Its median TTFT fell from 9.82 to 6.65 s.

A 32,768-token input with 4,096 hot groups per layer exercised a larger working set. Both versions requested 6,231.46 MiB of KV reads across the initial prompt and its continuation and produced identical greedy text. Prefill rose from 923 to 1,315 tok/s, TTFT fell from 35.54 to 24.98 s, and decode rose from 21.03 to 22.37 tok/s. The 63 measured token intervals had P50/P95/P99 of 48.40/51.82/55.01 ms before and 45.08/49.53/50.49 ms after. The one resumed request reused 32,704 tokens and reached its first token in 404 versus 260 ms.

On a separate instrumented 8K prompt and continuation, the mean host time inside the tier's attention call fell from 0.98 to 0.67 ms per decode layer. Restoring missing records accounted for 0.47 and 0.26 ms respectively, at 11.24 misses per layer in both versions. The optimized host demand read accounted for 0.16 ms per layer. These nested intervals include waits for queued GPU work.

A host-only replay fed both readers the same 630 layer selections and 73.70 MiB of logical reads. Warm page-cache reads took 145 versus 82 ms in total and produced zero physical read bytes. After `fdatasync` and `POSIX_FADV_DONTNEED`, total read time fell from 171 to 100 ms and per-layer read P99 fell from 3.72 to 1.46 ms. Physical reads were 79.66 and 78.95 MiB. Values are medians of three trials. The optimized tier also matched the resident reference on all 150 Top-k, 150 attention and 15 final-logit tensor hashes at 513 hot groups.

### Allocated capacity

| Logical tokens | Hot groups per layer | GDDR6 control free after initialization | SSD free after initialization | Work exercised |
|---:|---:|---:|---:|---|
| 131,072 | 1,536 | 5.47 GiB | 6.14 GiB | Serial 8K generation and prefix resume |
| 1,048,576 | 32,000 | 0.28 GiB | 5.22 GiB | SSD served a 130,944-token prompt, its continuation and two concurrent prefix forks |
| 1,179,648 | 8,000 | Allocation failed | 5.69 GiB | SSD served a 32,768-token prompt and a continuation |

The 1,048,576-token pool reserved 10,738,073,600 file bytes and 737,349,120 bytes of hot main KV. The long initial prompt crossed the 128,000-token hot budget and generated 16 tokens in 62.83 s including prefill. Its continuation reused 130,880 tokens and completed in 1.10 s including generation. The two concurrent branches each reused 130,944 tokens. The larger resident pool failed when another 780 MiB allocation met 304 MiB of free device memory. These capacities are aggregate scheduler tokens. The longest prompt served in this study was 130,944 tokens.

### Correctness and recovery

An instrumented resident run and an SSD run with 513 hot groups processed the same 2,243-token input and its continuation. All 150 native Top-k tensors, 150 QSA attention tensors and 15 full final-logit tensors had identical byte hashes. The pool test also compares stored codes and scales byte for byte, covers 3/4/5 and 63/64/65 boundaries, and exercises append, fork, slot reuse, failed demand reads, stale prediction and idle rebuild. In HTTP fault injection, both a permanent read error and a permanent write error returned a terminal `kv_storage_error`. The same worker then served short and long requests after each fault.

### Decode selection reuse

One resident decode trace per context supplied 63 observed steps across ten layers. The table measures overlap with the immediately preceding step and the selected-group LRU hit rate, excluding the first observation in each layer. New KV writes, cache sharing across requests and prefill traffic are outside this particular trace model.

| Input tokens | Previous-step overlap | 513 hot groups | 1,024 | 1,536 | 4,096 |
|---:|---:|---:|---:|---:|---:|
| 8,192 | 72.4% | 72.5% | 91.9% | 95.7% | 95.9% |
| 32,768 | 63.9% | 63.9% | 78.1% | 82.7% | 90.0% |
| 130,944 | 65.8% | 65.8% | 80.4% | 84.8% | 88.5% |

### Concurrent requests and graph reference

Two clients replayed distinct 8K prompts and then appended tool results to their own cached prefixes. The resume distribution uses 20 requests per mode. The separate FreeToken serving benchmark ran four GSM8K requests at concurrency two, with 64 generated tokens each.

| Storage | Concurrent resume TTFT P50 / P95 / P99 (ms) | Concurrent resume token interval P99 (ms) | ft bench output tok/s | Sampled device peak (GiB) |
|---|---:|---:|---:|---:|
| GDDR6 | 173.82 / 279.06 / 292.27 | 72.72 | 16.89 | 25.15 |
| SSD previous step | 378.18 / 628.09 / 703.84 | 172.07 | 7.45 | 25.77 |

With two active 8K requests the sampled whole-device peak was higher for the SSD path, even though its fixed main-KV allocation was smaller. The monitor read the DRM VRAM counter every 100 ms across loading and serving.

```sh
python -m freetoken.cli bench serve --base-url http://127.0.0.1:1919 \
  --backend openai-chat --workload gsm8k --dataset-path /data/gsm8k-8k.jsonl \
  --bs 2 --num-prompts 4 --output-len 64 --ignore-eos
```

The original graph-enabled resident configuration (one request, 12,288-token pool, five inputs, 128 output tokens) measured 53.88 decode tok/s and 2.42 s median TTFT on this checkout.

### File and RAM replay

The standalone scheduling replay uses its own per-record reads and scatter path. Each replay covered 630 layer selections from one 8K request. GPU events supplied three reference times per layer, covering planning, native selection and earliest resident attention consumption. The hot budget was 1,536 groups per layer with at most 128 reads in flight and eight reader threads. The table gives the median of trial quantiles, with three rotated trials for 4 KiB layouts and one trial for each compact layout. Data-ready time counts completion of the last necessary transfer. Dispatch-ready time also includes returning and validating the actual selection. All delays start at the scheduled plan time, so they include outstanding work from earlier layers.

| Backing / record | Policy | Dispatch-ready P50 / P95 / P99 (ms) | Data-ready P99 (ms) | Data late (layers / 630) | Submitted / physical read (MiB) |
|---|---|---:|---:|---:|---:|
| RAM / 4,096 B | demand | 0.99 / 1.84 / 19.69 | 19.63 | 616 | 73.7 / 0.0 |
| RAM / 4,096 B | previous | 0.93 / 1.79 / 15.96 | 15.92 | 616 | 73.7 / 0.0 |
| RAM / 4,096 B | oracle | 0.86 / 1.62 / 10.63 | 10.59 | 603 | 73.7 / 0.0 |
| SSD warm / 4,096 B | demand | 1.04 / 9.79 / 35.05 | 34.96 | 616 | 73.7 / 0.0 |
| SSD warm / 4,096 B | previous | 1.00 / 8.81 / 33.55 | 33.45 | 616 | 73.7 / 0.0 |
| SSD warm / 4,096 B | oracle | 0.97 / 9.38 / 33.12 | 33.02 | 613 | 73.7 / 0.0 |
| SSD cold-start / 4,096 B | demand | 1.03 / 24.70 / 54.72 | 54.66 | 616 | 73.7 / 79.6 |
| SSD cold-start / 4,096 B | previous | 0.99 / 32.34 / 56.59 | 56.53 | 616 | 73.7 / 79.6 |
| SSD cold-start / 4,096 B | oracle | 0.94 / 32.98 / 57.07 | 57.00 | 607 | 73.7 / 79.5 |
| SSD warm / 2,304 B | demand | 0.94 / 12.44 / 38.22 | 38.13 | 616 | 41.5 / 0.0 |
| SSD warm / 2,304 B | previous | 1.01 / 5.49 / 30.76 | 30.67 | 616 | 41.5 / 0.0 |
| SSD warm / 2,304 B | oracle | 0.94 / 8.58 / 32.64 | 32.55 | 611 | 41.5 / 0.0 |
| SSD cold-start / 2,304 B | demand | 1.03 / 30.80 / 55.76 | 55.67 | 616 | 41.5 / 45.3 |
| SSD cold-start / 2,304 B | previous | 0.97 / 10.30 / 34.68 | 34.63 | 616 | 41.5 / 45.3 |
| SSD cold-start / 2,304 B | oracle | 0.91 / 10.31 / 34.88 | 34.83 | 605 | 41.5 / 45.3 |

The similar end-to-end RAM and buffered SSD rates under this workload put the host selection round-trip, staging and slot management on the critical path for further profiling. The storage-read counters show how much work reaches the device in cold-start and warm replay.

On the same first measured 8K prompt the resident path recorded 33.22 decode tok/s with GPU-event tracing and 33.49 tok/s with tracing off. Replay timestamps include the tracing overhead.

Longer-context sensitivity runs used a cold-start 4 KiB file, the same 1,536-group budget, a fixed 1.00 ms plan-to-selection lead and 0.25 ms selection-to-consumption budget. Each row is one 630-layer-selection replay.

| Input tokens | Policy | Batch ready P50 / P95 / P99 (ms) | Physical read (MiB) |
|---:|---|---:|---:|
| 32,768 | demand | 2.80 / 80.50 / 130.36 | 211.3 |
| 32,768 | previous | 2.40 / 56.10 / 76.94 | 213.2 |
| 32,768 | oracle | 1.81 / 44.21 / 69.44 | 212.6 |
| 130,944 | demand | 2.74 / 99.66 / 111.94 | 237.9 |
| 130,944 | previous | 2.34 / 244.81 / 257.14 | 236.8 |
| 130,944 | oracle | 1.64 / 84.33 / 97.74 | 238.3 |

### Chat tool result and cancellation

A chat request with 8,014 input tokens used the `lookup_meeting_code` schema and an example call. Both models emitted the structured call. After a 200 ms pause the client returned `73429` as a tool message. Both resident and SSD runs answered `73429`. The SSD continuation reused 8,000 tokens. With a separate zero-shot prompt both modes had responded in prose without invoking the tool. A live disconnect during SSD decoding was followed by successful generation on two forks in the same worker.
