# Long prompts (Tesla T4)

## 512-token prompts, 7.4 requests/s

| tokens per step | ITL p50 | ITL p99 | ITL p99.9 | longest gap | short requests stalled > 100 ms | short: TTFT p99 | long: TTFT p50 |
|---|---|---|---|---|---|---|---|
| 256 | 11 | 19 | 22 | 27 | 0% | 52 | 55 |
| 512 | 11 | 20 | 23 | 25 | 0% | 41 | 42 |
| 1024 | 11 | 19 | 22 | 24 | 0% | 33 | 24 |
| no chunking | 11 | 19 | 21 | 25 | 0% | 34 | 23 |

## 1,024-token prompts, 5.1 requests/s

| tokens per step | ITL p50 | ITL p99 | ITL p99.9 | longest gap | short requests stalled > 100 ms | short: TTFT p99 | long: TTFT p50 |
|---|---|---|---|---|---|---|---|
| 256 | 11 | 20 | 23 | 25 | 0% | 87 | 93 |
| 512 | 11 | 21 | 24 | 27 | 0% | 51 | 60 |
| 1024 | 11 | 23 | 29 | 32 | 0% | 42 | 48 |
| no chunking | 11 | 23 | 29 | 30 | 0% | 37 | 30 |

## 2,048-token prompts, 3.2 requests/s

| tokens per step | ITL p50 | ITL p99 | ITL p99.9 | longest gap | short requests stalled > 100 ms | short: TTFT p99 | long: TTFT p50 |
|---|---|---|---|---|---|---|---|
| 256 | 11 | 21 | 25 | 28 | 0% | 172 | 166 |
| 512 | 11 | 23 | 27 | 30 | 0% | 100 | 105 |
| 1024 | 11 | 27 | 38 | 49 | 0% | 69 | 82 |
| no chunking | 11 | 22 | 58 | 83 | 0% | 67 | 56 |

## 4,096-token prompts, 1.8 requests/s

| tokens per step | ITL p50 | ITL p99 | ITL p99.9 | longest gap | short requests stalled > 100 ms | short: TTFT p99 | long: TTFT p50 |
|---|---|---|---|---|---|---|---|
| 256 | 14 | 28 | 32 | 38 | 0% | 376 | 320 |
| 512 | 14 | 32 | 38 | 50 | 0% | 206 | 222 |
| 1024 | 13 | 38 | 53 | 78 | 0% | 155 | 176 |
| no chunking | 14 | 28 | 160 | 257 | 42% | 167 | 157 |

Times are in ms, over the 768 requests of 3 workloads.
