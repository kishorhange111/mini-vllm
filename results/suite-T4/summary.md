## 1. Fair baseline (all requests at once)

| config | runs | tok/s (95% CI) | mean batch | mean latency (s) | preemptions | tokens through the model |
|---|---|---|---|---|---|---|
| static-capped | 1 | 364 | 4.1 | 47.6 | 0 | 105,058 |
| static 32 | 5 | 1305 ± 15 | 17.7 | 13.7 | 0 | 101,428 |
| continuous 32 | 5 | 1574 ± 34 | 28.7 | 11.6 | 0 | 101,428 |
| continuous 128 | 5 | 2035 ± 24 | 81.0 | 10.7 | 0 | 101,428 |
| continuous 128, small pool | 5 | 1744 ± 16 | 39.9 | 10.9 | 86 | 124,313 |
| prefix cache off | 5 | 1599 ± 24 | 74.8 | 13.4 | 21 | 161,015 |
| prefix cache on | 5 | 1798 ± 39 | 78.9 | 11.7 | 0 | 87,199 |

Continuous over static, both with 32 slots: **1.21 ± 0.02x**

Prefix cache: 1.12 ± 0.02x throughput, 0.54 ± 0.00x the tokens computed

## 2. Live traffic (Poisson arrivals, 32 slots)

| load (x static capacity) | requests/s | config | TTFT p50 (s) | TTFT p99 (s) | ITL p50 (ms) | ITL p99 (ms) | tok/s |
|---|---|---|---|---|---|---|---|
| 0.5 | 4.8 | static 32 | 1.62 | 7.40 | 11 | 55 | 575 |
| 0.5 | 4.8 | continuous 32 | 0.02 | 0.12 | 10 | 48 | 583 |
| 0.75 | 7.2 | static 32 | 1.51 | 3.34 | 11 | 18 | 813 |
| 0.75 | 7.2 | continuous 32 | 0.02 | 0.04 | 11 | 22 | 859 |
| 1.0 | 9.5 | static 32 | 1.70 | 3.70 | 13 | 19 | 1065 |
| 1.0 | 9.5 | continuous 32 | 0.03 | 0.04 | 12 | 25 | 1110 |
| 1.25 | 11.9 | static 32 | 3.02 | 6.59 | 13 | 19 | 1153 |
| 1.25 | 11.9 | continuous 32 | 0.03 | 0.50 | 15 | 30 | 1353 |

## 3. Token budget per step (1x static capacity, 128 slots)

| budget | TTFT p50 (s) | TTFT p99 (s) | ITL p50 (ms) | ITL p99 (ms) | tok/s |
|---|---|---|---|---|---|
| 256 | 0.04 | 0.10 | 13 | 27 | 1114 |
| 512 | 0.03 | 0.05 | 12 | 25 | 1107 |
| 1024 | 0.03 | 0.04 | 12 | 25 | 1121 |
| 2048 | 0.03 | 0.04 | 12 | 25 | 1116 |
| 4096 | 0.03 | 0.05 | 12 | 26 | 1106 |

## 4. Against vLLM

| slots | vLLM tok/s | mini-vllm tok/s | mini-vllm / vLLM |
|---|---|---|---|
| 32 | 2156 ± 61 | 1574 ± 34 | 73 ± 2% |
| 128 | 2401 ± 92 | 2035 ± 24 | 85 ± 4% |

vLLM 0.35.0, same requests, token budget and precision.

## 5. Where the time goes

| config | ms per step | schedule | batch | model | update |
|---|---|---|---|---|---|
| static-capped | 11.4 | 0% | 4% | 96% | 0% |
| static 32 | 13.5 | 1% | 5% | 93% | 1% |
| continuous 32 | 18.2 | 1% | 6% | 92% | 1% |
| continuous 128 | 39.7 | 4% | 5% | 90% | 1% |
| continuous 128, small pool | 22.9 | 2% | 6% | 92% | 1% |
| prefix cache off | 46.7 | 3% | 5% | 91% | 1% |
| prefix cache on | 43.9 | 3% | 6% | 90% | 1% |

Fit over all steps: model time = 8.5 ms + 18.9 us per new token + 0.69 us per context token (R² = 0.95).
