# Follow-ups (Tesla T4)

## Output lengths, all requests at once

| outputs | static tok/s | continuous tok/s | static batch | continuous batch | speedup | in each run |
|---|---|---|---|---|---|---|
| equal | 1938 ± 96 | 1920 ± 78 | 32.0 | 31.9 | 0.99x | 0.99, 0.99, 0.99 |
| uniform | 1343 ± 106 | 1629 ± 156 | 17.5 | 28.4 | 1.21x | 1.25, 1.19, 1.20 |
| skewed | 461 ± 67 | 1116 ± 187 | 5.3 | 19.6 | 2.43x | 2.52, 2.65, 2.12 |

## Load, relative to continuous batching

| load | requests/s | TTFT p50 (ms) | TTFT p99 (ms) | ITL p50 (ms) | ITL p99 (ms) | TTFT p99 in each run |
|---|---|---|---|---|---|---|
| 80% | 9.6 | 26 | 48 | 12 | 27 | 101, 47, 44 |
| 95% | 11.3 | 31 | 1,259 | 14 | 29 | 1412, 667, 624 |

## Shared 256-token prefix, live traffic

| load | requests/s | config | tokens computed | TTFT p50 (ms) | TTFT p99 (ms) | ITL p50 (ms) | ITL p99 (ms) |
|---|---|---|---|---|---|---|---|
| 75% | 7.8 | cache off | 151,566 | 26 | 48 | 11 | 24 |
| 75% | 7.8 | cache on | 86,286 | 24 | 39 | 11 | 22 |
| 95% | 9.9 | cache off | 151,566 | 30 | 51 | 14 | 29 |
| 95% | 9.9 | cache on | 86,286 | 27 | 46 | 13 | 25 |
