# First run (superseded)

These numbers compare continuous batching with a static baseline that was too weak. The
per-step token budget also capped how many requests a static batch could start with, so
"32-sequence" batches started with about 7. The 4.1x this gave is not a fair comparison.
See [`../suite-T4`](../suite-T4) for the corrected one.
The script behind these files is `src/minivllm/bench.py` at commit `0175266`.
