# Increment 7B.1 controlled synthetic performance report

Command: `.venv/Scripts/python.exe scripts/benchmark_increment7b1_synthetic.py`. Environment: Windows 10 build 26300, Python 3.11.9. Input: deterministic synthetic PaySim-shaped rows only, four rows per source step and repeated source IDs. No selected dataset was read or trained. `stream` reverses source order, externally sorts 256-row runs with fan-in eight, uses SQLite history and consumes feature rows without materializing all output. `reference` is the quadratic in-memory parity oracle and materializes output.

| Mode | Synthetic rows | Elapsed seconds | Python traced peak bytes |
| --- | ---: | ---: | ---: |
| Reference | 400 | 0.146413 | 275,436 |
| Reference | 800 | 0.193611 | 528,884 |
| Stream | 400 | 0.481074 | 109,163 |
| Stream | 800 | 0.863880 | 167,830 |
| Stream | 4,000 | 4.938562 | 313,162 |

The streamed path has higher fixed SQLite/disk overhead on these tiny inputs. The code removes repeated full-history scans: external sorting is `O(N log N)` and indexed aggregation is `O(N)` operations for fixed features. These measurements are **not** a verified full-dataset speedup or memory budget. `tracemalloc` starts after the synthetic input tuple is constructed and does not include SQLite/native allocations, OS page cache, temporary disk volume or model matrices. Hardware contention and cache state were not controlled. Do not extrapolate to PaySim's 6,362,620, ULB's 284,807 or IBM HI-Small's 5,078,345 measured source rows. Before 7B.2, run controlled larger synthetic stress tests, measure process RSS and scratch disk, exercise extreme equal-bin cardinality, and verify Kaggle CPU/GPU quotas and wall-clock limits.

## Source-integrity hardening probe

After registering accepted and excluded identities in one SQLite primary-key table, the same command on Windows/Python 3.11.9 produced the following controlled synthetic results. These are a fresh probe, not a direct speedup comparison because host load and caches were uncontrolled.

| Mode | Synthetic rows | Elapsed seconds | Python traced peak bytes |
| --- | ---: | ---: | ---: |
| Reference | 400 | 0.107199 | 275,436 |
| Reference | 800 | 0.217147 | 528,884 |
| Stream | 400 | 0.424197 | 109,202 |
| Stream | 800 | 0.839566 | 170,265 |
| Stream | 4,000 | 4.788764 | 329,334 |

The new identity registration uses one indexed insertion per input row, with a keyed lookup only on collision. It does not scan prior source rows. The exclusions and complete-stream receipt add bounded indexed work, but this probe measures the feature stream alone; full ingestion, source file I/O, process RSS and scratch-disk usage remain unmeasured.

Increment 7B.2 has measured **small synthetic** native model-worker process-tree RSS and elapsed time in `REAL_ESTIMATOR_VALIDATION_REPORT.md`. These numbers include native XGBoost/LightGBM libraries but do not cover full PaySim/ULB/IBM feature-store construction, complete fold matrices or Kaggle. No public-dataset throughput, peak memory or scratch-disk claim is made.
