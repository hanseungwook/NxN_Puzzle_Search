# Performance & load testing

This repo's throughput-sensitive surface is the search loop in `npuzzle.py`:
each algorithm pulls states off a frontier, generates successors, scores them
with a heuristic, and pushes them back. A regression in any of those primitives
shows up as either slower wall-clock latency or more states expanded per
solve — both are measured here.

## Running

```bash
python3 perf_tests.py            # full run + human report (~25–35s)
python3 perf_tests.py --quick    # smoke mode, fewer iterations (~5–10s)
python3 perf_tests.py --json     # machine-readable output
python3 perf_tests.py --update   # write current run as new baseline
python3 perf_tests.py --check    # compare to baseline, exit 1 on regression
```

Use `--check` in CI. Use `--update` only after an intentional perf change has
been reviewed.

## What's measured

### Workloads (`npuzzle` puzzle states)

| Workload  | State                          | Optimal solution length |
|-----------|--------------------------------|-------------------------|
| `trivial` | 1 move from goal               | 1                       |
| `easy`    | The standard easy case in main | 7                       |
| `hard`    | The "more difficult" case      | 26                      |

### Search algorithms × workloads

A* and greedy are run with both heuristics. The full matrix lives in
`SEARCH_CASES` in `perf_tests.py`.

`dfs` is **only** run on the `easy` workload. This DFS is depth-unbounded with
no cost-aware pruning, so it explores essentially the whole reachable state
space (~108k–181k states) regardless of how close the start is to the goal.
`dfs/hard` is omitted entirely — it does not terminate in reasonable time.

### Inner-loop primitives

Measured directly via `timeit` (ops/sec):

- `swap_cells` – the per-move state-rebuild
- `get_successors` – four `swap_cells` + bookkeeping
- `goal_test` – cheap tuple-equality
- `misplaced_heuristic` / `manhattan_heuristic` – per-state scoring

## KPIs

For each search case:

| KPI                | What it tells you                                       |
|--------------------|---------------------------------------------------------|
| `median_ms`        | Typical wall-clock latency to solve the puzzle          |
| `p95_ms`           | Tail latency over the iteration sample                  |
| `states_expanded`  | Algorithmic efficiency (frontier pops). Deterministic. |
| `max_frontier`     | Peak memory proxy (queue/heap size). Deterministic.    |
| `states_per_sec`   | Throughput: `states_expanded / median_seconds`          |

For each primitive:

| KPI            | What it tells you                              |
|----------------|------------------------------------------------|
| `ns_per_op`    | Per-call cost in nanoseconds                   |
| `ops_per_sec`  | Throughput, useful for cross-machine compare   |

## Baseline (captured 2026-05-09 on Linux 6.12 / Python 3.12)

These are the numbers stored in `perf_baseline.json`. They are
machine-specific — re-run `--update` whenever the baseline host changes.

### Search

| Case                       | median_ms | p95_ms   | expanded | max_frontier | states/sec |
|----------------------------|----------:|---------:|---------:|-------------:|-----------:|
| bfs/trivial                |     0.017 |    0.026 |        3 |            3 |    181,653 |
| bfs/easy                   |     1.224 |    1.381 |      153 |           90 |    125,014 |
| bfs/hard                   |  2,648.94 | 2,667.83 |  170,922 |       24,983 |     64,525 |
| dfs/easy                   |  1,933.57 | 1,936.76 |  108,310 |       42,967 |     56,016 |
| greedy_misplaced/trivial   |     0.019 |    0.021 |        2 |            3 |    107,411 |
| greedy_misplaced/easy      |     0.088 |    0.107 |        8 |            8 |     91,298 |
| greedy_misplaced/hard      |     6.594 |    7.720 |      488 |          320 |     74,008 |
| greedy_manhattan/trivial   |     0.021 |    0.025 |        2 |            3 |     96,409 |
| greedy_manhattan/easy      |     0.120 |    0.148 |        8 |            8 |     66,503 |
| greedy_manhattan/hard      |     1.108 |    1.171 |       72 |           53 |     64,983 |
| astar_misplaced/trivial    |     0.016 |    0.022 |        2 |            3 |    122,699 |
| astar_misplaced/easy       |     0.099 |    0.128 |        8 |            8 |     80,898 |
| astar_misplaced/hard       |   561.176 |  582.208 |   32,644 |       13,927 |     58,171 |
| astar_manhattan/trivial    |     0.023 |    0.035 |        2 |            3 |     88,711 |
| astar_manhattan/easy       |     0.124 |    0.137 |        8 |            8 |     64,283 |
| astar_manhattan/hard       |    33.044 |   42.250 |    1,746 |          971 |     52,839 |

### Primitives

| Primitive            |   ns/op |     ops/sec |
|----------------------|--------:|------------:|
| swap_cells           | 1,757.0 |     569,158 |
| get_successors       | 6,495.2 |     153,960 |
| goal_test            |   139.5 |   7,169,038 |
| misplaced_heuristic  | 1,333.8 |     749,739 |
| manhattan_heuristic  | 3,084.1 |     324,244 |

## Regression thresholds

Centralised in the `THRESHOLDS` dict in `perf_tests.py` — edit there to change
both the gate and the documentation source of truth.

| KPI                | Threshold | Behaviour                | Rationale |
|--------------------|-----------|--------------------------|-----------|
| `median_ms`        | +25%      | fail above baseline+25%  | Stable across runs; covers normal noise. |
| `p95_ms`           | +40%      | fail above baseline+40%  | Tail latency is intrinsically noisier with small N. |
| `states_per_sec`   | -25%      | fail below baseline-25%  | Mirrors the `median_ms` band. |
| `ops_per_sec`      | -25%      | fail below baseline-25%  | Per-primitive throughput band. |
| `states_expanded`  | 0 (exact) | fail on any change       | All algorithms are deterministic — drift means the algorithm itself changed (e.g. successor ordering, tie-breaking, dedup). Often intentional, but it must be acknowledged via `--update`. |
| `max_frontier`     | 0 (exact) | fail on any change       | Same reasoning as `states_expanded`. |
| median noise floor | 0.10 ms  | suppress sub-floor regressions | Trivial cases run in 15–30 µs; without a floor a single µs of timer jitter blows past +25%. A median regression must exceed BOTH the percentage band AND a 100 µs absolute delta to fire. |
| p95 noise floor    | 0.50 ms  | suppress sub-floor p95 spikes  | p95 with small N is "the worst single run". A one-off cold-cache outlier shouldn't gate CI. |
| throughput min median | 0.50 ms | skip throughput gate below   | `states_per_sec` is `expanded / median_seconds`; when the denominator is <1ms, microsecond noise flips it by >25%. The `median_ms` gate covers these workloads. |

### Why asymmetric

- **Latency is one-sided**: only *slower* is bad. A 50% speedup is fine and
  does not trip the gate (though it should prompt re-baselining).
- **Median vs p95**: median is the right number to gate on; p95 is informative
  for spotting tail issues but allowed a wider band so a single noisy iteration
  doesn't fail CI.
- **Deterministic counts get zero tolerance**: changing `states_expanded` or
  `max_frontier` means the search itself behaves differently. That can be a
  bug (e.g. an inadmissible heuristic that suddenly explores more) or a fix
  (e.g. better dedup). Either way it must surface and be re-baselined
  explicitly, never silently absorbed.

## Updating the baseline

Re-baseline only after an **intentional** perf-affecting change:

1. Run `python3 perf_tests.py` and visually confirm the new numbers are
   reasonable.
2. Run `python3 perf_tests.py --update`.
3. Commit `perf_baseline.json` alongside the change that caused the shift,
   with a commit message explaining *why* the numbers moved.

## Caveats

- Numbers are machine-specific. The thresholds are designed to absorb minor
  host variation but are not portable across very different hardware.
- Python's `time.perf_counter` resolution is fine here (microseconds) but the
  trivial cases run in tens of microseconds — single-digit absolute deltas in
  those rows are noise, not signal.
- The suite warms nothing explicitly; the median of N runs is the signal,
  outliers go to `p95_ms` / `max_ms`.
