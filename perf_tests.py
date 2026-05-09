"""
Load / performance tests for npuzzle.py throughput-sensitive paths.

Covers two layers:

  1. End-to-end search throughput (bfs / dfs / best_first / astar) across three
     workloads of increasing difficulty. Captures wall-clock latency, states
     expanded, max frontier size, and derived states/sec throughput.

  2. Inner-loop primitive throughput (swap_cells, get_successors, goal_test,
     misplaced_heuristic, manhattan_heuristic) measured in ops/sec via timeit.

Run modes:

  python3 perf_tests.py                # run + print human report
  python3 perf_tests.py --json         # machine-readable JSON
  python3 perf_tests.py --update       # run + write perf_baseline.json
  python3 perf_tests.py --check        # run + compare to perf_baseline.json,
                                       # exit non-zero if a KPI regresses past
                                       # the documented threshold
  python3 perf_tests.py --quick        # fewer iterations, skip slow cells
                                       # (CI smoke mode)

Regression thresholds are documented in PERFORMANCE.md and centralised in the
THRESHOLDS dict below so a single edit moves both.
"""

import argparse
import json
import os
import statistics
import sys
import time
import timeit
from typing import Callable, Optional

import npuzzle

# ---------------------------------------------------------------------------
# Workloads
# ---------------------------------------------------------------------------
# trivial: 1 move from goal — smoke-test for setup/teardown overhead
# easy:    the documented easy case in npuzzle.__main__ (7-move solution)
# hard:    the documented "more difficult" case (26-move solution)
TRIVIAL_STATE = ((1, 0, 2),
                 (3, 4, 5),
                 (6, 7, 8))

EASY_STATE = ((1, 4, 2),
              (0, 5, 8),
              (3, 6, 7))

HARD_STATE = ((7, 2, 4),
              (5, 0, 6),
              (8, 3, 1))

WORKLOADS = {
    "trivial": TRIVIAL_STATE,
    "easy": EASY_STATE,
    "hard": HARD_STATE,
}

# ---------------------------------------------------------------------------
# Search-algorithm matrix
# ---------------------------------------------------------------------------
# Each cell: (algorithm-name, workload-name, default iterations, quick iters).
# DFS on `hard` is intentionally absent: with this implementation it does not
# terminate in any reasonable time (depth-unbounded search of a 9!/2 ≈ 181k
# state space with no cycle pruning beyond `seen`). Documented in PERFORMANCE.md.
SEARCH_CASES = [
    ("bfs",              "trivial",  50, 10),
    ("bfs",              "easy",     50, 10),
    ("bfs",              "hard",     3,  1),
    # DFS is depth-unbounded with no cost-aware pruning, so even the "trivial"
    # state expands ~all reachable states (~181k). One easy run is enough; a
    # trivial-state row would just duplicate the same workload.
    ("dfs",              "easy",     3,  1),
    ("greedy_misplaced", "trivial",  50, 10),
    ("greedy_misplaced", "easy",     50, 10),
    ("greedy_misplaced", "hard",     30, 5),
    ("greedy_manhattan", "trivial",  50, 10),
    ("greedy_manhattan", "easy",     50, 10),
    ("greedy_manhattan", "hard",     30, 5),
    ("astar_misplaced",  "trivial",  50, 10),
    ("astar_misplaced",  "easy",     30, 5),
    ("astar_misplaced",  "hard",     5,  1),
    ("astar_manhattan",  "trivial",  50, 10),
    ("astar_manhattan",  "easy",     50, 10),
    ("astar_manhattan",  "hard",     20, 5),
]

ALGORITHMS: dict[str, Callable] = {
    "bfs":              lambda s: npuzzle.bfs(s),
    "dfs":              lambda s: npuzzle.dfs(s),
    "greedy_misplaced": lambda s: npuzzle.best_first(s, npuzzle.misplaced_heuristic),
    "greedy_manhattan": lambda s: npuzzle.best_first(s, npuzzle.manhattan_heuristic),
    "astar_misplaced":  lambda s: npuzzle.astar(s, npuzzle.misplaced_heuristic),
    "astar_manhattan":  lambda s: npuzzle.astar(s, npuzzle.manhattan_heuristic),
}

# ---------------------------------------------------------------------------
# Primitive (micro-benchmark) matrix
# ---------------------------------------------------------------------------
# Each entry: (label, callable, iterations). Iterations are tuned so each
# primitive runs for ~50–200 ms total wall-clock — enough to dominate
# timer noise without inflating the suite.
PRIMITIVES = [
    ("swap_cells",          lambda: npuzzle.swap_cells(EASY_STATE, 1, 0, 1, 1),  500_000),
    ("get_successors",      lambda: npuzzle.get_successors(EASY_STATE),          200_000),
    ("goal_test",           lambda: npuzzle.goal_test(EASY_STATE),             2_000_000),
    ("misplaced_heuristic", lambda: npuzzle.misplaced_heuristic(EASY_STATE),     500_000),
    ("manhattan_heuristic", lambda: npuzzle.manhattan_heuristic(EASY_STATE),     200_000),
]

# ---------------------------------------------------------------------------
# Regression thresholds
# ---------------------------------------------------------------------------
# A KPI is considered regressed if the new value is worse than baseline by
# more than the threshold below. Latency / ops-rate use a percentage band;
# states_expanded and max_frontier are deterministic (no randomness in any
# algorithm) so any change at all is treated as a regression — the algorithm
# itself has changed.
THRESHOLDS = {
    "median_ms_pct":       0.25,  # +25% slower latency → fail
    "p95_ms_pct":          0.40,  # p95 is noisier — wider band
    "states_per_sec_pct":  0.25,  # -25% throughput → fail
    "ops_per_sec_pct":     0.25,  # -25% primitive throughput → fail
    "states_expanded_abs": 0,     # any change → fail (deterministic)
    "max_frontier_abs":    0,     # any change → fail (deterministic)

    # Noise floor: a percentage regression in latency only counts if the
    # ABSOLUTE delta exceeds this floor. Trivial-case solves run in ~20µs,
    # so a single noisy sample can blow past +25% without being meaningful.
    # p95 has its own (larger) floor: with small iter counts the p95 sample
    # is "the worst single run", which catches one-off jitter like the cold
    # `heapq` import inside best_first/astar on the first call.
    # Set either to 0 to disable.
    "latency_floor_ms":     0.10,
    "p95_latency_floor_ms": 0.50,

    # Skip the states/sec gate when median_ms is below this — the derived
    # throughput is too noise-dominated to be reliable on sub-millisecond
    # workloads. On those cases the median_ms gate above is the real signal.
    "throughput_min_median_ms": 0.50,
}


# ---------------------------------------------------------------------------
# Measurement helpers
# ---------------------------------------------------------------------------
def _time_search(fn: Callable, state: tuple, iters: int) -> dict:
    """Run a search `iters` times. Return latency stats and structural counts.

    Structural counts (states_expanded, max_frontier, solution length) are
    deterministic for these algorithms; we record the value from the last run.

    One untimed warmup call precedes the loop so import/cache-cold effects
    (notably the lazy `from heapq import ...` inside best_first/astar) don't
    distort p95.
    """
    fn(state)  # warmup
    times = []
    sol = exp = mf = None
    for _ in range(iters):
        t0 = time.perf_counter()
        sol, exp, mf = fn(state)
        times.append(time.perf_counter() - t0)
    times.sort()
    return {
        "iters": iters,
        "median_ms": statistics.median(times) * 1000.0,
        "p95_ms":    times[max(0, int(round(0.95 * (iters - 1))))] * 1000.0,
        "min_ms":    times[0] * 1000.0,
        "max_ms":    times[-1] * 1000.0,
        "states_expanded": exp,
        "max_frontier":    mf,
        "solution_length": len(sol) if sol is not None else None,
        "states_per_sec":  exp / statistics.median(times) if exp else 0.0,
    }


def _time_primitive(fn: Callable, iters: int) -> dict:
    """Measure a primitive's throughput in ops/sec via timeit."""
    elapsed = timeit.timeit(fn, number=iters)
    return {
        "iters": iters,
        "total_ms": elapsed * 1000.0,
        "ns_per_op": (elapsed / iters) * 1e9,
        "ops_per_sec": iters / elapsed,
    }


# ---------------------------------------------------------------------------
# Suite runner
# ---------------------------------------------------------------------------
def run_suite(quick: bool = False) -> dict:
    results = {"search": {}, "primitives": {}}
    for algo, workload, iters, quick_iters in SEARCH_CASES:
        n = quick_iters if quick else iters
        if n <= 0:
            continue
        key = f"{algo}/{workload}"
        results["search"][key] = _time_search(
            ALGORITHMS[algo], WORKLOADS[workload], n,
        )
    for label, fn, iters in PRIMITIVES:
        n = max(1, iters // 5) if quick else iters
        results["primitives"][label] = _time_primitive(fn, n)
    return results


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def print_report(results: dict) -> None:
    print("=" * 78)
    print("Search algorithms (lower latency / higher states_per_sec is better)")
    print("=" * 78)
    print(f"{'case':28} {'iters':>5} {'median_ms':>10} {'p95_ms':>9} "
          f"{'expanded':>9} {'max_fr':>7} {'states/s':>10}")
    for key, r in results["search"].items():
        print(f"{key:28} {r['iters']:>5} "
              f"{r['median_ms']:>10.3f} {r['p95_ms']:>9.3f} "
              f"{r['states_expanded']:>9} {r['max_frontier']:>7} "
              f"{r['states_per_sec']:>10.0f}")
    print()
    print("=" * 78)
    print("Inner-loop primitives (higher ops_per_sec is better)")
    print("=" * 78)
    print(f"{'primitive':28} {'iters':>10} {'total_ms':>10} "
          f"{'ns/op':>10} {'ops/sec':>14}")
    for label, r in results["primitives"].items():
        print(f"{label:28} {r['iters']:>10} {r['total_ms']:>10.1f} "
              f"{r['ns_per_op']:>10.1f} {r['ops_per_sec']:>14,.0f}")


# ---------------------------------------------------------------------------
# Regression check
# ---------------------------------------------------------------------------
def _pct_worse_higher_is_bad(new: float, base: float) -> float:
    """For latency: percent increase from baseline (positive == regression)."""
    if base <= 0:
        return 0.0
    return (new - base) / base


def _pct_worse_higher_is_good(new: float, base: float) -> float:
    """For throughput: percent decrease from baseline (positive == regression)."""
    if base <= 0:
        return 0.0
    return (base - new) / base


def check_against_baseline(results: dict, baseline: dict) -> list[str]:
    """Return a list of human-readable regression failures (empty == pass)."""
    failures: list[str] = []

    # Search cases
    base_search = baseline.get("search", {})
    for key, r in results["search"].items():
        b = base_search.get(key)
        if b is None:
            failures.append(f"[search] {key}: missing in baseline (run --update)")
            continue

        floor = THRESHOLDS["latency_floor_ms"]
        d = _pct_worse_higher_is_bad(r["median_ms"], b["median_ms"])
        if d > THRESHOLDS["median_ms_pct"] and (r["median_ms"] - b["median_ms"]) > floor:
            failures.append(
                f"[search] {key}: median_ms {r['median_ms']:.2f} vs baseline "
                f"{b['median_ms']:.2f} (+{d*100:.1f}%, threshold "
                f"+{THRESHOLDS['median_ms_pct']*100:.0f}%)"
            )

        d = _pct_worse_higher_is_bad(r["p95_ms"], b["p95_ms"])
        p95_floor = THRESHOLDS["p95_latency_floor_ms"]
        if d > THRESHOLDS["p95_ms_pct"] and (r["p95_ms"] - b["p95_ms"]) > p95_floor:
            failures.append(
                f"[search] {key}: p95_ms {r['p95_ms']:.2f} vs baseline "
                f"{b['p95_ms']:.2f} (+{d*100:.1f}%, threshold "
                f"+{THRESHOLDS['p95_ms_pct']*100:.0f}%)"
            )

        # Throughput is derived from median latency (states_expanded /
        # median_seconds). On sub-millisecond workloads the denominator is so
        # small that microsecond timer noise turns into ~30% throughput swings.
        # Only gate throughput when the median itself is comfortably above
        # noise; for fast workloads the median_ms gate above is the real signal.
        d = _pct_worse_higher_is_good(r["states_per_sec"], b["states_per_sec"])
        if (d > THRESHOLDS["states_per_sec_pct"]
                and r["median_ms"] > THRESHOLDS["throughput_min_median_ms"]):
            failures.append(
                f"[search] {key}: states/sec {r['states_per_sec']:.0f} vs "
                f"baseline {b['states_per_sec']:.0f} (-{d*100:.1f}%, threshold "
                f"-{THRESHOLDS['states_per_sec_pct']*100:.0f}%)"
            )

        if abs(r["states_expanded"] - b["states_expanded"]) > THRESHOLDS["states_expanded_abs"]:
            failures.append(
                f"[search] {key}: states_expanded {r['states_expanded']} vs "
                f"baseline {b['states_expanded']} — algorithm changed"
            )
        if abs(r["max_frontier"] - b["max_frontier"]) > THRESHOLDS["max_frontier_abs"]:
            failures.append(
                f"[search] {key}: max_frontier {r['max_frontier']} vs "
                f"baseline {b['max_frontier']} — algorithm changed"
            )

    # Primitives
    base_prim = baseline.get("primitives", {})
    for label, r in results["primitives"].items():
        b = base_prim.get(label)
        if b is None:
            failures.append(f"[primitive] {label}: missing in baseline (run --update)")
            continue
        d = _pct_worse_higher_is_good(r["ops_per_sec"], b["ops_per_sec"])
        if d > THRESHOLDS["ops_per_sec_pct"]:
            failures.append(
                f"[primitive] {label}: ops/sec {r['ops_per_sec']:.0f} vs "
                f"baseline {b['ops_per_sec']:.0f} (-{d*100:.1f}%, threshold "
                f"-{THRESHOLDS['ops_per_sec_pct']*100:.0f}%)"
            )

    return failures


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
BASELINE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "perf_baseline.json")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--update", action="store_true",
                        help="write current run as the new baseline")
    parser.add_argument("--check", action="store_true",
                        help="compare against baseline, exit 1 on regression")
    parser.add_argument("--quick", action="store_true",
                        help="fewer iterations / smoke mode")
    parser.add_argument("--json", action="store_true",
                        help="emit results as JSON instead of a human report")
    args = parser.parse_args(argv)

    if args.update and args.check:
        parser.error("--update and --check are mutually exclusive")

    results = run_suite(quick=args.quick)

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print_report(results)

    if args.update:
        with open(BASELINE_PATH, "w") as f:
            json.dump(results, f, indent=2, sort_keys=True)
        print(f"\nBaseline written to {BASELINE_PATH}")
        return 0

    if args.check:
        if not os.path.exists(BASELINE_PATH):
            print(f"\nNo baseline at {BASELINE_PATH}; run --update first.",
                  file=sys.stderr)
            return 2
        with open(BASELINE_PATH) as f:
            baseline = json.load(f)
        failures = check_against_baseline(results, baseline)
        print()
        if failures:
            print(f"REGRESSIONS DETECTED ({len(failures)}):")
            for line in failures:
                print(f"  - {line}")
            return 1
        print("OK: no regressions vs baseline.")
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
