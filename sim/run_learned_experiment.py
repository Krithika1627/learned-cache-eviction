
import argparse
import csv
import statistics
from pathlib import Path

import lightgbm as lgb
import numpy as np

from sim.trace_loader import load_trace
from sim.request_filter import filter_lookup_requests
from sim.simulator import simulate
from sim.policies import (
    FIFOPolicy,
    LRUPolicy,
    LFUPolicy,
    AgedLFUPolicy,
    BeladyPolicy,
)
from sim.learned_policy import LearnedPolicy


SEEDS = [42, 43, 44]


def percentile_99(values):
    if not values:
        return 0.0
    return float(np.percentile(values, 99))


def run_experiment(trace_path, capacity_fraction, model_path, output_path):
    records = load_trace(trace_path)
    requests = filter_lookup_requests(records)

    total_requests = len(requests)
    unique_objects = len(set(requests))

    if total_requests == 0 or unique_objects == 0:
        raise ValueError("Trace contains no lookup requests.")

    capacity = max(1, int(capacity_fraction * unique_objects))
    warmup = int(total_requests * 0.50)

    model = lgb.Booster(model_file=model_path)

    print("Trace:", trace_path)
    print("Requests:", total_requests)
    print("Unique objects:", unique_objects)
    print("Capacity:", capacity)
    print("Capacity fraction:", capacity_fraction)
    print("Warm-up:", warmup)
    print("Model:", model_path)
    print()

    baseline_policies = {
        "FIFO": lambda: FIFOPolicy(),
        "LRU": lambda: LRUPolicy(),
        "LFU": lambda: LFUPolicy(),
        "Aged LFU": lambda: AgedLFUPolicy(
            aging_interval=10 * capacity
        ),
        "Belady": lambda: BeladyPolicy(requests),
    }

    results = []

    for name, factory in baseline_policies.items():
        policy = factory()

        hits, misses, compulsory, evictions = simulate(
            requests, capacity, policy, warmup
        )

        hit_ratio = hits / (hits + misses)

        results.append({
            "policy": name,
            "seed": "",
            "hits": hits,
            "misses": misses,
            "compulsory_misses": compulsory,
            "evictions": evictions,
            "hit_ratio": hit_ratio,
            "mean_eviction_us": "",
            "p99_eviction_us": "",
        })

        print(
            f"{name:<12} Hit ratio: {hit_ratio:.4f} "
            f"Hits: {hits} Misses: {misses}"
        )

    print("\nLearned policy:")

    learned_hit_ratios = []

    for seed in SEEDS:
        policy = LearnedPolicy(
            model=model,
            warmup=warmup,
            seed=seed,
            candidate_count=32,
        )

        hits, misses, compulsory, evictions = simulate(
            requests, capacity, policy, warmup
        )

        hit_ratio = hits / (hits + misses)
        learned_hit_ratios.append(hit_ratio)

        times = policy.model_eviction_times

        mean_us = (
            statistics.mean(times) * 1_000_000
            if times else 0.0
        )
        p99_us = percentile_99(times) * 1_000_000

        results.append({
            "policy": "Learned",
            "seed": seed,
            "hits": hits,
            "misses": misses,
            "compulsory_misses": compulsory,
            "evictions": evictions,
            "hit_ratio": hit_ratio,
            "mean_eviction_us": mean_us,
            "p99_eviction_us": p99_us,
        })

        print(
            f"Seed {seed}: Hit ratio {hit_ratio:.4f}, "
            f"Mean {mean_us:.2f} us, P99 {p99_us:.2f} us"
        )

    print(
        "\nLearned mean hit ratio:",
        f"{statistics.mean(learned_hit_ratios):.4f}"
    )

    # Validate experiment results
    measured_requests = total_requests - warmup

    for row in results:
        assert row["hits"] + row["misses"] == measured_requests, (
            f'Invalid request count for {row["policy"]}'
        )

    compulsory_counts = [row["compulsory_misses"] for row in results]
    assert len(set(compulsory_counts)) == 1, (
        "Compulsory miss counts differ between policies"
    )

    belady_hits = next(
        row["hits"] for row in results
        if row["policy"] == "Belady"
    )

    for row in results:
        if row["policy"] == "Learned":
            assert row["hits"] <= belady_hits, (
                f'Learned policy exceeded Belady for seed {row["seed"]}'
            )

    print("\nAll experiment validation checks passed.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--trace", required=True)
    parser.add_argument("--capacity-fraction", type=float, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    run_experiment(
        args.trace,
        args.capacity_fraction,
        args.model,
        args.output
    )
