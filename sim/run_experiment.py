
import argparse
import csv
from pathlib import Path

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


CAPACITY_PER_MILLE = [1, 10, 50, 100]


def calculate_ceilings(requests, warmup):
    total_requests = len(requests)
    unique_objects = len(set(requests))
    measured_requests = total_requests - warmup

    if measured_requests <= 0:
        raise ValueError(
            "Trace is too short: no requests remain after warm-up."
        )

    whole_sequence_ceiling = (
        1 - unique_objects / total_requests
    )

    warmup_objects = set(requests[:warmup])
    measured_new_objects = (
        set(requests[warmup:]) - warmup_objects
    )

    measured_compulsory = len(measured_new_objects)

    measured_window_ceiling = (
        1 - measured_compulsory / measured_requests
    )

    return (
        whole_sequence_ceiling,
        measured_window_ceiling,
        measured_compulsory,
    )


def create_policy(policy_name, requests, capacity):
    if policy_name == "FIFO":
        return FIFOPolicy()

    if policy_name == "LRU":
        return LRUPolicy()

    if policy_name == "LFU":
        return LFUPolicy()

    if policy_name == "Aged LFU":
        return AgedLFUPolicy(aging_interval=10 * capacity)

    if policy_name == "Belady":
        return BeladyPolicy(requests)

    raise ValueError(f"Unknown policy: {policy_name}")


def run_experiment(trace_path, output_path, max_requests=None):
    records = load_trace(trace_path, max_requests=max_requests)
    requests = filter_lookup_requests(records)

    if not requests:
        raise ValueError("The trace contains no get/gets requests.")

    total_requests = len(requests)
    unique_objects = len(set(requests))

    warmup = total_requests // 10
    measured_requests = total_requests - warmup

    if measured_requests <= 0:
        raise ValueError(
            "Trace is too short: no requests remain after warm-up."
        )

    (
        whole_ceiling,
        measured_ceiling,
        measured_compulsory,
    ) = calculate_ceilings(requests, warmup)

    policies = ["FIFO", "LRU", "LFU", "Aged LFU", "Belady"]
    results = []

    print("TRACE:", trace_path)
    print("Total lookup requests:", total_requests)
    print("Unique objects:", unique_objects)
    print("Warm-up requests:", warmup)
    print("Measured requests:", measured_requests)
    print()

    for per_mille in CAPACITY_PER_MILLE:
        capacity = max(1, (per_mille * unique_objects) // 1000)
        fraction = per_mille / 1000

        print(
            f"Capacity: {capacity} "
            f"({fraction:.1%} of unique objects)"
        )

        capacity_results = {}

        for policy_name in policies:
            policy = create_policy(policy_name, requests, capacity)

            hits, misses, compulsory, evictions = simulate(
                requests,
                capacity,
                policy,
                warmup,
            )

            total = hits + misses
            hit_ratio = hits / total if total else 0
            miss_ratio = misses / total if total else 0

            capacity_results[policy_name] = (
                hits,
                misses,
                compulsory,
            )

            results.append({
                "trace": str(trace_path),
                "policy": policy_name,
                "capacity_fraction": fraction,
                "capacity": capacity,
                "hits": hits,
                "misses": misses,
                "compulsory_misses": compulsory,
                "evictions": evictions,
                "hit_ratio": hit_ratio,
                "miss_ratio": miss_ratio,
                "whole_sequence_ceiling": whole_ceiling,
                "measured_window_ceiling": measured_ceiling,
            })

            print(
                f"  {policy_name:<12}"
                f"Hits: {hits:<9}"
                f"Misses: {misses:<9}"
                f"Compulsory: {compulsory:<9}"
                f"Evictions: {evictions:<9}"
                f"Hit ratio: {hit_ratio:.4f} "
                f"Miss ratio: {miss_ratio:.4f}"
            )

        # Check experiment invariants for this capacity.
        for name, (hits, misses, compulsory) in capacity_results.items():
            assert hits + misses == measured_requests, (
                f"{name}: hits + misses does not equal measured requests"
            )

            assert compulsory == measured_compulsory, (
                f"{name}: compulsory miss count differs from ceiling"
            )

            assert hits / measured_requests <= measured_ceiling + 1e-9, (
                f"{name}: hit ratio exceeds the measured-window ceiling"
            )

            assert hits <= capacity_results["Belady"][0], (
                f"{name}: hit count exceeds Belady"
            )

        print("  Invariants: passed")
        print()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(results[0].keys())

    with output_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print("Whole-sequence ceiling:", f"{whole_ceiling:.4f}")
    print("Measured-window ceiling:", f"{measured_ceiling:.4f}")
    print("Results saved to:", output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run all cache eviction policies on a trace."
    )

    parser.add_argument(
        "--trace",
        default="traces/cluster052.csv",
        help="Path to the input trace CSV.",
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Path for the combined results CSV.",
    )

    parser.add_argument(
        "--max-requests",
        type=int,
        default=None,
        help="Maximum number of raw trace records to load.",
    )

    args = parser.parse_args()

    if args.max_requests is not None and args.max_requests <= 0:
        parser.error("--max-requests must be positive.")

    if args.output is None:
        trace_name = Path(args.trace).stem

        if args.max_requests is not None:
            args.output = (
                f"experiments/results_{trace_name}_{args.max_requests}.csv"
            )
        else:
            args.output = f"experiments/results_{trace_name}.csv"

    run_experiment(
        args.trace,
        args.output,
        max_requests=args.max_requests,
    )