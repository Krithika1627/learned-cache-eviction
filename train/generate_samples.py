import os
import csv
import gzip
import math
import random
import argparse

from bisect import bisect_right
from collections import Counter, defaultdict

from sim.trace_loader import load_trace
from sim.request_filter import filter_lookup_requests
from sim.simulator import simulate
from sim.policies import LRUPolicy
from sim.feature_state import FeatureState


K = 32
SEED = 42
TARGET_ROWS = 1_500_000


def build_occurrence_positions(requests):
    """
    Maps each object to the indices where it occurs.
    Only pass the training-region requests.
    """

    positions = defaultdict(list)

    for index, object_id in enumerate(requests):
        positions[object_id].append(index)

    return positions


def get_label(object_id, index, horizon, positions):
    """
    Find the next request strictly after index.
    Future requests are restricted to the selected region.
    """

    object_positions = positions.get(object_id, [])

    next_position_index = bisect_right(
        object_positions,
        index
    )

    if next_position_index >= len(object_positions):
        distance = horizon
    else:
        next_position = object_positions[next_position_index]
        distance = next_position - index
        distance = min(distance, horizon)

    label = math.log1p(distance)

    return distance, label


def add_cache_key(cache_keys, positions, object_id):
    positions[object_id] = len(cache_keys)
    cache_keys.append(object_id)


def remove_cache_key(cache_keys, positions, object_id):
    """
    Remove an object using swap-and-pop.

    This takes O(1) time.
    """

    position = positions[object_id]
    last_object = cache_keys[-1]

    cache_keys[position] = last_object
    positions[last_object] = position

    cache_keys.pop()
    del positions[object_id]


def generate_samples(trace_path, capacity_fraction, output_path, region):

    # --------------------------------------------------
    # 1. Load and filter trace
    # --------------------------------------------------

    records = load_trace(trace_path)
    requests = filter_lookup_requests(records)

    n = len(requests)

    train_boundary = int(n * 0.40)
    validation_boundary = int(n * 0.50)

    training_requests = requests[:train_boundary]

    unique_objects = len(set(requests))

    capacity = max(
        1,
        int(capacity_fraction * unique_objects)
    )

    print("Region:", region)
    print("Total filtered requests:", n)
    print("Training boundary:", train_boundary)
    print("Validation boundary:", validation_boundary)
    print("Unique objects:", unique_objects)
    print("Capacity:", capacity)

    # --------------------------------------------------
    # 2. Calculate training miss ratio and W
    # --------------------------------------------------

    hits, misses, _, _ = simulate(
        training_requests,
        capacity,
        LRUPolicy(),
        warmup=0
    )

    miss_ratio = misses / len(training_requests)

    max_horizon = int(0.10 * n)

    horizon = round(
        min(
            4 * capacity / miss_ratio,
            max_horizon
        )
    )

    print("\nTraining miss ratio:", round(miss_ratio, 4))
    print("Selected W:", horizon)

    # --------------------------------------------------
    # 3. Calculate eligible eviction events and m
    # --------------------------------------------------

    # Eligible event index t must satisfy:
    # t + W < train_boundary

    eligible_end = train_boundary - horizon

    eligible_requests = requests[:eligible_end]

    _, _, _, eligible_evictions = simulate(
        eligible_requests,
        capacity,
        LRUPolicy(),
        warmup=0
    )

    target_events = max(1, TARGET_ROWS // K)

    sample_interval = max(
        1,
        math.ceil(eligible_evictions / target_events)
    )

    print("Eligible eviction events:", eligible_evictions)
    print("Target sampled events:", target_events)
    print("Sampling interval m:", sample_interval)

    # --------------------------------------------------
    # 4. Build future occurrence positions
    # --------------------------------------------------

    if region == "train":
        label_requests = training_requests
        replay_requests = training_requests

    elif region == "validation":
        label_requests = requests[
            train_boundary:validation_boundary
        ]
        replay_requests = requests[:validation_boundary]

    else:  # test
        label_requests = requests[validation_boundary:]
        replay_requests = requests

    occurrence_positions = build_occurrence_positions(
        label_requests
    )

    # --------------------------------------------------
    # 5. Initialize generator state
    # --------------------------------------------------

    feature_state = FeatureState()
    policy = LRUPolicy()

    # Cache used by the simulator.
    cache = {}

    # Separate cache list for candidate sampling.
    cache_keys = []
    cache_positions = {}

    rng = random.Random(SEED)

    eviction_count = 0
    sampled_events = 0
    row_count = 0

    distance_distribution = Counter()
    label_sum = 0.0
    sample_rows = []

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    # --------------------------------------------------
    # 6. Replay the full training region
    # --------------------------------------------------

    fieldnames = [
        "event_id",
        "eviction_index",
        "object_id"
    ] + FeatureState.FEATURE_NAMES + [
        "distance",
        "label"
    ]

    with gzip.open(
        output_path,
        "wt",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for index, object_id in enumerate(replay_requests):

            # Update historical information on every request.
            feature_state.on_request(object_id, index)

            # ------------------------------------------
            # Cache hit
            # ------------------------------------------

            if object_id in cache:

                policy.on_hit(object_id, index)

                continue

            # ------------------------------------------
            # Cache miss
            # ------------------------------------------

            if len(cache) >= capacity:

                # Only eligible events contribute to m.
                if region == "train":
                    eligible = index + horizon < train_boundary

                elif region == "validation":
                    eligible = (
                        index >= train_boundary
                        and index + horizon < validation_boundary
                    )

                else:  # test
                    eligible = (
                        index >= validation_boundary
                        and index + horizon < n
                    )

                if eligible:

                    eviction_count += 1

                    # Sample every m-th eligible eviction.
                    if eviction_count % sample_interval == 0:

                        sampled_events += 1

                        candidates = rng.sample(
                            cache_keys,
                            min(K, len(cache_keys))
                        )

                        for candidate in candidates:

                            features = feature_state.query(
                                candidate,
                                index
                            )

                            if region == "train":
                                label_index = index

                            elif region == "validation":
                                label_index = index - train_boundary

                            else:  # test
                                label_index = index - validation_boundary

                            distance, label = get_label(
                                candidate,
                                label_index,
                                horizon,
                                occurrence_positions
                            )

                            row = {
                                "event_id": eviction_count,
                                "eviction_index": index,
                                "object_id": candidate,
                                **features,
                                "distance": distance,
                                "label": label
                            }

                            writer.writerow(row)

                            row_count += 1
                            label_sum += label

                            if distance == horizon:
                                bucket = "capped_at_W"
                            elif distance <= 100:
                                bucket = "0-100"
                            elif distance <= 1000:
                                bucket = "101-1000"
                            elif distance <= 5000:
                                bucket = "1001-5000"
                            else:
                                bucket = "5001-W"

                            distance_distribution[bucket] += 1

                            if len(sample_rows) < 5:
                                sample_rows.append(row.copy())

                # --------------------------------------
                # LRU eviction
                # --------------------------------------

                victim = policy.choose_victim(cache, index)
                feature_state.on_evict(victim)

                del cache[victim]

                remove_cache_key(
                    cache_keys,
                    cache_positions,
                    victim
                )

            # ------------------------------------------
            # Insert incoming object
            # ------------------------------------------

            cache[object_id] = True

            policy.on_insert(object_id, index)

            feature_state.on_insert(object_id, index)

            add_cache_key(
                cache_keys,
                cache_positions,
                object_id
            )

    # --------------------------------------------------
    # 7. Print results
    # --------------------------------------------------

    print("\n========== DATASET RESULTS ==========")

    print("Output file:", output_path)
    print("Eligible eviction events:", eviction_count)
    print("Sampled events:", sampled_events)
    print("Rows generated:", row_count)

    print("\nDistance distribution:")

    for bucket, count in distance_distribution.items():
        percentage = 100 * count / row_count if row_count else 0

        print(
            f"{bucket:<15} {count:<12} {percentage:.2f}%"
        )

    print("\nMean log label:")

    if row_count:
        print(round(label_sum / row_count, 4))

    print("\nFirst five sample rows:")

    for row in sample_rows:
        print(row)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--trace",
        default="traces/cluster052.csv"
    )

    parser.add_argument(
        "--capacity-fraction",
        type=float,
        default=0.01
    )

    parser.add_argument(
        "--region",
        choices=["train", "validation", "test"],
        default="train"
    )

    parser.add_argument(
        "--output",
        default=None
    )

    args = parser.parse_args()

    if args.output is None:
        if args.region == "train":
            output_path = "data/cluster052_cap1_samples.csv.gz"

        elif args.region == "validation":
            output_path = "data/cluster052_cap1_validation.csv.gz"

        else:
            output_path = "data/cluster052_cap1_test.csv.gz"
    else:
        output_path = args.output

    generate_samples(
        args.trace,
        args.capacity_fraction,
        output_path,
        args.region
    )