import argparse
import json
import random
from pathlib import Path

import lightgbm as lgb
import pandas as pd


CANDIDATE_COUNT = 32
SEED = 42

FEATURES = [
    "time_since_last_access",
    "access_count",
    "gap_1",
    "gap_2",
    "gap_3",
    "mean_gap",
    "time_in_cache",
    "decayed_1000",
    "decayed_10000",
    "decayed_100000"
]


def evaluate_policies(data, horizon):
    rng = random.Random(SEED)

    bad_counts = {
        "random": 0,
        "lru": 0,
        "model": 0,
        "oracle": 0
    }

    event_count = 0

    for event_id, group in data.groupby("event_id", sort=True):
        if len(group) != CANDIDATE_COUNT:
            raise ValueError(
                f"Event {event_id} has {len(group)} candidates"
            )

        event_count += 1

        random_row = group.iloc[rng.randrange(len(group))]
        lru_row = group.loc[
            group["time_since_last_access"].idxmax()
        ]
        model_row = group.loc[
            group["prediction"].idxmax()
        ]
        oracle_row = group.loc[
            group["distance"].idxmax()
        ]

        chosen = {
            "random": random_row,
            "lru": lru_row,
            "model": model_row,
            "oracle": oracle_row
        }

        for policy, row in chosen.items():
            if row["distance"] < horizon:
                bad_counts[policy] += 1

    if event_count == 0:
        raise ValueError("No test events found.")

    rates = {
        policy: bad_counts[policy] / event_count
        for policy in bad_counts
    }

    return rates, event_count


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--test-file", required=True)
    parser.add_argument("--model-file", required=True)
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    print("Loading test dataset...")
    data = pd.read_csv(args.test_file)

    print(f"Test rows: {len(data):,}")

    print("\nLoading saved model...")
    model = lgb.Booster(model_file=args.model_file)

    print("Model loaded.")

    print("\nPredicting test candidates...")
    data["prediction"] = model.predict(
        data[FEATURES],
        num_threads=2
    )

    print("\nEvaluating policies...")
    rates, event_count = evaluate_policies(
        data,
        args.horizon
    )

    print(f"\nTest events: {event_count:,}")
    print("\nBad-eviction rates:")

    for policy, rate in rates.items():
        print(f"{policy:>8}: {rate:.4f} ({rate * 100:.2f}%)")

    improvement = (
        (rates["lru"] - rates["model"]) / rates["lru"] * 100
        if rates["lru"] > 0 else 0
    )

    print(f"\nModel improvement over LRU: {improvement:.2f}%")

    results = {
        "horizon": args.horizon,
        "candidate_count": CANDIDATE_COUNT,
        "test_rows": len(data),
        "test_events": event_count,
        "bad_eviction_rates": rates,
        "model_improvement_over_lru_percent": improvement
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w") as file:
        json.dump(results, file, indent=4)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
