import json
import random
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


TRAIN_FILE = "data/cluster052_cap1_samples.csv.gz"
VALIDATION_FILE = "data/cluster052_cap1_validation.csv.gz"
OUTPUT_FILE = "experiments/validation_cluster052_cap1.json"

HORIZON = 17784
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


def evaluate_policies(validation):
    rng = random.Random(SEED)

    bad_counts = {
        "random": 0,
        "lru": 0,
        "model": 0,
        "oracle": 0
    }

    event_count = 0

    for event_id, group in validation.groupby("event_id", sort=True):
        if len(group) != CANDIDATE_COUNT:
            raise ValueError(
                f"Event {event_id} has {len(group)} candidates, "
                f"expected {CANDIDATE_COUNT}"
            )

        event_count += 1

        # Random policy
        random_position = rng.randrange(len(group))
        random_row = group.iloc[random_position]

        # LRU: evict the least recently accessed object
        lru_row = group.loc[group["time_since_last_access"].idxmax()]

        # Model: evict the object with the largest predicted distance
        model_row = group.loc[group["prediction"].idxmax()]

        # Oracle: evict the object with the largest actual distance
        oracle_row = group.loc[group["distance"].idxmax()]

        chosen_rows = {
            "random": random_row,
            "lru": lru_row,
            "model": model_row,
            "oracle": oracle_row
        }

        for policy, row in chosen_rows.items():
            if row["distance"] < HORIZON:
                bad_counts[policy] += 1

    return {
        policy: bad_counts[policy] / event_count
        for policy in bad_counts
    }, event_count


def main():
    print("Loading datasets...")

    train = pd.read_csv(TRAIN_FILE)
    validation = pd.read_csv(VALIDATION_FILE)

    print(f"Training rows: {len(train):,}")
    print(f"Validation rows: {len(validation):,}")

    X_train = train[FEATURES]
    y_train = train["label"]

    X_validation = validation[FEATURES]
    y_validation = validation["label"]

    print("\nTraining LightGBM...")

    model = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        max_bin=127,
        random_state=SEED,
        n_jobs=2,
        verbosity=-1
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_validation, y_validation)],
        eval_metric="l2",
        callbacks=[
            lgb.early_stopping(30),
            lgb.log_evaluation(50)
        ]
    )

    print("\nPredicting validation candidates...")

    validation["prediction"] = model.predict(
        X_validation,
        num_iteration=model.best_iteration_
    )

    print("Evaluating eviction policies...")

    bad_rates, event_count = evaluate_policies(validation)

    print(f"\nValidation events: {event_count:,}")
    print("\nBad-eviction rates:")

    for policy, rate in bad_rates.items():
        print(f"{policy:>8}: {rate:.4f} ({rate * 100:.2f}%)")

    booster = model.booster_

    importance_gain = booster.feature_importance(
        importance_type="gain"
    )
    importance_split = booster.feature_importance(
        importance_type="split"
    )

    importances = {}

    for i, feature in enumerate(FEATURES):
        importances[feature] = {
            "gain": float(importance_gain[i]),
            "split": int(importance_split[i])
        }

    importances = dict(
        sorted(
            importances.items(),
            key=lambda item: item[1]["gain"],
            reverse=True
        )
    )

    print("\nFeature importance (gain):")

    for feature, values in importances.items():
        print(f"{feature:>25}: {values['gain']:.2f}")

    results = {
        "horizon": HORIZON,
        "candidate_count": CANDIDATE_COUNT,
        "training_rows": len(train),
        "validation_rows": len(validation),
        "validation_events": event_count,
        "best_iteration": int(model.best_iteration_),
        "bad_eviction_rates": bad_rates,
        "feature_importance": importances
    }

    output_path = Path(OUTPUT_FILE)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w") as file:
        json.dump(results, file, indent=4)

    print(f"\nResults saved to {OUTPUT_FILE}")
    model_dir = Path("models")
    model_dir.mkdir(parents=True, exist_ok=True)

    model.booster_.save_model(
        "models/cluster052_cap1_lightgbm.txt"
    )


if __name__ == "__main__":
    main()
    
