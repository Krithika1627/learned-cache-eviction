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


def evaluate_policies(validation, horizon):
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

        chosen_rows = {
            "random": random_row,
            "lru": lru_row,
            "model": model_row,
            "oracle": oracle_row
        }

        for policy, row in chosen_rows.items():
            if row["distance"] < horizon:
                bad_counts[policy] += 1

    if event_count == 0:
        raise ValueError("No validation events found.")

    rates = {
        policy: bad_counts[policy] / event_count
        for policy in bad_counts
    }

    return rates, event_count


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train-file", required=True)
    parser.add_argument("--validation-file", required=True)
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--model-output", required=True)
    parser.add_argument("--results-output", required=True)
    parser.add_argument(
        "--features",
        default="all",
        help="Comma-separated feature names, or 'all'"
    )

    args = parser.parse_args()

    print("Loading datasets...")

    train = pd.read_csv(args.train_file)
    validation = pd.read_csv(args.validation_file)

    print(f"Training rows: {len(train):,}")
    print(f"Validation rows: {len(validation):,}")
    print(f"Horizon: {args.horizon:,}")

    if args.features == "all":
        selected_features = FEATURES.copy()
    else:
        selected_features = [
            name.strip() for name in args.features.split(",")
        ]

        invalid = [
            name for name in selected_features
            if name not in FEATURES
        ]

        if invalid:
            raise ValueError(f"Invalid features: {invalid}")

        if not selected_features:
            raise ValueError("At least one feature is required.")

    X_train = train[selected_features]
    y_train = train["label"]

    X_validation = validation[selected_features]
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

    bad_rates, event_count = evaluate_policies(
        validation,
        args.horizon
    )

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

    for i, feature in enumerate(selected_features):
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
        "features": selected_features,
        "horizon": args.horizon,
        "candidate_count": CANDIDATE_COUNT,
        "training_rows": len(train),
        "validation_rows": len(validation),
        "validation_events": event_count,
        "best_iteration": int(model.best_iteration_),
        "bad_eviction_rates": bad_rates,
        "feature_importance": importances
    }

    results_path = Path(args.results_output)
    results_path.parent.mkdir(parents=True, exist_ok=True)

    with results_path.open("w") as file:
        json.dump(results, file, indent=4)

    model_path = Path(args.model_output)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    booster.save_model(str(model_path))

    print(f"\nResults saved to: {results_path}")
    print(f"Model saved to: {model_path}")


if __name__ == "__main__":
    main()
