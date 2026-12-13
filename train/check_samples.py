import argparse
import csv
import gzip
import math
from collections import Counter


def check_samples(path, horizon, train_boundary, validation_boundary, total_requests, candidates, region):
    event_counts = Counter()
    event_indices = {}
    rows = 0
    errors = []

    with gzip.open(path, "rt") as file:
        reader = csv.DictReader(file)

        for row in reader:
            rows += 1

            event = int(row["event_id"])
            index = int(row["eviction_index"])
            distance = int(row["distance"])
            label = float(row["label"])

            event_counts[event] += 1

            if event in event_indices and event_indices[event] != index:
                errors.append("Inconsistent eviction index")

            event_indices[event] = index

            if region == "train":
                valid = (
                    index + horizon < train_boundary
                    and index < train_boundary
                )

            elif region == "validation":
                valid = (
                    index >= train_boundary
                    and index + horizon < validation_boundary
                )

            else:  # test
                valid = (
                    index >= validation_boundary
                    and index + horizon < total_requests
                )

            if not valid:
                errors.append("Boundary violation")

            if not 1 <= distance <= horizon:
                errors.append("Invalid distance")

            if not math.isclose(label, math.log1p(distance), rel_tol=1e-9):
                errors.append("Incorrect label")

    if any(count != candidates for count in event_counts.values()):
        errors.append("Incorrect candidates per event")

    print("Total rows:", rows)
    print("Sampled events:", len(event_counts))
    print("Errors:", len(errors))

    if errors:
        for error in errors[:20]:
            print(error)
        raise SystemExit("Sample checks failed")

    print("All checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True)
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--boundary", type=int, required=True)
    parser.add_argument("--validation-boundary", type=int, required=True)
    parser.add_argument("--candidates", type=int, default=32)
    parser.add_argument(
        "--total-requests",
        type=int,
        required=True
    )

    parser.add_argument(
        "--region",
        choices=["train", "validation", "test"],
        default="train"
    )    
    args = parser.parse_args()

    check_samples(
        args.file,
        args.horizon,
        args.boundary,
        args.validation_boundary,
        args.total_requests,
        args.candidates,
        args.region
    )