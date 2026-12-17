import argparse
import json
import subprocess
import sys

from pathlib import Path

from sim.trace_loader import load_trace
from sim.request_filter import filter_lookup_requests
from sim.simulator import simulate
from sim.policies import LRUPolicy


def run_command(command):
    print("\n" + "=" * 65)
    print("Running:", " ".join(map(str, command)))
    print("=" * 65)

    subprocess.run(command, check=True)


def run_pipeline(trace_path, capacity_fraction):

    root = Path(__file__).resolve().parent

    trace_path = Path(trace_path)
    if not trace_path.is_absolute():
        trace_path = root / trace_path

    if not trace_path.exists():
        raise FileNotFoundError(trace_path)

    cluster = trace_path.stem
    capacity_tag = f"cap{capacity_fraction * 100:g}"
    prefix = f"{cluster}_{capacity_tag}"

    # --------------------------------------------------
    # 1. Calculate trace parameters
    # --------------------------------------------------

    print("\nLoading trace:", trace_path)

    records = load_trace(str(trace_path))
    requests = filter_lookup_requests(records)

    total_requests = len(requests)
    unique_objects = len(set(requests))

    train_boundary = int(total_requests * 0.40)
    validation_boundary = int(total_requests * 0.50)

    capacity = max(1, int(capacity_fraction * unique_objects))

    training_requests = requests[:train_boundary]

    _, misses, _, _ = simulate(
        training_requests,
        capacity,
        LRUPolicy(),
        warmup=0
    )

    miss_ratio = misses / len(training_requests)

    max_horizon = int(0.05 * total_requests)

    horizon = round(
        min(
            4 * capacity / miss_ratio,
            max_horizon
        )
    )

    if horizon <= 0:
        raise ValueError("Calculated horizon is zero.")

    print("\n========== TRACE CONFIGURATION ==========")
    print("Cluster:", cluster)
    print("Filtered requests:", total_requests)
    print("Unique objects:", unique_objects)
    print("Capacity:", capacity)
    print("Training boundary:", train_boundary)
    print("Validation boundary:", validation_boundary)
    print("Training LRU miss ratio:", round(miss_ratio, 4))
    print("Horizon W:", horizon)

    # --------------------------------------------------
    # 2. Prepare output paths
    # --------------------------------------------------

    data_dir = root / "data"
    model_dir = root / "models"
    meta_dir = root / "experiments" / "meta"
    results_dir = root / "experiments" / "results"

    for directory in [data_dir, model_dir, meta_dir, results_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    train_file = data_dir / f"{prefix}_samples.csv.gz"
    validation_file = data_dir / f"{prefix}_validation.csv.gz"
    test_file = data_dir / f"{prefix}_test.csv.gz"

    model_file = model_dir / f"{prefix}_lightgbm.txt"

    validation_results = meta_dir / f"{prefix}_validation.json"
    test_results = meta_dir / f"{prefix}_test_evaluation.json"

    simulation_results = results_dir / f"{prefix}_results.csv"
    metadata_file = meta_dir / f"{prefix}_meta.json"

    # --------------------------------------------------
    # 3. Generate all three datasets
    # --------------------------------------------------

    regions = [
        ("train", train_file),
        ("validation", validation_file),
        ("test", test_file)
    ]

    for region, output_file in regions:

        run_command([
            sys.executable,
            "-m",
            "train.generate_samples",
            "--trace", str(trace_path),
            "--capacity-fraction", str(capacity_fraction),
            "--region", region,
            "--output", str(output_file)
        ])

    # --------------------------------------------------
    # 4. Validate all three datasets
    # --------------------------------------------------

    for region, sample_file in regions:

        run_command([
            sys.executable,
            "-m",
            "train.check_samples",
            "--file", str(sample_file),
            "--horizon", str(horizon),
            "--boundary", str(train_boundary),
            "--validation-boundary", str(validation_boundary),
            "--total-requests", str(total_requests),
            "--candidates", "32",
            "--region", region
        ])

    # --------------------------------------------------
    # 5. Train the model
    # --------------------------------------------------

    run_command([
        sys.executable,
        "-m",
        "train.train_model",
        "--train-file", str(train_file),
        "--validation-file", str(validation_file),
        "--horizon", str(horizon),
        "--model-output", str(model_file),
        "--results-output", str(validation_results)
    ])

    # --------------------------------------------------
    # 6. Evaluate candidate predictions on test data
    # --------------------------------------------------

    run_command([
        sys.executable,
        "-m",
        "train.evaluate_test",
        "--test-file", str(test_file),
        "--model-file", str(model_file),
        "--horizon", str(horizon),
        "--output", str(test_results)
    ])

    # --------------------------------------------------
    # 7. Run end-to-end cache simulation
    # --------------------------------------------------

    run_command([
        sys.executable,
        "-m",
        "sim.run_learned_experiment",
        "--trace", str(trace_path),
        "--capacity-fraction", str(capacity_fraction),
        "--model", str(model_file),
        "--output", str(simulation_results)
    ])

    # --------------------------------------------------
    # 8. Save experiment metadata
    # --------------------------------------------------

    metadata = {
        "cluster": cluster,
        "trace": str(trace_path),
        "capacity_fraction": capacity_fraction,
        "total_requests": total_requests,
        "unique_objects": unique_objects,
        "capacity": capacity,
        "train_boundary": train_boundary,
        "validation_boundary": validation_boundary,
        "training_lru_miss_ratio": miss_ratio,
        "horizon": horizon,
        "candidate_count": 32,
        "random_seed": 42,
        "files": {
            "train_samples": str(train_file),
            "validation_samples": str(validation_file),
            "test_samples": str(test_file),
            "model": str(model_file),
            "validation_results": str(validation_results),
            "test_results": str(test_results),
            "simulation_results": str(simulation_results)
        }
    }

    with open(metadata_file, "w") as file:
        json.dump(metadata, file, indent=4)

    print("\n" + "=" * 65)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print("Cluster:", cluster)
    print("Capacity:", capacity)
    print("Horizon:", horizon)
    print("Model:", model_file)
    print("Simulation results:", simulation_results)
    print("Metadata:", metadata_file)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Run the complete learned cache eviction pipeline."
    )

    parser.add_argument(
        "--trace",
        required=True
    )

    parser.add_argument(
        "--capacity-fraction",
        type=float,
        default=0.01
    )

    args = parser.parse_args()

    if not 0 < args.capacity_fraction <= 1:
        parser.error("--capacity-fraction must be greater than 0 and at most 1.")

    run_pipeline(
        args.trace,
        args.capacity_fraction
    )
