
import csv

from sim.run_experiment import run_experiment


def test_experiment_pipeline(tmp_path):
    # Create a small trace with 10 valid records.
    trace_path = tmp_path / "small_trace.csv"

    records = [
        "0,A,1,10,1,get,0",
        "1,B,1,10,1,get,0",
        "2,A,1,10,1,get,0",
        "3,C,1,10,1,get,0",
        "4,B,1,10,1,get,0",
        "5,D,1,10,1,get,0",
        "6,A,1,10,1,get,0",
        "7,C,1,10,1,get,0",
        "8,B,1,10,1,get,0",
        "9,A,1,10,1,get,0",
    ]

    trace_path.write_text("\n".join(records) + "\n")

    output_path = tmp_path / "results.csv"

    run_experiment(str(trace_path), str(output_path))

    # Check that the CSV was created.
    assert output_path.exists()

    with output_path.open(newline="") as file:
        rows = list(csv.DictReader(file))

    # 5 policies × 4 capacity levels.
    assert len(rows) == 20

    policies = {
        "FIFO",
        "LRU",
        "LFU",
        "Aged LFU",
        "Belady",
    }

    assert {row["policy"] for row in rows} == policies

    for policy in policies:
        policy_rows = [
            row for row in rows
            if row["policy"] == policy
        ]
        assert len(policy_rows) == 4

    # Check simulation invariants in the saved results.
    for row in rows:
        hits = int(row["hits"])
        misses = int(row["misses"])
        compulsory = int(row["compulsory_misses"])

        assert hits + misses == 9

        assert compulsory == 3

    # Belady must be at least as good as every online policy.
    capacities = {row["capacity"] for row in rows}

    for capacity in capacities:
        capacity_rows = [
            row for row in rows
            if row["capacity"] == capacity
        ]

        belady_hits = int(
            next(
                row["hits"] for row in capacity_rows
                if row["policy"] == "Belady"
            )
        )

        for row in capacity_rows:
            assert int(row["hits"]) <= belady_hits