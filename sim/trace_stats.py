import sys
from collections import Counter

from sim.trace_loader import load_trace
from sim.request_filter import filter_lookup_requests


def calculate_gini(counts):
    """Calculate Gini coefficient of object request frequencies."""
    values = sorted(counts)

    if not values or sum(values) == 0:
        return 0.0

    n = len(values)
    weighted_sum = sum(
        (i + 1) * value
        for i, value in enumerate(values)
    )

    return (2 * weighted_sum) / (n * sum(values)) - (n + 1) / n


def analyze_trace(path):
    records = load_trace(path)

    if not records:
        print("No valid records found.")
        return

    raw_object_ids = [record[1] for record in records]
    lookup_requests = filter_lookup_requests(records)

    print("TRACE:", path)
    print("=" * 55)

    print("\nRaw trace statistics")
    print("Valid records:", len(records))
    print("Unique objects:", len(set(raw_object_ids)))

    operations = Counter(record[5] for record in records)
    print("\nOperations:")
    for operation, count in sorted(operations.items()):
        print(f"{operation}: {count}")

    print("\nFiltered lookup workload (get/gets)")
    total = len(lookup_requests)
    frequencies = Counter(lookup_requests)
    unique = len(frequencies)

    print("Lookup requests:", total)
    print("Unique objects:", unique)
    print(
        "Unique-object ratio:",
        f"{unique / total:.4f}" if total else "N/A"
    )

    if not total:
        return

    print("Gini coefficient:", f"{calculate_gini(frequencies.values()):.4f}")

    print("\nRequest frequency distribution")
    print("Minimum:", min(frequencies.values()))
    print("Maximum:", max(frequencies.values()))
    print("Mean:", f"{total / unique:.2f}")

    sorted_frequencies = sorted(frequencies.values(), reverse=True)
    top_count = max(1, int(unique * 0.01))
    top_requests = sum(sorted_frequencies[:top_count])

    print(
        "Share of requests from top 1% of objects:",
        f"{top_requests / total:.4f}"
    )

    print("\nKey size (bytes)")
    key_sizes = [record[2] for record in records]
    print("Minimum:", min(key_sizes))
    print("Maximum:", max(key_sizes))
    print("Average:", f"{sum(key_sizes) / len(key_sizes):.2f}")

    print("\nValue size (bytes)")
    value_sizes = [record[3] for record in records]
    print("Minimum:", min(value_sizes))
    print("Maximum:", max(value_sizes))
    print("Average:", f"{sum(value_sizes) / len(value_sizes):.2f}")


if __name__ == "__main__":
    trace_path = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "traces/cluster052.csv"
    )

    analyze_trace(trace_path)