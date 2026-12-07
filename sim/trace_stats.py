from collections import Counter
from sim.trace_loader import load_trace

def analyze_trace(path):
    requests = load_trace(path)

    if not requests:
        print("No valid requests found.")
        return

    timestamps = [r[0] for r in requests]
    object_ids = [r[1] for r in requests]
    key_sizes = [r[2] for r in requests]
    value_sizes = [r[3] for r in requests]
    operations = Counter(r[5] for r in requests)

    print("Total requests:", len(requests))
    print("Unique objects:", len(set(object_ids)))

    print("\nKey size (bytes)")
    print("Minimum:", min(key_sizes))
    print("Maximum:", max(key_sizes))
    print("Average:", sum(key_sizes) / len(key_sizes))

    print("\nValue size (bytes)")
    print("Minimum:", min(value_sizes))
    print("Maximum:", max(value_sizes))
    print("Average:", sum(value_sizes) / len(value_sizes))

    print("\nOperations:")
    for operation, count in operations.items():
        print(operation, ":", count)

    print("\nTimestamp information")
    print("Minimum:", min(timestamps))
    print("Maximum:", max(timestamps))
    print("All timestamps nondecreasing:",
          all(timestamps[i] <= timestamps[i + 1]
              for i in range(len(timestamps) - 1)))

    print("Percentage of timestamp-zero requests:",
          sum(t == 0 for t in timestamps) / len(timestamps) * 100)


if __name__ == "__main__":
    analyze_trace("traces/cluster052.csv")
