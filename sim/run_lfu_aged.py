import os
import csv
from sim.trace_loader import load_trace
from sim.request_filter import filter_lookup_requests
from sim.simulator import simulate
from sim.policies import AgedLFUPolicy

results=[]

# 1. Load the original trace
records = load_trace("traces/cluster052.csv")

# 2. Filter get and gets requests
requests = filter_lookup_requests(records)
total_requests=len(requests)

# 3. Calculate warm-up: first 10% of requests
warmup = int(total_requests * 0.10)

# 4. Calculate cache capacities
unique_objects = len(set(requests))

measured_requests = total_requests - warmup

# Whole-sequence infinite-cache ceiling
whole_sequence_ceiling = 1 - (unique_objects / total_requests)

# Objects whose first occurrence is in the measured window
warmup_objects = set(requests[:warmup])
measured_new_objects = set(requests[warmup:]) - warmup_objects

# Measured-window infinite-cache ceiling
measured_compulsory = len(measured_new_objects)
measured_window_ceiling = (
    1 - (measured_compulsory / measured_requests)
)

capacity_fractions = [0.001, 0.01, 0.05, 0.10]

print("Total requests:", total_requests)
print("Unique objects:", unique_objects)
print("Warm-up requests:", warmup)
print("Measured requests:", measured_requests)
print("Unique objects:", unique_objects)
print()

print("AGED LFU RESULTS")
print("-" * 105)
print(f"{'Capacity':<15}{'Hits':<12}{'Misses':<12}{'Compulsory':<13}{'Evictions':<12}{'Hit Ratio':<12}{'Miss Ratio':<12}")

for fraction in capacity_fractions:
    capacity = max(1, int(fraction * unique_objects))

    hits, misses, compulsory, evictions = simulate(
        requests,
        capacity,
        AgedLFUPolicy(aging_interval=10 * capacity),
        warmup
    )

    total = hits + misses

    hit_ratio = hits / total if total > 0 else 0
    miss_ratio = misses / total if total > 0 else 0

    print(
        f"{capacity:<15}"
        f"{hits:<12}"
        f"{misses:<12}"
        f"{compulsory:<13}"
        f"{evictions:<12}"
        f"{hit_ratio:<12.4f}"
        f"{miss_ratio:<12.4f}"
    )

    results.append({
        "capacity_fraction": fraction,
        "capacity": capacity,
        "hits": hits,
        "misses": misses,
        "compulsory_misses": compulsory,
        "evictions": evictions,
        "hit_ratio": round(hit_ratio, 4),
        "miss_ratio": round(miss_ratio, 4)
    })

print("-" * 105)
print(f"Whole-sequence infinite-cache hit-ratio ceiling: "
      f"{whole_sequence_ceiling:.4f}")

print(f"Measured-window infinite-cache hit-ratio ceiling: "
      f"{measured_window_ceiling:.4f}")

# Save results to CSV
os.makedirs("experiments", exist_ok=True)

csv_path = "experiments/results_lfu_aged.csv"

with open(csv_path, "w", newline="") as file:
    fieldnames = [
        "capacity_fraction",
        "capacity",
        "hits",
        "misses",
        "compulsory_misses",
        "evictions",
        "hit_ratio",
        "miss_ratio"
    ]

    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)

print()
print("Results saved to:", csv_path)

