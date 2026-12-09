
from collections import Counter

from sim.trace_loader import load_trace
from sim.request_filter import filter_lookup_requests
from sim.policies import LFUPolicy


# Same trace and filtering as the LFU experiment
records = load_trace("traces/cluster052.csv")
requests = filter_lookup_requests(records)

capacity = 2462

# Replay the complete trace using LFU
cache = {}
policy = LFUPolicy()

for index, object_id in enumerate(requests):

    if object_id in cache:
        policy.on_hit(object_id, index)

    else:
        if len(cache) >= capacity:
            victim = policy.choose_victim(cache, index)
            del cache[victim]

        cache[object_id] = True
        policy.on_insert(object_id, index)


# Verify that cache contents and LFU metadata agree
assert set(cache) == set(policy.nodes)
assert set(cache) == set(policy.counts)

# Frequency distribution of objects currently cached
frequency_distribution = Counter(policy.counts.values())

# Objects requested in the last 100,000 filtered requests
recent_objects = set(requests[-100_000:])

# Cached objects not requested in that period
cold_objects = set(cache) - recent_objects

cold_frequencies = Counter(
    policy.counts[object_id] for object_id in cold_objects
)

print("LFU CACHE DIAGNOSTICS")
print("-" * 45)

print("Total requests:", len(requests))
print("Cache capacity:", capacity)
print("Objects in final cache:", len(cache))
print()

print("FINAL CACHE FREQUENCY DISTRIBUTION")
print("Frequency | Number of cached objects")
print("-" * 40)

for frequency, count in sorted(frequency_distribution.items()):
    print(f"{frequency:<10}| {count}")

print()
print("COLD OBJECTS")
print("-" * 40)

print("Recent window: last 100,000 requests")
print("Cached objects not requested in that window:", len(cold_objects))
print(
    "Percentage of final cache that is cold:",
    f"{len(cold_objects) / len(cache) * 100:.2f}%"
)

print()
print("FREQUENCY DISTRIBUTION OF COLD OBJECTS")
print("Frequency | Number of cold objects")
print("-" * 40)

for frequency, count in sorted(cold_frequencies.items()):
    print(f"{frequency:<10}| {count}")
