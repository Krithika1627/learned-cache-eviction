def simulate(requests, capacity, policy, warmup, end_index=None):
    """
    Simulate a cache using the given eviction policy.

    requests: list of object IDs
    capacity: maximum number of objects in cache
    policy: eviction policy instance
    warmup: number of initial requests excluded from metrics

    Returns:
        hits, misses, compulsory, evictions
    """

    if capacity <= 0:
        raise ValueError("Capacity must be positive")

    if warmup < 0:
        raise ValueError("Warm-up must be non-negative")

    cache = {}

    hits = 0
    misses = 0
    compulsory = 0
    evictions = 0

    # Tracks every object seen, including during warm-up.
    seen = set()

    if end_index is None:
        end_index = len(requests)

    if end_index < 0 or end_index > len(requests):
        raise ValueError("Invalid simulation end index.")

    if warmup >= end_index:
        if end_index == len(requests):
            return 0, 0, 0, 0
        raise ValueError("Warm-up must be smaller than end index.")

    for index in range(end_index):
        object_id = requests[index]

        # Ignore metrics during warm-up, but still update cache state.
        counted = index >= warmup

        if object_id in cache:
            policy.on_hit(object_id, index)

            if counted:
                hits += 1

        else:
            if counted:
                misses += 1

                if object_id not in seen:
                    compulsory += 1

            # Evict an object if the cache is full.
            if len(cache) >= capacity:
                victim = policy.choose_victim(cache, index)
                del cache[victim]
                policy.on_evict(victim)

                if counted:
                    evictions += 1

            # Insert the requested object.
            cache[object_id] = True
            policy.on_insert(object_id, index)

        # Update seen for every request, including warm-up.
        seen.add(object_id)
        policy.on_request(index)

    return hits, misses, compulsory, evictions
