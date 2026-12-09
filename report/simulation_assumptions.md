## Simulation assumptions

Version 1 assumptions. They keep every experiment consistent and reproducible, and they define what the results do and do not mean.

**Research question:** How do traditional and learned eviction policies compare on a filtered read-request trace under an equal-sized, demand-filled cache model?

This is not a reconstruction of Twitter's real cache behavior.

### Workload
- Trace: Twitter cache trace, cluster052, first 1,000,000 records (seven-field CSV).
- The sample spans about 59 seconds, so it is a contiguous slice and not a spread across the week.
- Requests are replayed in original recorded order. Timestamps are never used for ordering (many ties, about 0.0092% of adjacent pairs out of order).

### Which requests count
- Only `get` and `gets` are lookups. A miss inserts the object (demand fill).
- `add`, `set`, `cas` and `delete` are ignored.
- The Belady oracle's next-use table is built from the same filtered list the simulator replays.
- N = number of filtered lookups. U = number of unique objects in the filtered list. Both are computed after filtering, not from the raw 1M records.

### Cache model
- Capacity is counted in objects. Every object is treated as equal-sized, which is the setting where Belady is strictly optimal.
- The cache starts empty.
- On a miss with a full cache, the policy picks a victim and it is evicted before the new object is inserted. This order is identical for every policy.
- Capacity from a fraction f of U: capacity = max(1, floor(f * U)). In code: max(1, (U * per_mille) // 1000), with per_mille = 1, 10, 50, 100 for 0.1%, 1%, 5%, 10%.
- LFU tie-break: least recently used among the lowest-count objects.
- LFU counts reset when an object is evicted.
- Aged LFU halves all counts every K requests, with K = 10*C.

### Time and warm-up
- "Time" in policies and features is the request index in the filtered list.
- The first 10% of requests are warm-up. They update cache and policy state but are excluded from reported counts.
- The set of seen objects is tracked from request 0 and is never reset after warm-up.

### Metrics
- Reported: hit ratio, miss ratio, compulsory misses.
- Compulsory misses (first-ever reference to an object) are counted separately for warm-up and for the measured window.
- Logged for debugging: eviction count.
- Also report N and U for each workload.

### Infinite-cache ceiling
A cache that never evicts misses only on first-ever references, so no policy at any capacity can beat it.
- Whole sequence: 1 - U / N.
- Measured window: 1 - (objects first seen in the measured window) / (measured requests).
Use the measured-window value when comparing against reported results.

### Known limitations
- Writes and deletes do not affect cache contents. A read after a `delete` can count as a hit even though a real cache would have invalidated the object.
- Belady is optimal only under this exact model. It is not necessarily optimal for variable-sized objects, TTLs or invalidations.
- No byte miss ratio: object sizes cannot be reconstructed reliably (84% of objects have no positive-size write).
- One 59-second slice of one cluster may not generalize. More clusters and longer slices are planned.
