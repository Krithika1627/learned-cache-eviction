# Learned Cache Eviction

An experimental evaluation of machine-learning-based cache
eviction policies against traditional cache replacement algorithms.

## Simulation assumptions

The simulator follows a fixed set of v1 rules: only `get` and `gets` count as requests, capacity is counted in equal-sized objects, the cache starts empty, and the first 10% of requests are warm-up.

Full details, metric definitions and limitations: [report/simulation_assumptions.md](report/simulation_assumptions.md)

## Policies implemented

| Policy | Notes |
|---|---|
| FIFO | Evicts the oldest inserted object |
| LRU | Evicts the least recently used object; O(1) with a dict and doubly linked list |
| LFU | Evicts the lowest-count object, ties broken by least recent; counts reset on eviction |
| Aged LFU | LFU with all counts halved every K requests (K = 10*C) where C is cache size |
| Belady OPT | Coming next (offline upper bound) |

## Results so far (cluster052, hit ratio)

Measured-window infinite-cache ceiling: 0.7483. Capacity is the number of objects, taken as a fraction of unique objects.

| Capacity | FIFO | LRU | LFU | Aged LFU |
|---|---|---|---|---|
| 246 (0.1%) | 0.2148 | 0.2301 | 0.1423 | 0.1984 |
| 2,462 (1%) | 0.4202 | 0.4468 | 0.3115 | 0.4199 |
| 12,314 (5%) | 0.5466 | 0.5777 | 0.4452 | 0.5504 |
| 24,629 (10%) | 0.5959 | 0.6274 | 0.5197 | 0.6084 |

- LRU is the strongest simple baseline at every capacity.
- Plain LFU suffers frequency pollution. At capacity 2,462, 40.2% of the final cache had not been requested in the last 100,000 requests. Aging recovers most of the gap to LRU.
- These results come from one trace slice and may not hold on other workloads.

Run: `python -m sim.run_fifo`, `python -m sim.run_lru`, `python -m sim.run_lfu`, `python -m sim.run_lfu_aged`. Results are saved to `experiments/`.