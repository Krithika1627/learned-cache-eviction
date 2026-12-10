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
| Belady OPT | Offline oracle that evicts the object whose next use is furthest in the future; uses a precomputed next-use table and a max-heap with lazy deletion. Optimal for equal-sized objects under this model, so it is the upper bound for any policy |

## Results so far (cluster052, hit ratio)

Measured-window infinite-cache ceiling: 0.7483. Capacity is the number of objects, taken as a fraction of unique objects.

| Capacity | FIFO | LRU | LFU | Aged LFU | Belady OPT |
|---|---|---|---|---|---|
| 246 (0.1%) | 0.2148 | 0.2301 | 0.1423 | 0.1984 | 0.4217 |
| 2,462 (1%) | 0.4202 | 0.4468 | 0.3115 | 0.4199 | 0.5999 |
| 12,314 (5%) | 0.5466 | 0.5777 | 0.4452 | 0.5504 | 0.7013 |
| 24,629 (10%) | 0.5959 | 0.6274 | 0.5197 | 0.6084 | 0.7347 |

Gap between LRU and Belady (the room available to a learned policy): 19.2, 15.3, 12.4 and 10.7 points at the four capacities.

- LRU is the strongest simple baseline at every capacity.
- Plain LFU suffers frequency pollution. At capacity 2,462, 40.2% of the final cache had not been requested in the last 100,000 requests. Aging recovers most of the gap to LRU.
- Belady is far above every online policy, and it needs future knowledge, so no real policy can reach it. A learned policy can only use past requests and should land between LRU and Belady.
- These results come from one trace slice and may not hold on other workloads.

## Running the experiments

Run every policy on a trace with one command:

```
python -m sim.run_experiment --trace traces/cluster052.csv
```

- Results are saved to `experiments/results_<trace name>.csv`. Use `--output` to choose another path.
- `--max-requests N` loads only the first N raw records. The output name then includes N, so sliced runs never overwrite full runs.
- Capacities are 0.1%, 1%, 5% and 10% of unique objects, computed with integer arithmetic.
- Each capacity is checked automatically: hits plus misses equal the measured requests, compulsory misses match the trace, no policy exceeds the infinite-cache ceiling, and none beats Belady. The run stops if any check fails.

The raw trace is not in git. Download `cluster052.csv` from the Twitter cache-trace repository and place it in `traces/` (see `traces/README.md`).

## Tests

```
python -m pytest -v
```