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

## Results (hit ratio, first 1,000,000 records of each trace)

Capacity is the number of objects, taken as a fraction of unique objects. All results use the same rules: get/gets only, equal-sized objects, empty start, first 10% as warm-up. Every run checks its own invariants (hits plus misses equal measured requests, compulsory misses match the trace, no policy exceeds the infinite-cache ceiling or beats Belady).

### Workloads

| Cluster | Lookups | Unique objects | Top 1% of objects' share of requests | Infinite-cache ceiling | Best online policy |
|---|---|---|---|---|---|
| cluster052 | 921,543 | 246,291 | 40.1% (Gini 0.65) | 0.7483 | LRU at every capacity |
| cluster017 | 996,770 | 99,997 | 52.4% (Gini 0.83) | 0.9158 | LFU at 0.1% and 1%, aged LFU at 5% and 10% |
| cluster029 | 859,039 | 247,557 | 31.5% (Gini 0.64) | 0.7283 | LRU at every capacity |

### Gap between Belady and the best online policy (percentage points)

| Cluster | 0.1% | 1% | 5% | 10% |
|---|---|---|---|---|
| cluster052 | 19.2 | 15.3 | 12.4 | 10.7 |
| cluster017 | 15.8 | 16.2 | 12.3 | 10.1 |
| cluster029 | 12.8 | 11.8 | 13.0 | 11.5 |

This gap is the room available to a learned policy. Against LRU alone, the cluster017 gaps are larger (22.2, 22.1, 15.3, 11.8).

### cluster052

| Capacity | FIFO | LRU | LFU | Aged LFU | Belady OPT |
|---|---|---|---|---|---|
| 246 (0.1%) | 0.2148 | 0.2301 | 0.1423 | 0.1984 | 0.4217 |
| 2,462 (1%) | 0.4202 | 0.4468 | 0.3115 | 0.4199 | 0.5999 |
| 12,314 (5%) | 0.5466 | 0.5777 | 0.4452 | 0.5504 | 0.7013 |
| 24,629 (10%) | 0.5959 | 0.6274 | 0.5197 | 0.6084 | 0.7347 |

### cluster017

| Capacity | FIFO | LRU | LFU | Aged LFU | Belady OPT |
|---|---|---|---|---|---|
| 99 (0.1%) | 0.1024 | 0.1135 | 0.1769 | 0.1306 | 0.3352 |
| 999 (1%) | 0.3428 | 0.3897 | 0.4489 | 0.4361 | 0.6105 |
| 4,999 (5%) | 0.5834 | 0.6387 | 0.6626 | 0.6684 | 0.7917 |
| 9,999 (10%) | 0.6854 | 0.7365 | 0.7511 | 0.7536 | 0.8542 |

### cluster029

| Capacity | FIFO | LRU | LFU | Aged LFU | Belady OPT |
|---|---|---|---|---|---|
| 247 (0.1%) | 0.3331 | 0.3424 | 0.0390 | 0.3342 | 0.4702 |
| 2,475 (1%) | 0.4484 | 0.4678 | 0.1462 | 0.4213 | 0.5859 |
| 12,377 (5%) | 0.5327 | 0.5505 | 0.3436 | 0.5104 | 0.6805 |
| 24,755 (10%) | 0.5744 | 0.5975 | 0.4401 | 0.5876 | 0.7127 |

### Findings so far

- **No universal winner:** LRU wins on clusters052 and 029; LFU variants win on cluster017.
- **LFU is workload-sensitive:** Frequency pollution hurts LFU, while aging improves results on cluster052.
- **Belady upper bound:** Stays 10.1–19.2 percentage points above the best online policy.
- **Limitations:** Writes, deletes and object sizes are ignored; only the first million records of each cluster are evaluated.

## Running the experiments

Run every policy on a trace with one command:

```
python -m sim.run_experiment --trace traces/cluster052.csv
```

- Results are saved to `experiments/results_<trace name>.csv`. Use `--output` to choose another path.
- `--max-requests N` loads only the first N raw records. The output name then includes N, so sliced runs never overwrite full runs.
- Capacities are 0.1%, 1%, 5% and 10% of unique objects, computed with integer arithmetic.
- Each capacity is checked automatically: hits plus misses equal the measured requests, compulsory misses match the trace, no policy exceeds the infinite-cache ceiling, and none beats Belady. The run stops if any check fails.

The raw trace is not in git. Download traces from the Twitter cache-trace repository and place it in `traces/` (see `traces/README.md`).

## Tests

```
python -m pytest -v
```

## Learned policy (in progress)

An ML eviction policy that predicts how soon each cached object will be requested again, and evicts the one predicted to be furthest away. The full design is in [report/learned_eviction_policy_design.md](report/learned_eviction_policy_design.md).

**Setup**
- The filtered requests are split by index: train 0–40%, validation 40–50%, test 50–100%. Every policy is scored only on the test window.
- Label: `log(1 + min(distance to next request, W))`. Objects not requested again within the horizon `W` get the cap. A sample at index `t` is only used if `t + W` falls inside its own region, so no label sees the validation or test window.
- Each sampled eviction event has 32 random cached objects as candidates. Features use past requests only: time since last access, access count, the last three gaps, mean gap, time in cache and decayed frequency at three half-lives (1,000, 10,000 and 100,000 requests).
- `FeatureState` keeps access history across evictions and resets insertion time when an object is reinserted. The training-data generator and the policy use the same class.

**Training data (cluster052, 1% capacity = 2,462 objects)**

| | Train | Validation |
|---|---|---|
| Horizon W | 17,784 | 17,784 |
| Sampled events | 38,379 | 8,085 |
| Rows | 1,228,128 | 258,720 |
| Labels capped at W | 69.0% | 68.9% |

Samples are generated while LRU runs, so they come from LRU's cache states. A model driving the cache will visit different states, which is a known limitation.

**Generate and check the data**

```
python3 -m train.generate_samples --trace traces/cluster052.csv --capacity-fraction 0.01
python3 -m train.generate_samples --trace traces/cluster052.csv --capacity-fraction 0.01 --region validation

python3 -m train.check_samples --file data/cluster052_cap1_samples.csv.gz \
    --horizon 17784 --boundary 368617 --validation-boundary 460771 --region train
python3 -m train.check_samples --file data/cluster052_cap1_validation.csv.gz \
    --horizon 17784 --boundary 368617 --validation-boundary 460771 --region validation
```

The checker confirms 32 candidates per event, that every sampled index stays inside its region with `t + W` before the boundary, and that each label matches its distance.

### Model and offline validation (cluster052, 1% capacity)

LightGBM regression (31 leaves, learning rate 0.05, early stopping on the validation samples; best iteration 112). Trained on the 1,228,128 training rows only.

**Offline check:** for each sampled eviction event, every method picks one victim from the same 32 candidates. A pick is a "bad eviction" if that object is requested again within the horizon W (17,784 requests).

| Method | Validation (8,085 events) | Test (49,402 events) |
|---|---|---|
| Random | 30.66% | 31.26% |
| LRU | 23.10% | 22.59% |
| Model | 3.46% | 3.68% |
| Oracle | 0.00% | 0.00% |

- Top features by gain: `decayed_100000`, `mean_gap`, `time_since_last_access`. Gain importance is not causal, because the features are correlated. The feature ablation will test them properly.
- This is an offline proxy on cache states produced by LRU, not a hit-ratio result. Most candidates are not reused within W, so the metric is easy to saturate. Real hit ratios come from running the model inside the simulator.
- The test samples were not used for training or tuning.

```
python3 -m train.train_model
python3 -m train.generate_samples --trace traces/cluster052.csv --capacity-fraction 0.01 --region test --output data/cluster052_cap1_test.csv.gz
python3 -m train.evaluate_test
```

Results are saved to `experiments/validation_cluster052_cap1.json` and `experiments/test_cluster052_cap1.json`.

### Learned policy in the simulator (cluster052, 1% capacity = 2,462 objects)

Test window = last 50% of requests; all policies start from an empty cache and are scored only on that window. The learned policy acts like LRU before the window starts.

| Policy | Hit ratio |
|---|---|
| FIFO | 0.4156 |
| LRU | 0.4421 |
| LFU | 0.3056 |
| Aged LFU | 0.4151 |
| **Learned (LightGBM, mean of 3 seeds)** | **0.4880** |
| Belady OPT | 0.5966 |

- Learned vs LRU: +4.6 points. Gap closed against LRU (also the best online baseline here): about 30%.
- Seeds 42, 43 and 44 give 0.4879 to 0.4881, so candidate sampling barely matters.
- Eviction cost in Python (sampling, features, model call): mean about 185 µs, p99 212–242 µs.
- One cluster and one capacity so far. The model was trained on the first 40% only.

Run: `python3 -m sim.run_learned_experiment`. Results go to `experiments/learned_cluster052_cap1.csv`.