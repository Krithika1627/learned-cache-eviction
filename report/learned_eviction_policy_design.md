## 1. Evaluation strategy

- Split the filtered lookup requests by index: **train** 0–40%, **validation** 40–50%, **test** 50–100%.
- Every policy replays the full filtered list from request 0 with an empty cache. Metrics are counted only for requests at or after the 50% mark (warm-up fraction 0.5).
- Before the 50% mark, the learned policy behaves exactly like LRU. From the 50% mark it uses the model.
- Baselines (FIFO, LRU, LFU, Aged LFU, Belady) are rerun with `--warmup-fraction 0.5`. The infinite-cache ceiling is recomputed for the test window.
- Same capacities, same assumptions and same window for every policy.
- One model is trained per (cluster, capacity). With 3 clusters and 4 capacities that is 12 models. Pooling capacities is a later extension.

## 2. Prediction target

At eviction time `t`, for a cached object `x`:

`distance = next_request_index(x) - t`

`label = log(1 + min(distance, W))`

- `W` is a fixed horizon. An object that is never requested again, or not requested within `W`, gets `distance = W`.
- This is a "relaxed Belady" target: all objects reused beyond `W` count as equally far.
- Initial choice: `W = min(4 * capacity / LRU_miss_ratio_on_train, 10% of filtered requests)`, rounded. Record `W` per (cluster, capacity) and the fraction of labels that hit `W`.

### No-leakage rule
- Training samples are generated only at times `t` with `t + W < train_boundary`, where `train_boundary` is the 40% index. Validation samples use `t` with `train_boundary <= t` and `t + W < validation_boundary`, where `validation_boundary` is the 50% index.
- Every label is therefore computed from requests that occur before its own boundary. No label depends on the validation or test window.
- Eviction events happen on a miss at request index `t`, before the new object is inserted. Features are computed from requests up to and including `t`. The requested object is not a candidate, since it is not yet cached. A candidate's label uses its next request strictly after `t`.
- Boundaries are exclusive: training requests are [0, train_boundary), validation requests are [train_boundary, validation_boundary), and test requests are [validation_boundary, N). Labels are capped at W and must not inspect requests at or beyond their respective region's exclusive boundary.

## 3. Candidate sampling

- At a sampled eviction event, sample `K = 32` objects from the current cache. If the cache holds 32 objects or fewer, use all of them.
- Training samples come from a simulation that runs LRU over the training region. Take every `m`-th eviction event.
- Choose `m` so the dataset has about 1–2 million rows (32 rows per event), or use every event if the trace gives fewer.
- Separate seeded random generators for data generation (seed 42) and for the policy (seeds 42, 43, 44; see Section 9).
- Maintain a list of cached objects and a dictionary of positions. This supports O(1) insertion and removal; sampling K unique candidates takes O(K) time.

## 4. Features (past information only)

| Feature | Definition | Missing value |
|---|---|---|
| Time since last access | `t - last_access` | never missing |
| Access count | Accesses so far, including before eviction | never missing |
| Gap 1, 2, 3 | Three most recent inter-arrival gaps | NaN if fewer accesses |
| Mean gap | Average of all gaps so far | NaN if fewer than 2 accesses |
| Time in cache | `t - insertion_index` | never missing |
| Decayed frequency, 3 half-lives | `H = 1,000 / 10,000 / 100,000` requests | never missing |

Decayed frequency, updated at every access of the object:
`score = score * exp(-lambda * (t_access - t_prev_access)) + 1`, with `lambda = ln(2) / H`.

Before using it at query time `t`, decay it to `t`:
`score_now = score * exp(-lambda * (t - last_access))`.

Object IDs are never used as features.

## 5. FeatureState (shared code)

One `FeatureState` class is used by the training-data generator and the learned policy.

- `on_request(object, index)` is called on every request, hit or miss, and updates historical features.
- `on_insert(object, index)` is called when an object enters the cache, and sets that object's `insertion_index`.
- Access history (count, gaps, decayed scores, last access) persists across evictions. Cache residency data (`insertion_index`) is reset on every reinsertion. Example: A enters at 10, is evicted at 50 and reinserted at 80. Its count and gaps are kept, and its time in cache restarts from 80.
- `query(object, t)` returns the feature vector without changing any state.
- Test: features at index `t` must be identical when the trace is cut right after `t`.
- `FeatureState` is updated on every request from index 0, including the LRU phase before the 50% mark, so features at the cutoff reflect the full history.

## 6. Model

- LightGBM regression on the label above, with small trees (initial: 31 leaves, up to 300 rounds, early stopping on the validation samples) to keep inference cheap.
- Train on the train-region samples. Use the validation samples only for early stopping and design decisions.
- The test window is evaluated once the design is fixed.

## 7. Validation (go/no-go before building the policy)

On the validation events, using the same 32-candidate sampling, compare four choosers: the model, LRU, random and a true-distance oracle among the candidates. Report:

- Mean true distance (capped at `W`) of the chosen victim.
- Fraction of decisions that evict an object reused within `W` (bad evictions).
- RMSE on the log label, for reference.
- Each sampled event has an event ID and one fixed set of up to 32 candidates. The model, LRU, random and oracle choosers all pick from that same set. The LRU chooser takes the least recently accessed candidate in the set, and the oracle takes the candidate with the largest true distance.

**Go/no-go:** the model's victims should be further in the future than LRU's. If not, debug features and labels before writing the policy.

## 8. Learned eviction policy

1. Before the 50% mark: LRU.
2. After it, when the cache is full: sample 32 cached objects (or all if fewer).
3. Compute features with `FeatureState.query`.
4. Score all candidates in one batched model call.
5. Evict the highest predicted distance.

Optional ablation: always include the LRU victim among the candidates.

## 9. Evaluation metrics

- Hit ratio and miss ratio on the test window.
- **Gap closed against two references**, per cluster and capacity:
  - vs LRU: `(Learned - LRU) / (Belady - LRU)`
  - vs the best online baseline (FIFO, LRU, LFU, Aged LFU): `(Learned - Best) / (Belady - Best)`
  - If the gap in the denominator is under 1 point, report the absolute difference instead.
- Cost of the full eviction operation (sampling, feature extraction, prediction, selection): mean and p99, in microseconds.
- Primary seed 42 for training-data generation and the model.
- Test-window policy runs use seeds 42, 43 and 44 for candidate sampling. The model is trained once; only the candidate sampling varies.
- Report the mean and range of hit ratio across the three seeds.
- Feature ablation, per cluster: recency only; + frequency; + gaps; + decayed scores.

## 10. Constraints and known risks

- No future information in features or in the policy's decisions. Belady is only an offline reference.
- Writes and deletes are ignored (v1 model).
- **Distribution shift:** training samples come from LRU's cache states, but the learned policy creates different ones. Documented limitation. Optional extension: regenerate samples under the learned policy.
- **Runtime:** model calls at every test-window eviction are slow in Python. Time one run before running the full grid.
- **Horizon sensitivity:** optional check with `W` halved and doubled.
- One slice per cluster, so conclusions are limited to these slices.

## 11. Initial parameters

| Parameter | Initial value |
|---|---|
| Train / validation / test | 0–40% / 40–50% / 50–100% |
| Candidates K | 32 |
| Horizon W | min(4 × capacity / LRU miss ratio on train, 10% of requests) |
| Sample interval m | Chosen for 1–2 million rows |
| Decay half-lives | 1,000 / 10,000 / 100,000 |
| Seed | 42 |
| LightGBM | 31 leaves, up to 300 rounds, early stopping |

These are starting values, not claimed optimal.