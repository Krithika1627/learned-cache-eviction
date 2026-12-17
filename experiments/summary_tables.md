**Gap closed vs the best online policy** (Learned - best) / (Belady - best):

| Cluster | 0.1% | 1% | 5% | 10% |
|---|---|---|---|---|
| 052 | 23.5% | 29.7% | 41.2% | 41.1% |
| 029 | 1.8% | 27.4% | 42.9% | 42.0% |
| 017 | 49.9% | 48.8% | 43.3% | 34.7% |

**Learned hit ratio vs the best online policy** (points gained in brackets):

| Cluster | 0.1% | 1% | 5% | 10% |
|---|---|---|---|---|
| 052 | 0.2706 vs 0.2253 LRU (+4.5) | 0.4880 vs 0.4421 LRU (+4.6) | 0.6265 vs 0.5742 LRU (+5.2) | 0.6742 vs 0.6243 LRU (+5.0) |
| 029 | 0.3438 vs 0.3416 LRU (+0.2) | 0.4962 vs 0.4638 LRU (+3.2) | 0.6040 vs 0.5465 LRU (+5.7) | 0.6485 vs 0.5937 LRU (+5.5) |
| 017 | 0.2538 vs 0.1724 LFU (+8.1) | 0.5249 vs 0.4432 LFU (+8.2) | 0.7211 vs 0.6671 Aged LFU (+5.4) | 0.7880 vs 0.7528 Aged LFU (+3.5) |
