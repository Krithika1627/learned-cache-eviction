# Learned Cache Eviction

An experimental evaluation of machine-learning-based cache
eviction policies against traditional cache replacement algorithms.

## Simulation assumptions

The simulator follows a fixed set of v1 rules: only `get` and `gets` count as requests, capacity is counted in equal-sized objects, the cache starts empty, and the first 10% of requests are warm-up.

Full details, metric definitions and limitations: [report/simulation_assumptions.md](report/simulation_assumptions.md)