
from sim.learned_policy import LearnedPolicy


class DummyModel:
    def predict(self, features):
        # Highest score goes to the last sampled candidate.
        return list(range(len(features)))


def test_learned_policy_evictions():
    policy = LearnedPolicy(
        model=DummyModel(),
        warmup=2,
        seed=42,
        candidate_count=2
    )

    cache = {}

    # Insert three objects.
    for index, object_id in enumerate(["A", "B", "C"]):
        cache[object_id] = True
        policy.on_insert(object_id, index)

    # Before warmup: must evict LRU (A).
    victim = policy.choose_victim(cache, 1)
    assert victim == "A"

    del cache[victim]
    policy.on_evict(victim)

    assert "A" not in policy.positions
    assert "A" not in policy.lru.nodes
    assert "A" not in policy.feature_state.history or (
        policy.feature_state.history["A"]["insertion_index"] is None
    )

    # Insert another object.
    cache["D"] = True
    policy.on_insert("D", 3)

    # After warmup: model selects a candidate.
    victim = policy.choose_victim(cache, 2)

    assert victim in cache
    assert victim not in policy.lru.nodes

    del cache[victim]
    policy.on_evict(victim)

    assert victim not in policy.positions
    assert len(policy.candidates) == len(cache)
    assert set(policy.positions) == set(policy.candidates)
    assert set(policy.lru.nodes) == set(cache)
