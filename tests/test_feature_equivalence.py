from sim.feature_state import FeatureState
from sim.learned_policy import LearnedPolicy
import math

class DummyModel:
    def predict(self, features):
        return [0] * len(features)


def test_feature_equivalence():
    requests = ["A", "B", "A", "C", "B", "D", "A", "E"]
    capacity = 3
    warmup = 100

    generator_state = FeatureState()

    learned = LearnedPolicy(
        model=DummyModel(),
        warmup=warmup,
        seed=42,
        candidate_count=3,
    )

    cache = {}

    for index, object_id in enumerate(requests):

        generator_state.on_request(object_id, index)

        if object_id in cache:
            learned.on_hit(object_id, index)
            continue

        if len(cache) >= capacity:
            victim = learned.lru.choose_victim(cache, index)

            expected = generator_state.query(victim, index)
            actual = learned.feature_state.query(victim, index)

            for name in FeatureState.FEATURE_NAMES:
                a = expected[name]
                b = actual[name]

                if math.isnan(a):
                    assert math.isnan(b), f"{name} differs"
                else:
                    assert math.isclose(a, b, rel_tol=1e-9), f"{name} differs"

            generator_state.on_evict(victim)
            learned.on_evict(victim)
            del cache[victim]

        cache[object_id] = True

        learned.on_insert(object_id, index)
        generator_state.on_insert(object_id, index)

        # Compare every currently cached object's features.
        for candidate in cache:
            expected = generator_state.query(candidate, index)
            actual = learned.feature_state.query(candidate, index)

            for name in FeatureState.FEATURE_NAMES:
                a = expected[name]
                b = actual[name]

                if math.isnan(a):
                    assert math.isnan(b), f"{name} differs"
                else:
                    assert math.isclose(a, b, rel_tol=1e-9), f"{name} differs"
