import random
import numpy as np
import time

from sim.policies import EvictionPolicy, LRUPolicy
from sim.feature_state import FeatureState


class LearnedPolicy(EvictionPolicy):
    def __init__(self, model, warmup, seed=42, candidate_count=32, feature_names=None):
        self.model = model
        self.warmup = warmup
        self.candidate_count = candidate_count

        self.rng = random.Random(seed)
        self.lru = LRUPolicy()
        self.feature_state = FeatureState()

        self.candidates = []
        self.positions = {}

        if feature_names is not None:
            self.feature_names = feature_names
        elif hasattr(model, "feature_name"):
            self.feature_names = model.feature_name()
        else:
            self.feature_names = FeatureState.FEATURE_NAMES

        self.eviction_times = []
        self.model_eviction_times = []

    def on_hit(self, object_id, index):
        self.lru.on_hit(object_id, index)
        self.feature_state.on_request(object_id, index)

    def on_insert(self, object_id, index):
        self.feature_state.on_request(object_id, index)
        self.lru.on_insert(object_id, index)
        self.feature_state.on_insert(object_id, index)

        self.positions[object_id] = len(self.candidates)
        self.candidates.append(object_id)

    def on_evict(self, object_id):
        self.feature_state.on_evict(object_id)

        position = self.positions.pop(object_id)
        last_object = self.candidates.pop()

        if position < len(self.candidates):
            self.candidates[position] = last_object
            self.positions[last_object] = position

    def choose_victim(self, cache, index):
        # Before the warm-up boundary, behave exactly like LRU.
        start_time = time.perf_counter()
        if index < self.warmup:
            victim = self.lru.choose_victim(cache, index)

            elapsed = time.perf_counter() - start_time
            self.eviction_times.append(elapsed)

            return victim

        # Sample candidates from the current cache.
        count = min(self.candidate_count, len(self.candidates))
        selected = self.rng.sample(self.candidates, count)

        # Build one feature matrix for all candidates.
        features = []

        for object_id in selected:
            values = self.feature_state.query(object_id, index)
            features.append([
                values[name] for name in self.feature_names
            ])

        feature_matrix = np.asarray(features, dtype=np.float32)

        # Predict all candidates in one call.
        predictions = self.model.predict(feature_matrix)

        # Evict the candidate with the highest predicted reuse distance.
        victim_position = int(np.argmax(predictions))
        victim = selected[victim_position]

        # Keep the internal LRU structure synchronized.
        self.lru.remove(victim)

        elapsed = time.perf_counter() - start_time

        self.eviction_times.append(elapsed)
        self.model_eviction_times.append(elapsed)
        
        return victim
