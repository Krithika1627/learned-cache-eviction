import math

class FeatureState:

    HALF_LIVES = [1000, 10000, 100000]

    FEATURE_NAMES = [
        "time_since_last_access",
        "access_count",
        "gap_1",
        "gap_2",
        "gap_3",
        "mean_gap",
        "time_in_cache",
        "decayed_1000",
        "decayed_10000",
        "decayed_100000"
    ]

    def __init__(self):
        self.history = {}

    def on_request(self, object_id, index):

        # First time this object has been requested.
        if object_id not in self.history:

            scores = {}

            for half_life in self.HALF_LIVES:
                scores[half_life] = 1.0

            self.history[object_id] = {
                "last_access": index,
                "count": 1,
                "gaps": [],
                "gap_sum": 0,
                "gap_count": 0,
                "scores": scores,
                "insertion_index": None
            }

            return

        data = self.history[object_id]

        # Calculate the gap from the previous access.
        gap = index - data["last_access"]

        data["gaps"].append(gap)

        # Keep only the three most recent gaps.
        if len(data["gaps"]) > 3:
            data["gaps"].pop(0)

        # Maintain the sum of ALL gaps for mean calculation.
        data["gap_sum"] += gap
        data["gap_count"] += 1

        # Update decayed frequency scores.
        for half_life in self.HALF_LIVES:

            decay = math.log(2) / half_life

            old_score = data["scores"][half_life]

            new_score = (
                old_score * math.exp(-decay * gap) + 1
            )

            data["scores"][half_life] = new_score

        data["count"] += 1
        data["last_access"] = index

    def on_insert(self, object_id, index):

        if object_id not in self.history:
            raise ValueError(
                "Object must be processed by on_request before insertion"
            )

        # Only cache residency is reset.
        self.history[object_id]["insertion_index"] = index

    def query(self, object_id, index):

        if object_id not in self.history:
            raise ValueError("Unknown object")

        data = self.history[object_id]

        if data["insertion_index"] is None:
            raise ValueError("Object is not currently in the cache")

        gaps = data["gaps"]

        # Most recent gaps first.
        gap_1 = gaps[-1] if len(gaps) >= 1 else float("nan")
        gap_2 = gaps[-2] if len(gaps) >= 2 else float("nan")
        gap_3 = gaps[-3] if len(gaps) >= 3 else float("nan")

        mean_gap = (
            data["gap_sum"] / data["gap_count"]
            if data["gap_count"] > 0
            else float("nan")
        )

        features = {
            "time_since_last_access": index - data["last_access"],
            "access_count": data["count"],
            "gap_1": gap_1,
            "gap_2": gap_2,
            "gap_3": gap_3,
            "mean_gap": mean_gap,
            "time_in_cache": index - data["insertion_index"]
        }

        # Calculate decayed scores at the query index.
        for half_life in self.HALF_LIVES:

            decay = math.log(2) / half_life

            elapsed = index - data["last_access"]

            score_now = (
                data["scores"][half_life]
                * math.exp(-decay * elapsed)
            )

            features[f"decayed_{half_life}"] = score_now

        return features

    def on_evict(self, object_id):
        if object_id not in self.history:
            raise ValueError("Unknown object")

        self.history[object_id]["insertion_index"] = None