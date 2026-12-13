import math

from sim.feature_state import FeatureState


def test_cut_the_trace():
    trace = ["A", "B", "A", "C", "A", "B"]
    t = 4

    def run_and_capture(requests):
        state = FeatureState()

        for index, obj in enumerate(requests):
            state.on_request(obj, index)

            if obj not in state.history:
                continue

            if state.history[obj]["insertion_index"] is None:
                state.on_insert(obj, index)

            if index == t:
                captured = state.query("A", t)

        return captured

    full_result = run_and_capture(trace)
    cut_result = run_and_capture(trace[:t + 1])

    for key in full_result:
        a = full_result[key]
        b = cut_result[key]

        if math.isnan(a):
            assert math.isnan(b)
        else:
            assert math.isclose(a, b)


def test_reinsertion():
    state = FeatureState()

    state.on_request("A", 10)
    state.on_insert("A", 10)

    state.on_request("A", 20)
    state.on_request("A", 35)

    state.on_evict("A")

    state.on_request("A", 80)
    state.on_insert("A", 80)

    features = state.query("A", 100)

    assert features["access_count"] == 4
    assert features["gap_1"] == 45
    assert features["gap_2"] == 15
    assert features["gap_3"] == 10
    assert features["time_in_cache"] == 20


def test_decay():
    state = FeatureState()

    state.on_request("A", 0)
    state.on_insert("A", 0)

    state.on_request("A", 1000)

    features = state.query("A", 2000)

    expected_1000 = 0.75

    expected_10000 = (
        1 + math.exp(-math.log(2) * 1000 / 10000)
    ) * math.exp(-math.log(2) * 1000 / 10000)

    expected_100000 = (
        1 + math.exp(-math.log(2) * 1000 / 100000)
    ) * math.exp(-math.log(2) * 1000 / 100000)

    assert math.isclose(features["decayed_1000"], expected_1000)
    assert math.isclose(features["decayed_10000"], expected_10000)
    assert math.isclose(features["decayed_100000"], expected_100000)

def test_get_label():
    from train.generate_samples import get_label, build_occurrence_positions

    requests = ["A", "B", "A", "C", "B", "A"]
    positions = build_occurrence_positions(requests)

    # B at index 1 is next requested at index 4.
    distance, label = get_label("B", 1, 10, positions)

    assert distance == 3
    assert math.isclose(label, math.log1p(3))

    # A at index 5 has no future occurrence.
    distance, label = get_label("A", 5, 10, positions)

    assert distance == 10
    assert math.isclose(label, math.log1p(10))