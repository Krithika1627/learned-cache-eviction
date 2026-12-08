from sim.simulator import simulate
from sim.policies import FIFOPolicy


def test_fifo_hand_simulated_trace():
    requests = ["A", "B", "A", "C", "B", "A"]

    hits, misses, compulsory, evictions = simulate(
        requests,
        capacity=2,
        policy=FIFOPolicy(),
        warmup=0
    )

    assert hits == 2
    assert misses == 4
    assert compulsory == 3
    assert evictions == 2


def test_capacity_one():
    requests = ["A", "B", "A"]

    hits, misses, compulsory, evictions = simulate(
        requests,
        capacity=1,
        policy=FIFOPolicy(),
        warmup=0
    )

    assert hits == 0
    assert misses == 3
    assert compulsory == 2


def test_trace_shorter_than_warmup():
    requests = ["A", "B"]

    hits, misses, compulsory, evictions = simulate(
        requests,
        capacity=2,
        policy=FIFOPolicy(),
        warmup=5
    )

    assert hits == 0
    assert misses == 0
    assert compulsory == 0


def test_one_repeated_object():
    requests = ["A", "A", "A"]

    hits, misses, compulsory, evictions = simulate(
        requests,
        capacity=1,
        policy=FIFOPolicy(),
        warmup=0
    )

    assert hits == 2
    assert misses == 1
    assert compulsory == 1


def test_warmup_updates_seen():
    requests = ["A", "B", "A"]

    hits, misses, compulsory, evictions = simulate(
        requests,
        capacity=1,
        policy=FIFOPolicy(),
        warmup=1
    )

    assert hits == 0
    assert misses == 2
    assert compulsory == 1
