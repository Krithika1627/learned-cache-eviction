from sim.simulator import simulate
from sim.policies import FIFOPolicy
from sim.policies import LRUPolicy
from sim.policies import LFUPolicy
from sim.policies import AgedLFUPolicy
from sim.policies import BeladyPolicy
from sim.policies import build_next_use
import random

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


def test_lru_eviction():
    requests = ["A", "B", "A", "C", "B"]

    hits, misses, compulsory, evictions = simulate(
        requests,
        capacity=2,
        policy=LRUPolicy(),
        warmup=0
    )

    assert hits == 1
    assert misses == 4
    assert compulsory == 3
    assert evictions == 2


def test_lfu_eviction():
    requests = ["A", "A", "B", "C"]

    hits, misses, compulsory, evictions = simulate(
        requests,
        capacity=2,
        policy=LFUPolicy(),
        warmup=0
    )

    assert hits == 1
    assert misses == 3
    assert compulsory == 3
    assert evictions == 1


def test_lfu_lru_tiebreak():
    requests = ["A", "B", "C"]

    hits, misses, compulsory, evictions = simulate(
        requests,
        capacity=2,
        policy=LFUPolicy(),
        warmup=0
    )

    assert hits == 0
    assert misses == 3
    assert compulsory == 3
    assert evictions == 1


def test_aged_lfu_halves_frequencies():
    requests = ["A", "B", "A"]

    policy = AgedLFUPolicy(aging_interval=3)

    simulate(
        requests,
        capacity=2,
        policy=policy,
        warmup=0
    )

    assert policy.counts["A"] == 1
    assert policy.counts["B"] == 0
    assert policy.min_count == 0

def test_aged_lfu_preserves_lru_tiebreak():
    requests = ["A", "B", "A", "C", "D"]

    policy = AgedLFUPolicy(aging_interval=4)

    hits, misses, compulsory, evictions = simulate(
        requests,
        capacity=3,
        policy=AgedLFUPolicy(aging_interval=4),
        warmup=0
    )

    assert hits == 1
    assert misses == 4
    assert compulsory == 4
    assert evictions == 1

    # After aging, B and C both have frequency zero.
    # B is older, so D's insertion should evict B.
    assert "B" not in policy.nodes

def test_build_next_use():
    requests = ["A", "B", "A", "C", "B", "A"]

    assert build_next_use(requests) == [2, 4, 5, 6, 6, 6]

def test_belady_evicts_object_used_farthest_in_future():
    requests = ["A", "B", "A", "C", "B"]

    policy = BeladyPolicy(requests)

    hits, misses, compulsory, evictions = simulate(
        requests,
        capacity=2,
        policy=policy,
        warmup=0
    )

    assert hits == 2
    assert misses == 3
    assert compulsory == 3
    assert evictions == 1


def test_belady_evicts_object_never_used_again():
    requests = ["A", "B", "C", "A", "B", "D", "A", "B"]

    policy = BeladyPolicy(requests)

    hits, misses, compulsory, evictions = simulate(
        requests,
        capacity=3,
        policy=policy,
        warmup=0
    )

    assert hits == 4
    assert misses == 4
    assert compulsory == 4
    assert evictions == 1

    assert "C" not in policy.current_next
    assert set(policy.current_next) == {"A", "B", "D"}


def test_belady_is_at_least_as_good_as_other_policies():
    rng = random.Random(42)

    for _ in range(30):
        requests = [
            rng.choice(["A", "B", "C", "D", "E", "F"])
            for _ in range(40)
        ]

        for capacity in [1, 2, 3, 4]:
            belady_policy = BeladyPolicy(requests)

            belady_hits, _, _, _ = simulate(
                requests, capacity, belady_policy, warmup=0
            )

            policies = [
                FIFOPolicy(),
                LRUPolicy(),
                LFUPolicy()
            ]

            for policy in policies:
                hits, _, _, _ = simulate(
                    requests, capacity, policy, warmup=0
                )

                assert belady_hits >= hits, (
                    f"Belady performed worse: "
                    f"capacity={capacity}, "
                    f"Belady={belady_hits}, "
                    f"other={hits}, "
                    f"policy={type(policy).__name__}, "
                    f"requests={requests}"
                )