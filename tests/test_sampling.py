
from sim.sampling import (
    first_n_sample,
    object_hash_sample,
    stable_hash
)


def test_first_n_sample():
    requests = [
        (1, "A", 5, 100, 1, "get", 0),
        (2, "B", 5, 200, 1, "get", 0),
        (3, "C", 5, 50, 1, "get", 0),
    ]

    result = first_n_sample(requests, 2)

    assert len(result) == 2
    assert result == requests[:2]


def test_stable_hash_is_reproducible():
    assert stable_hash("object-A") == stable_hash("object-A")


def test_object_hash_sample_is_reproducible():
    requests = [
        (1, "A", 5, 100, 1, "get", 0),
        (2, "B", 5, 200, 1, "get", 0),
        (3, "A", 5, 100, 1, "get", 0),
        (4, "C", 5, 50, 1, "get", 0),
    ]

    result1 = object_hash_sample(requests, keep_every=2)
    result2 = object_hash_sample(requests, keep_every=2)

    assert result1 == result2


def test_object_hash_keeps_all_occurrences():
    requests = [
        (1, "A", 5, 100, 1, "get", 0),
        (2, "B", 5, 200, 1, "get", 0),
        (3, "A", 5, 100, 1, "get", 0),
    ]

    result = object_hash_sample(requests, keep_every=1)

    assert result == requests
