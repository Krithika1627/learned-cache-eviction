def first_n_sample(requests, n):
    """
    Keep the first n requests in their original order.
    """
    return requests[:n]


def stable_hash(text):
    """
    Deterministic hash function.
    Unlike Python's built-in hash(), this produces
    the same result across different runs.
    """
    value = 0

    for ch in text:
        value = (value * 31 + ord(ch)) % 1000000007

    return value


def object_hash_sample(requests, keep_every=10):
    """
    Keep all requests belonging to approximately
    1 in every keep_every objects.
    """
    if keep_every <= 0:
        raise ValueError("keep_every must be positive")

    selected = set()

    for request in requests:
        object_id = request[1]

        if stable_hash(object_id) % keep_every == 0:
            selected.add(object_id)

    return [
        request for request in requests
        if request[1] in selected
    ]
