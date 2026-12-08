from collections import deque

class EvictionPolicy:
    """
    Base interface for all cache eviction policies.
    """

    def on_hit(self, object_id, index):
        raise NotImplementedError

    def on_insert(self, object_id, index):
        raise NotImplementedError

    def choose_victim(self, cache, index):
        raise NotImplementedError


class FIFOPolicy(EvictionPolicy):
    """
    First-In, First-Out eviction.

    Evicts the object that was inserted earliest.
    A cache hit does not change insertion order.
    """

    def __init__(self):
        self.insertion_order = deque()

    def on_hit(self, object_id, index):
        # FIFO does not update order on a hit.
        pass

    def on_insert(self, object_id, index):
        self.insertion_order.append(object_id)

    def choose_victim(self, cache, index):
        # The oldest inserted object is at the front.
        victim = self.insertion_order.popleft()

        return victim
