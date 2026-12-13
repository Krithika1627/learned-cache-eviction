from collections import deque
from collections import OrderedDict
from itertools import count
import heapq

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
    
    def on_request(self, index):
        pass

    def on_evict(self, object_id):
        pass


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

class Node:
    def __init__(self, key):
        self.key = key
        self.prev = None
        self.next = None


class LRUPolicy(EvictionPolicy):
    def __init__(self):
        self.nodes = {}

        self.head = Node(None)
        self.tail = Node(None)

        self.head.next = self.tail
        self.tail.prev = self.head

    def remove_node(self, node):
        node.prev.next = node.next
        node.next.prev = node.prev

    def add_front(self, node):
        node.next = self.head.next
        node.prev = self.head

        self.head.next.prev = node
        self.head.next = node

    def on_hit(self, object_id, index):
        node = self.nodes[object_id]
        self.remove_node(node)
        self.add_front(node)

    def on_insert(self, object_id, index):
        node = Node(object_id)
        self.nodes[object_id] = node
        self.add_front(node)

    def choose_victim(self, cache, index):
        victim = self.tail.prev.key
        return self.remove(victim)

    def remove(self, object_id):
        if object_id not in self.nodes:
            raise KeyError(f"Object {object_id} not found in LRU")

        node = self.nodes[object_id]
        self.remove_node(node)
        del self.nodes[object_id]

        return object_id

class FrequencyList:
    def __init__(self):
        self.head = Node(None)
        self.tail = Node(None)

        self.head.next = self.tail
        self.tail.prev = self.head

    def add_front(self, node):
        node.next = self.head.next
        node.prev = self.head

        self.head.next.prev = node
        self.head.next = node

    def remove_node(self, node):
        node.prev.next = node.next
        node.next.prev = node.prev

    def pop_lru(self):
        node = self.tail.prev
        self.remove_node(node)
        return node

    def is_empty(self):
        return self.head.next == self.tail


class LFUPolicy(EvictionPolicy):
    def __init__(self):
        self.nodes = {}
        self.counts = {}
        self.frequency_lists = {}
        self.min_count = 0

    def get_frequency_list(self, count):
        if count not in self.frequency_lists:
            self.frequency_lists[count] = FrequencyList()

        return self.frequency_lists[count]

    def on_hit(self, object_id, index):
        old_count = self.counts[object_id]

        old_list = self.frequency_lists[old_count]
        node = self.nodes[object_id]

        old_list.remove_node(node)

        if old_list.is_empty() and old_count == self.min_count:
            self.min_count += 1

        new_count = old_count + 1

        new_list = self.get_frequency_list(new_count)
        new_list.add_front(node)

        self.counts[object_id] = new_count

    def on_insert(self, object_id, index):
        node = Node(object_id)

        self.nodes[object_id] = node
        self.counts[object_id] = 1

        frequency_list = self.get_frequency_list(1)
        frequency_list.add_front(node)

        self.min_count = 1

    def choose_victim(self, cache, index):
        frequency_list = self.frequency_lists[self.min_count]

        node = frequency_list.pop_lru()
        object_id = node.key

        del self.nodes[object_id]
        del self.counts[object_id]

        return object_id



class AgedLFUPolicy(LFUPolicy):
    def __init__(self, aging_interval):
        super().__init__()

        if aging_interval <= 0:
            raise ValueError("Aging interval must be positive")

        self.aging_interval = aging_interval

        # Maintains objects from least recently used to
        # most recently used.
        self.recency = OrderedDict()

    def on_hit(self, object_id, index):
        super().on_hit(object_id, index)

        # Move this object to the most recently used position.
        self.recency.move_to_end(object_id)

    def on_insert(self, object_id, index):
        super().on_insert(object_id, index)

        self.recency[object_id] = None

    def choose_victim(self, cache, index):
        victim = super().choose_victim(cache, index)

        del self.recency[victim]

        return victim

    def age_frequencies(self):
        new_frequency_lists = {}

        # Iterate from LRU to MRU.
        # Adding each node to the front preserves recency
        # order when multiple old frequencies merge.
        for object_id in self.recency:

            old_count = self.counts[object_id]
            new_count = old_count // 2

            self.counts[object_id] = new_count

            if new_count not in new_frequency_lists:
                new_frequency_lists[new_count] = FrequencyList()

            node = self.nodes[object_id]
            new_frequency_lists[new_count].add_front(node)

        self.frequency_lists = new_frequency_lists

        if self.frequency_lists:
            self.min_count = min(self.frequency_lists)
        else:
            self.min_count = 0

    def on_request(self, index):
        # index is zero-based, so index + 1 is the
        # number of requests processed so far.
        if (index + 1) % self.aging_interval == 0:
            self.age_frequencies()



def build_next_use(requests):
    n = len(requests)

    next_use = [n] * n
    last_seen = {}

    for i in range(n - 1, -1, -1):
        object_id = requests[i]

        if object_id in last_seen:
            next_use[i] = last_seen[object_id]

        last_seen[object_id] = i

    return next_use


class BeladyPolicy(EvictionPolicy):
    def __init__(self, requests):
        self.next_use = build_next_use(requests)

        self.heap = []
        self.current_next = {}
        self.sequence = count()

    def update(self, object_id, index):
        future_index = self.next_use[index]

        self.current_next[object_id] = future_index

        heapq.heappush(
            self.heap,
            (-future_index, next(self.sequence), object_id)
        )

    def on_hit(self, object_id, index):
        self.update(object_id, index)

    def on_insert(self, object_id, index):
        self.update(object_id, index)

    def choose_victim(self, cache, index):
        while self.heap:
            negative_next, _, object_id = heapq.heappop(self.heap)

            future_index = -negative_next

            # Ignore stale entries.
            if object_id not in cache:
                continue

            if self.current_next.get(object_id) != future_index:
                continue

            del self.current_next[object_id]
            return object_id

        raise RuntimeError("Belady heap is empty")
