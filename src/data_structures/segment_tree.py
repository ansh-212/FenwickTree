import math
from typing import List, Optional, Callable

class SegmentTree:
    """
    Optimized Segment Tree implementation for efficient range queries and updates.
    """

    def __init__(self, arr: List[float]):
        """
        Initialize Segment Tree with given array for sum operation.
        """
        self.n = len(arr) if arr else 0

        if self.n == 0:
            self.tree = []
            self.lazy = []
            return

        # Calculate tree size (next power of 2)
        height = math.ceil(math.log2(self.n)) if self.n > 0 else 0
        self.tree_size = 2 * (2 ** height) - 1

        self.tree = [0] * self.tree_size
        self.lazy = [0] * self.tree_size

        if self.n > 0:
            self._build(arr, 0, 0, self.n - 1)

    def _build(self, arr: List[float], node: int, start: int, end: int):
        """Build the segment tree recursively."""
        if node >= self.tree_size:  # Safety check
            return

        if start == end:
            self.tree[node] = arr[start]
        else:
            mid = (start + end) // 2
            left_child = 2 * node + 1
            right_child = 2 * node + 2

            if left_child < self.tree_size:
                self._build(arr, left_child, start, mid)
            if right_child < self.tree_size:
                self._build(arr, right_child, mid + 1, end)

            self.tree[node] = self.tree[left_child] + self.tree[right_child]

    def _push_down(self, node: int, start: int, end: int):
        """Push down lazy propagation values."""
        if node >= self.tree_size:  # Safety check
            return

        if self.lazy[node] != 0:
            # Apply lazy value
            self.tree[node] += self.lazy[node] * (end - start + 1)

            # Propagate to children if not a leaf
            if start != end:
                left_child = 2 * node + 1
                right_child = 2 * node + 2

                if left_child < self.tree_size:
                    self.lazy[left_child] += self.lazy[node]
                if right_child < self.tree_size:
                    self.lazy[right_child] += self.lazy[node]

            self.lazy[node] = 0

    def point_update(self, idx: int, value: float):
        """Update single element at index idx."""
        if idx < 0 or idx >= self.n:
            return
        self._point_update_helper(0, 0, self.n - 1, idx, value)

    def _point_update_helper(self, node: int, start: int, end: int, idx: int, value: float):
        if node >= self.tree_size:  # Safety check
            return

        # Push down any pending lazy updates
        self._push_down(node, start, end)

        if start == end:
            self.tree[node] = value
        else:
            mid = (start + end) // 2
            left_child = 2 * node + 1
            right_child = 2 * node + 2

            if idx <= mid:
                if left_child < self.tree_size:
                    self._point_update_helper(left_child, start, mid, idx, value)
            else:
                if right_child < self.tree_size:
                    self._point_update_helper(right_child, mid + 1, end, idx, value)

            # Update parent
            left_val = self.tree[left_child] if left_child < self.tree_size else 0
            right_val = self.tree[right_child] if right_child < self.tree_size else 0
            self.tree[node] = left_val + right_val

    def range_update(self, l: int, r: int, value: float):
        """Update all elements in range [l, r] by adding value."""
        if l < 0:
            l = 0
        if r >= self.n:
            r = self.n - 1
        if l > r:
            return
        self._range_update_helper(0, 0, self.n - 1, l, r, value)

    def _range_update_helper(self, node: int, start: int, end: int, l: int, r: int, value: float):
        if node >= self.tree_size:  # Safety check
            return

        # Push down any pending updates
        self._push_down(node, start, end)

        # No overlap
        if start > r or end < l:
            return

        # Complete overlap
        if start >= l and end <= r:
            self.lazy[node] = value
            self._push_down(node, start, end)
            return

        # Partial overlap
        mid = (start + end) // 2
        left_child = 2 * node + 1
        right_child = 2 * node + 2

        if left_child < self.tree_size:
            self._range_update_helper(left_child, start, mid, l, r, value)
            self._push_down(left_child, start, mid)

        if right_child < self.tree_size:
            self._range_update_helper(right_child, mid + 1, end, l, r, value)
            self._push_down(right_child, mid + 1, end)

        # Update parent
        left_val = self.tree[left_child] if left_child < self.tree_size else 0
        right_val = self.tree[right_child] if right_child < self.tree_size else 0
        self.tree[node] = left_val + right_val

    def range_query(self, l: int, r: int) -> float:
        """Query for sum in range [l, r]."""
        if l < 0:
            l = 0
        if r >= self.n:
            r = self.n - 1
        if l > r:
            return 0
        return self._range_query_helper(0, 0, self.n - 1, l, r)

    def _range_query_helper(self, node: int, start: int, end: int, l: int, r: int) -> float:
        if node >= self.tree_size:  # Safety check
            return 0

        # Push down any pending updates
        self._push_down(node, start, end)

        # No overlap
        if start > r or end < l:
            return 0

        # Complete overlap
        if start >= l and end <= r:
            return self.tree[node]

        # Partial overlap
        mid = (start + end) // 2
        left_child = 2 * node + 1
        right_child = 2 * node + 2

        left_sum = 0
        right_sum = 0

        if left_child < self.tree_size:
            left_sum = self._range_query_helper(left_child, start, mid, l, r)
        if right_child < self.tree_size:
            right_sum = self._range_query_helper(right_child, mid + 1, end, l, r)

        return left_sum + right_sum

    def get_memory_usage(self) -> int:
        """Return memory usage in terms of array elements."""
        return len(self.tree) + len(self.lazy)