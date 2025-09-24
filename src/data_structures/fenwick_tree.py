from typing import List
import numpy as np

class FenwickTree:
    """
    Optimized Fenwick Tree (Binary Indexed Tree) implementation.
    """

    def __init__(self, n: int):
        """Initialize Fenwick Tree with size n."""
        self.n = n
        self.tree = [0] * (n + 1)  # 1-indexed array

    @classmethod
    def from_array(cls, arr: List[float]):
        """
        Create Fenwick Tree from existing array using O(n) construction.
        This is the OPTIMIZED version.
        """
        n = len(arr)
        fenwick = cls(n)

        # Method 1: Direct O(n) construction
        # Copy array values to tree (1-indexed)
        fenwick.tree[1:n+1] = arr[:]

        # Build tree in O(n) by cascading values upward
        for i in range(1, n + 1):
            parent_idx = i + (i & -i)
            if parent_idx <= n:
                fenwick.tree[parent_idx] += fenwick.tree[i]

        return fenwick

    @classmethod
    def from_array_naive(cls, arr: List[float]):
        """
        Naive O(n log n) construction for comparison.
        """
        n = len(arr)
        fenwick = cls(n)
        for i, val in enumerate(arr):
            fenwick.update(i, val)
        return fenwick

    def update(self, idx: int, delta: float):
        """Add delta to element at index idx (0-based)."""
        idx += 1  # Convert to 1-based indexing
        while idx <= self.n:
            self.tree[idx] += delta
            idx += idx & (-idx)

    def prefix_sum(self, idx: int) -> float:
        """Get sum of elements from index 0 to idx inclusive (0-based)."""
        if idx < 0:
            return 0
        idx = min(idx, self.n - 1)  # Bound check
        idx += 1  # Convert to 1-based indexing
        result = 0
        while idx > 0:
            result += self.tree[idx]
            idx -= idx & (-idx)
        return result

    def range_sum(self, l: int, r: int) -> float:
        """Get sum of elements in range [l, r] (0-based)."""
        if l > r or r < 0 or l >= self.n:
            return 0
        if l <= 0:
            return self.prefix_sum(r)
        return self.prefix_sum(r) - self.prefix_sum(l - 1)

    def point_update(self, idx: int, value: float):
        """Set element at index idx to value (0-based)."""
        if idx < 0 or idx >= self.n:
            return
        current = self.range_sum(idx, idx)
        delta = value - current
        self.update(idx, delta)

    def get_memory_usage(self) -> int:
        """Return memory usage in terms of array elements."""
        return len(self.tree)