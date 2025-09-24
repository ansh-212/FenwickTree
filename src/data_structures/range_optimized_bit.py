from typing import List
from .fenwick_tree import FenwickTree

class RangeOptimizedBIT:
    """
    Optimized Range-Optimized Binary Indexed Tree with O(n) construction.
    """

    def __init__(self, n: int):
        """Initialize Range-Optimized BIT with size n."""
        self.n = n
        self.tree1 = FenwickTree(n)  # For range updates
        self.tree2 = FenwickTree(n)  # For position correction

    @classmethod
    def from_array(cls, arr: List[float]):
        """
        OPTIMIZED: Create Range-Optimized BIT from existing array in O(n).
        """
        n = len(arr)
        robit = cls(n)

        # Instead of doing n range updates (O(n log n)),
        # we'll build the difference array and construct trees directly

        # Build difference array for tree1
        diff = [0] * n
        diff[0] = arr[0] if n > 0 else 0
        for i in range(1, n):
            diff[i] = arr[i] - arr[i-1]

        # Build tree1 from difference array
        robit.tree1 = FenwickTree.from_array(diff)

        # Tree2 stays at zero initially (no position corrections needed for initial values)
        # This is because we're representing the original array, not updates

        return robit

    @classmethod
    def from_array_naive(cls, arr: List[float]):
        """
        Naive O(n log n) construction for comparison.
        """
        n = len(arr)
        robit = cls(n)
        for i, val in enumerate(arr):
            robit.range_update(i, i, val)
        return robit

    def range_update(self, l: int, r: int, value: float):
        """Add value to all elements in range [l, r]."""
        if l < 0:
            l = 0
        if r >= self.n:
            r = self.n - 1
        if l > r:
            return

        # Update tree1 for range effect
        self.tree1.update(l, value)
        if r + 1 < self.n:
            self.tree1.update(r + 1, -value)

        # Update tree2 for position correction
        self.tree2.update(l, value * l)
        if r + 1 < self.n:
            self.tree2.update(r + 1, -value * (r + 1))

    def prefix_sum(self, idx: int) -> float:
        """Get sum of elements from index 0 to idx inclusive."""
        if idx < 0:
            return 0
        if idx >= self.n:
            idx = self.n - 1
        return self.tree1.prefix_sum(idx) * (idx + 1) - self.tree2.prefix_sum(idx)

    def range_sum(self, l: int, r: int) -> float:
        """Get sum of elements in range [l, r]."""
        if l > r or r < 0 or l >= self.n:
            return 0
        if l <= 0:
            return self.prefix_sum(r)
        return self.prefix_sum(r) - self.prefix_sum(l - 1)

    def point_update(self, idx: int, value: float):
        """Set element at index idx to value."""
        if idx < 0 or idx >= self.n:
            return
        current = self.range_sum(idx, idx)
        delta = value - current
        self.range_update(idx, idx, delta)

    def get_memory_usage(self) -> int:
        """Return memory usage in terms of array elements."""
        return self.tree1.get_memory_usage() + self.tree2.get_memory_usage()