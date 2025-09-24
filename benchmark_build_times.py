import time
import numpy as np
from src.data_structures.segment_tree import SegmentTree
from src.data_structures.fenwick_tree import FenwickTree
from src.data_structures.range_optimized_bit import RangeOptimizedBIT

def benchmark_build(name, build_func, data):
    """Benchmark build time."""
    times = []
    for _ in range(5):  # Run 5 times for average
        start = time.perf_counter()
        ds = build_func(data)
        times.append((time.perf_counter() - start) * 1000)
    return np.mean(times), np.std(times)

# Test different sizes
sizes = [1000, 5000, 10000]

print("="*70)
print("BUILD TIME COMPARISON (milliseconds)")
print("="*70)

for n in sizes:
    print(f"\nArray Size: {n}")
    print("-"*40)

    data = list(np.random.uniform(0, 1000, n))

    # Segment Tree
    mean, std = benchmark_build("SegmentTree",
                                lambda d: SegmentTree(d),
                                data)
    print(f"Segment Tree:           {mean:8.2f} ± {std:5.2f} ms")

    # Fenwick Tree - Optimized O(n)
    mean, std = benchmark_build("FenwickTree-O(n)",
                                lambda d: FenwickTree.from_array(d),
                                data)
    print(f"Fenwick Tree (O(n)):     {mean:8.2f} ± {std:5.2f} ms")

    # Fenwick Tree - Naive O(n log n)
    mean, std = benchmark_build("FenwickTree-Naive",
                                lambda d: FenwickTree.from_array_naive(d),
                                data)
    print(f"Fenwick Tree (naive):    {mean:8.2f} ± {std:5.2f} ms")

    # Range-Optimized BIT - Optimized
    mean, std = benchmark_build("ROBIT-O(n)",
                                lambda d: RangeOptimizedBIT.from_array(d),
                                data)
    print(f"Range-Opt BIT (O(n)):    {mean:8.2f} ± {std:5.2f} ms")

    # Range-Optimized BIT - Naive
    if n <= 5000:  # Skip for 10000 as it's too slow
        mean, std = benchmark_build("ROBIT-Naive",
                                    lambda d: RangeOptimizedBIT.from_array_naive(d),
                                    data)
        print(f"Range-Opt BIT (naive):   {mean:8.2f} ± {std:5.2f} ms")

print("\n" + "="*70)
print("COMPLEXITY ANALYSIS")
print("="*70)
print("✓ Segment Tree:         O(n) - Recursive build")
print("✓ Fenwick Tree:         O(n) - Optimized cascading build")
print("✗ Fenwick Tree (naive): O(n log n) - Individual updates")
print("✓ Range-Opt BIT:        O(n) - Difference array + FT build")
print("✗ Range-Opt BIT (naive): O(n log n) - Individual range updates")