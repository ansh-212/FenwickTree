import time
import numpy as np
from src.data_structures.segment_tree import SegmentTree
from src.data_structures.fenwick_tree import FenwickTree
from src.data_structures.range_optimized_bit import RangeOptimizedBIT

def benchmark_structure(name, data_structure, operations):
    """Benchmark a single data structure."""
    times = []

    for op_type, params in operations:
        start = time.perf_counter()

        if op_type == "range_query":
            if hasattr(data_structure, 'range_query'):
                data_structure.range_query(*params)
            else:
                data_structure.range_sum(*params)
        elif op_type == "point_update":
            data_structure.point_update(*params)
        elif op_type == "range_update" and hasattr(data_structure, 'range_update'):
            data_structure.range_update(*params)

        times.append((time.perf_counter() - start) * 1000)

    return {
        "avg_time": np.mean(times),
        "min_time": np.min(times),
        "max_time": np.max(times)
    }

# Test with N=1000
print("Testing with N=1000")
data = list(np.random.uniform(0, 1000, 1000))

# Generate test operations
operations = []
for _ in range(100):
    op_type = np.random.choice(["range_query", "point_update", "range_update"])
    if op_type == "range_query":
        l = np.random.randint(0, 900)
        r = np.random.randint(l, 1000)
        operations.append(("range_query", (l, r)))
    elif op_type == "point_update":
        idx = np.random.randint(0, 1000)
        val = np.random.uniform(0, 1000)
        operations.append(("point_update", (idx, val)))
    else:
        l = np.random.randint(0, 900)
        r = np.random.randint(l, 1000)
        val = np.random.uniform(-100, 100)
        operations.append(("range_update", (l, r, val)))

# Test each structure
print("\n" + "="*60)
print("PERFORMANCE RESULTS (100 operations on N=1000)")
print("="*60)

# Segment Tree
print("\n1. Segment Tree:")
st = SegmentTree(data.copy())
st_results = benchmark_structure("SegmentTree", st, operations)
print(f"   Average: {st_results['avg_time']:.4f}ms")
print(f"   Min: {st_results['min_time']:.4f}ms")
print(f"   Max: {st_results['max_time']:.4f}ms")
print(f"   Memory: {st.get_memory_usage()} elements")

# Fenwick Tree (skip range updates)
print("\n2. Fenwick Tree:")
ft = FenwickTree.from_array(data.copy())
ft_ops = [op for op in operations if op[0] != "range_update"]
ft_results = benchmark_structure("FenwickTree", ft, ft_ops)
print(f"   Average: {ft_results['avg_time']:.4f}ms")
print(f"   Min: {ft_results['min_time']:.4f}ms")
print(f"   Max: {ft_results['max_time']:.4f}ms")
print(f"   Memory: {ft.get_memory_usage()} elements")

# Range-Optimized BIT
print("\n3. Range-Optimized BIT:")
robit = RangeOptimizedBIT.from_array(data.copy())
robit_results = benchmark_structure("RangeOptimizedBIT", robit, operations)
print(f"   Average: {robit_results['avg_time']:.4f}ms")
print(f"   Min: {robit_results['min_time']:.4f}ms")
print(f"   Max: {robit_results['max_time']:.4f}ms")
print(f"   Memory: {robit.get_memory_usage()} elements")

print("\n" + "="*60)
print("✓ All tests completed successfully!")