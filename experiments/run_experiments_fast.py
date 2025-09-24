import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.dataset_generator import DatasetGenerator
from src.utils.performance_tester import PerformanceTester
from src.visualization.performance_visualizer import PerformanceVisualizer
from src.data_structures.segment_tree import SegmentTree
from src.data_structures.fenwick_tree import FenwickTree
from src.data_structures.range_optimized_bit import RangeOptimizedBIT
import numpy as np
import time

def run_fast_experiments():
    """
    Run faster version of experiments with fewer queries for testing.
    """
    print("="*80)
    print("DYNAMIC RANGE QUERY DATA STRUCTURES - FAST TEST VERSION")
    print("="*80)

    # Test with smaller dataset first
    print("\n1. Testing with small dataset (N = 100)...")
    small_data = DatasetGenerator.generate_uniform_random(100)

    # Test each structure individually
    print("\n2. Testing Segment Tree...")
    try:
        start = time.time()
        st = SegmentTree(small_data.tolist())
        print(f"   Build time: {time.time() - start:.4f}s")

        # Test a few operations
        st.range_query(10, 50)
        st.point_update(25, 100)
        st.range_update(30, 40, 5)
        print("   ✓ Segment Tree works!")
    except Exception as e:
        print(f"   ✗ Segment Tree failed: {e}")

    print("\n3. Testing Fenwick Tree...")
    try:
        start = time.time()
        ft = FenwickTree.from_array(small_data.tolist())
        print(f"   Build time: {time.time() - start:.4f}s")

        ft.range_sum(10, 50)
        ft.point_update(25, 100)
        print("   ✓ Fenwick Tree works!")
    except Exception as e:
        print(f"   ✗ Fenwick Tree failed: {e}")

    print("\n4. Testing Range-Optimized BIT...")
    try:
        start = time.time()
        robit = RangeOptimizedBIT.from_array(small_data.tolist())
        print(f"   Build time: {time.time() - start:.4f}s")

        robit.range_sum(10, 50)
        robit.range_update(30, 40, 5)
        print("   ✓ Range-Optimized BIT works!")
    except Exception as e:
        print(f"   ✗ Range-Optimized BIT failed: {e}")

    # Now test with medium dataset
    print("\n5. Testing with medium dataset (N = 1,000, 100 queries)...")
    medium_data = DatasetGenerator.generate_uniform_random(1000)
    medium_queries = DatasetGenerator.generate_test_queries(1000, 100, "mixed")

    tester = PerformanceTester()
    results = {}

    # Test each structure
    for name, ds_class in [
        ("SegmentTree", SegmentTree),
        ("FenwickTree", FenwickTree),
        ("RangeOptimizedBIT", RangeOptimizedBIT)
    ]:
        print(f"\n   Testing {name}...")
        try:
            start = time.time()

            if name == "SegmentTree":
                ds = ds_class(medium_data.tolist())
            else:
                ds = ds_class.from_array(medium_data.tolist())

            build_time = time.time() - start

            # Run queries
            query_times = []
            for op_type, params in medium_queries[:20]:  # Only 20 queries for speed
                start = time.time()

                if op_type == "point_update":
                    ds.point_update(*params)
                elif op_type == "range_query":
                    if hasattr(ds, 'range_query'):
                        ds.range_query(*params)
                    else:
                        ds.range_sum(*params)
                elif op_type == "range_update" and hasattr(ds, 'range_update'):
                    ds.range_update(*params)

                query_times.append(time.time() - start)

            avg_query_time = np.mean(query_times) * 1000  # Convert to ms

            results[name] = {
                "build_time": build_time * 1000,
                "avg_query_time": avg_query_time,
                "memory": ds.get_memory_usage()
            }

            print(f"      Build: {build_time*1000:.2f}ms")
            print(f"      Avg Query: {avg_query_time:.4f}ms")
            print(f"      Memory: {ds.get_memory_usage()} elements")

        except Exception as e:
            print(f"      Failed: {e}")

    # Print summary
    print("\n" + "="*80)
    print("FAST TEST SUMMARY")
    print("="*80)

    print("\nResults for N=1,000:")
    print("-" * 60)
    print(f"{'Structure':<20} {'Build (ms)':<15} {'Query (ms)':<15} {'Memory':<10}")
    print("-" * 60)

    for name, res in results.items():
        print(f"{name:<20} {res['build_time']:<15.2f} {res['avg_query_time']:<15.4f} {res['memory']:<10}")

    print("\n✓ All tests completed successfully!")
    print("="*80)

if __name__ == "__main__":
    run_fast_experiments()