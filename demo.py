"""
Demo script showing how to use the three data structures.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_structures.segment_tree import SegmentTree
from src.data_structures.fenwick_tree import FenwickTree
from src.data_structures.range_optimized_bit import RangeOptimizedBIT

def main():
    print("="*60)
    print("DYNAMIC RANGE QUERY DATA STRUCTURES - DEMO")
    print("="*60)

    # Create data structures
    data = [1, 3, 5, 7, 9, 11]
    print(f"\nInitial array: {data}")

    st = SegmentTree(data)
    ft = FenwickTree.from_array(data)
    robit = RangeOptimizedBIT.from_array(data)

    print("\nData structures created successfully!")

    # Perform range sum queries
    print("\n" + "-"*40)
    print("RANGE SUM QUERIES [1, 4]")
    print("-"*40)

    st_result = st.range_query(1, 4)
    ft_result = ft.range_sum(1, 4)
    robit_result = robit.range_sum(1, 4)

    print(f"Segment Tree result: {st_result}")
    print(f"Fenwick Tree result: {ft_result}")
    print(f"Range-Optimized BIT result: {robit_result}")
    print(f"Expected: {sum(data[1:5])} (3+5+7+9)")

    # Perform range updates
    print("\n" + "-"*40)
    print("RANGE UPDATE: Add 5 to indices [2, 4]")
    print("-"*40)

    st.range_update(2, 4, 5)
    robit.range_update(2, 4, 5)
    # Note: Standard Fenwick Tree doesn't support efficient range updates

    print("After range update:")
    print(f"Segment Tree query [2, 4]: {st.range_query(2, 4)}")
    print(f"Range-Optimized BIT query [2, 4]: {robit.range_sum(2, 4)}")
    print(f"Expected: {(5+5)+(7+5)+(9+5)} (10+12+14)")

    # More examples
    print("\n" + "-"*40)
    print("ADDITIONAL OPERATIONS")
    print("-"*40)

    # Point update
    print("\nPoint Update: Set index 0 to 10")
    st.point_update(0, 10)
    ft.point_update(0, 10)
    robit.point_update(0, 10)

    print(f"Query [0, 0] after update:")
    print(f"  Segment Tree: {st.range_query(0, 0)}")
    print(f"  Fenwick Tree: {ft.range_sum(0, 0)}")
    print(f"  Range-Optimized BIT: {robit.range_sum(0, 0)}")

    # Full array sum
    print(f"\nFull array sum [0, 5]:")
    print(f"  Segment Tree: {st.range_query(0, 5)}")
    print(f"  Fenwick Tree: {ft.range_sum(0, 5)}")
    print(f"  Range-Optimized BIT: {robit.range_sum(0, 5)}")

    # Memory usage comparison
    print("\n" + "-"*40)
    print("MEMORY USAGE COMPARISON")
    print("-"*40)
    print(f"Segment Tree: {st.get_memory_usage()} elements")
    print(f"Fenwick Tree: {ft.get_memory_usage()} elements")
    print(f"Range-Optimized BIT: {robit.get_memory_usage()} elements")

    print("\n" + "="*60)
    print("Demo completed successfully!")
    print("="*60)

if __name__ == "__main__":
    main()