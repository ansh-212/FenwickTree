import unittest
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_structures.segment_tree import SegmentTree
from src.data_structures.fenwick_tree import FenwickTree
from src.data_structures.range_optimized_bit import RangeOptimizedBIT
import numpy as np

class TestDataStructures(unittest.TestCase):
    """
    Unit tests for all three data structures.
    """

    def setUp(self):
        """Set up test data."""
        self.test_array = [1, 3, 5, 7, 9, 11]
        self.n = len(self.test_array)

    def test_segment_tree_sum(self):
        """Test Segment Tree with sum operation."""
        st = SegmentTree(self.test_array)

        # Test range queries
        self.assertEqual(st.range_query(0, 2), 9)  # 1+3+5
        self.assertEqual(st.range_query(2, 4), 21)  # 5+7+9
        self.assertEqual(st.range_query(0, 5), 36)  # Sum of all

        # Test point update
        st.point_update(2, 10)
        self.assertEqual(st.range_query(0, 2), 14)  # 1+3+10

        # Test range update
        st.range_update(1, 3, 2)
        self.assertEqual(st.range_query(1, 3), 24)  # (3+2)+(10+2)+(7+2)

    def test_fenwick_tree(self):
        """Test Fenwick Tree operations."""
        ft = FenwickTree.from_array(self.test_array)

        # Test prefix sum
        self.assertEqual(ft.prefix_sum(2), 9)  # 1+3+5
        self.assertEqual(ft.prefix_sum(5), 36)  # Sum of all

        # Test range sum
        self.assertEqual(ft.range_sum(1, 3), 15)  # 3+5+7
        self.assertEqual(ft.range_sum(0, 5), 36)  # Sum of all

        # Test point update
        ft.point_update(2, 10)
        self.assertEqual(ft.range_sum(0, 2), 14)  # 1+3+10

    def test_range_optimized_bit(self):
        """Test Range-Optimized BIT operations."""
        robit = RangeOptimizedBIT.from_array(self.test_array)

        # Test range sum
        self.assertAlmostEqual(robit.range_sum(0, 2), 9)  # 1+3+5
        self.assertAlmostEqual(robit.range_sum(2, 4), 21)  # 5+7+9

        # Test range update
        robit.range_update(1, 3, 2)
        self.assertAlmostEqual(robit.range_sum(1, 3), 21)  # (3+2)+(5+2)+(7+2)

        # Test point update
        robit.point_update(0, 10)
        self.assertAlmostEqual(robit.range_sum(0, 0), 10)

    def test_consistency_across_structures(self):
        """Test that all structures give consistent results."""
        test_data = list(np.random.randint(1, 100, 50))

        st = SegmentTree(test_data)
        ft = FenwickTree.from_array(test_data)
        robit = RangeOptimizedBIT.from_array(test_data)

        # Test multiple random queries
        for _ in range(20):
            l = np.random.randint(0, 25)
            r = np.random.randint(l, 50)

            st_result = st.range_query(l, r)
            ft_result = ft.range_sum(l, r)
            robit_result = robit.range_sum(l, r)

            self.assertAlmostEqual(st_result, ft_result, places=5)
            self.assertAlmostEqual(ft_result, robit_result, places=5)

    def test_edge_cases(self):
        """Test edge cases."""
        # Single element
        single = [42]
        st = SegmentTree(single)
        ft = FenwickTree.from_array(single)
        robit = RangeOptimizedBIT.from_array(single)

        self.assertEqual(st.range_query(0, 0), 42)
        self.assertEqual(ft.range_sum(0, 0), 42)
        self.assertAlmostEqual(robit.range_sum(0, 0), 42)

        # Empty range handling
        empty_st = SegmentTree([])
        self.assertEqual(empty_st.n, 0)

if __name__ == '__main__':
    unittest.main()