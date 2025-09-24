import time
import tracemalloc
from typing import List, Dict, Any, Callable, Tuple
import numpy as np
from dataclasses import dataclass
import gc

@dataclass
class PerformanceMetrics:
    """Store performance metrics for a single test."""
    operation: str
    time_taken: float
    memory_used: float
    array_size: int
    data_structure: str

class PerformanceTester:
    """
    Comprehensive performance testing framework for range query data structures.
    """

    def __init__(self):
        self.results = []

    def measure_operation(self, func: Callable, *args, **kwargs) -> Tuple[Any, float, float]:
        """
        Measure time and memory for a single operation.

        Returns:
            Tuple of (result, time_taken, memory_used)
        """
        gc.collect()  # Clean up before measurement

        # Measure memory
        tracemalloc.start()

        # Measure time
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        end_time = time.perf_counter()

        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        time_taken = (end_time - start_time) * 1000  # Convert to milliseconds
        memory_used = peak / 1024 / 1024  # Convert to MB

        return result, time_taken, memory_used

    def benchmark_build(self, data_structure_class, data: np.ndarray, name: str) -> Dict[str, float]:
        """Benchmark the construction/build time of a data structure."""

        if name == "SegmentTree":
            _, build_time, memory = self.measure_operation(
                data_structure_class, data.tolist()
            )
        elif name == "FenwickTree" or name == "RangeOptimizedBIT":
            _, build_time, memory = self.measure_operation(
                data_structure_class.from_array, data.tolist()
            )
        else:
            raise ValueError(f"Unknown data structure: {name}")

        self.results.append(PerformanceMetrics(
            operation="build",
            time_taken=build_time,
            memory_used=memory,
            array_size=len(data),
            data_structure=name
        ))

        return {"time": build_time, "memory": memory}

    def benchmark_operations(self, data_structure, queries: List[Tuple],
                             name: str, array_size: int) -> Dict[str, Dict[str, float]]:
        """
        Benchmark a series of operations on a data structure.

        Returns:
            Dictionary with average times for each operation type
        """
        operation_times = {
            "point_update": [],
            "range_query": [],
            "range_update": []
        }

        for op_type, params in queries:
            if op_type == "point_update":
                _, time_taken, _ = self.measure_operation(
                    data_structure.point_update, *params
                )
                operation_times["point_update"].append(time_taken)

            elif op_type == "range_query":
                if name == "FenwickTree":
                    _, time_taken, _ = self.measure_operation(
                        data_structure.range_sum, *params
                    )
                else:
                    _, time_taken, _ = self.measure_operation(
                        data_structure.range_query if hasattr(data_structure, 'range_query') else data_structure.range_sum,
                        *params
                    )
                operation_times["range_query"].append(time_taken)

            elif op_type == "range_update":
                if hasattr(data_structure, 'range_update'):
                    _, time_taken, _ = self.measure_operation(
                        data_structure.range_update, *params
                    )
                    operation_times["range_update"].append(time_taken)

        # Calculate averages
        results = {}
        for op_type, times in operation_times.items():
            if times:
                avg_time = np.mean(times)
                results[op_type] = {
                    "avg_time": avg_time,
                    "std_time": np.std(times),
                    "min_time": np.min(times),
                    "max_time": np.max(times)
                }

                self.results.append(PerformanceMetrics(
                    operation=op_type,
                    time_taken=avg_time,
                    memory_used=0,  # Not measured for individual operations
                    array_size=array_size,
                    data_structure=name
                ))

        return results

    def compare_data_structures(self, data: np.ndarray, queries: List[Tuple]) -> Dict[str, Any]:
        """
        Compare performance of all three data structures.
        """
        from ..data_structures.segment_tree import SegmentTree
        from ..data_structures.fenwick_tree import FenwickTree
        from ..data_structures.range_optimized_bit import RangeOptimizedBIT

        comparison_results = {}

        # Test Segment Tree
        print("Testing Segment Tree...")
        st_build = self.benchmark_build(SegmentTree, data, "SegmentTree")
        st = SegmentTree(data.tolist())
        st_ops = self.benchmark_operations(st, queries, "SegmentTree", len(data))
        comparison_results["SegmentTree"] = {
            "build": st_build,
            "operations": st_ops,
            "memory_usage": st.get_memory_usage()
        }

        # Test Fenwick Tree
        print("Testing Fenwick Tree...")
        ft_build = self.benchmark_build(FenwickTree, data, "FenwickTree")
        ft = FenwickTree.from_array(data.tolist())
        ft_ops = self.benchmark_operations(ft, queries, "FenwickTree", len(data))
        comparison_results["FenwickTree"] = {
            "build": ft_build,
            "operations": ft_ops,
            "memory_usage": ft.get_memory_usage()
        }

        # Test Range-Optimized BIT
        print("Testing Range-Optimized BIT...")
        robit_build = self.benchmark_build(RangeOptimizedBIT, data, "RangeOptimizedBIT")
        robit = RangeOptimizedBIT.from_array(data.tolist())
        robit_ops = self.benchmark_operations(robit, queries, "RangeOptimizedBIT", len(data))
        comparison_results["RangeOptimizedBIT"] = {
            "build": robit_build,
            "operations": robit_ops,
            "memory_usage": robit.get_memory_usage()
        }

        return comparison_results

    # Add this method to the PerformanceTester class:

    def test_single_structure(self, data_structure, name: str, queries: List[Tuple], array_size: int):
        """Test a single data structure without comparison."""
        results = self.benchmark_operations(data_structure, queries, name, array_size)
        return {
            name: {
                "operations": results,
                "memory_usage": data_structure.get_memory_usage()
            }
        }

    def test_complexity_scaling(self, sizes: List[int], num_queries: int = 1000) -> Dict[str, List[Dict]]:
        """
        Test how performance scales with array size to verify O(log N) complexity.
        """
        from ..utils.dataset_generator import DatasetGenerator

        scaling_results = {
            "SegmentTree": [],
            "FenwickTree": [],
            "RangeOptimizedBIT": []
        }

        for size in sizes:
            print(f"\nTesting size: {size}")

            # Generate data and queries
            data = DatasetGenerator.generate_uniform_random(size)
            queries = DatasetGenerator.generate_test_queries(size, num_queries, "mixed")

            # Test all structures
            results = self.compare_data_structures(data, queries)

            for ds_name in scaling_results.keys():
                if ds_name in results:
                    scaling_results[ds_name].append({
                        "size": size,
                        "build_time": results[ds_name]["build"]["time"],
                        "operations": results[ds_name]["operations"],
                        "memory": results[ds_name]["memory_usage"]
                    })

        return scaling_results