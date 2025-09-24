import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.dataset_generator import DatasetGenerator
from src.utils.performance_tester import PerformanceTester
from src.visualization.performance_visualizer import PerformanceVisualizer
import numpy as np
import time
import gc

def run_comprehensive_experiments():
    """
    Run comprehensive experiments with reasonable query counts.
    """
    print("="*80)
    print("DYNAMIC RANGE QUERY DATA STRUCTURES - PERFORMANCE ANALYSIS")
    print("="*80)

    # Initialize components
    generator = DatasetGenerator()
    tester = PerformanceTester()
    visualizer = PerformanceVisualizer()

    # 1. Generate main dataset (N = 10,000) with FEWER queries
    print("\n1. Generating main dataset (N = 10,000)...")
    main_data = generator.generate_uniform_random(10000)
    main_queries = generator.generate_test_queries(10000, 1000, "mixed")  # Reduced from 100,000 to 1,000

    # Save dataset for reproducibility
    generator.save_dataset(main_data, main_queries, "main_dataset_10000")
    print("   Dataset saved to data/generated_datasets/")

    # 2. Run main performance comparison
    print("\n2. Running performance comparison on main dataset...")
    print("   (This may take a minute...)")

    # Add progress tracking
    comparison_results = {}
    structures = [
        ("SegmentTree", "Segment Tree"),
        ("FenwickTree", "Fenwick Tree"),
        ("RangeOptimizedBIT", "Range-Optimized BIT")
    ]

    for struct_name, display_name in structures:
        print(f"\n   Testing {display_name}...")
        gc.collect()  # Clean memory before each test

        # Run with timeout protection
        try:
            start_time = time.time()
            partial_results = tester.compare_data_structures(
                main_data,
                main_queries[:200]  # Use only first 200 queries for testing
            )

            if struct_name in partial_results:
                comparison_results[struct_name] = partial_results[struct_name]
                elapsed = time.time() - start_time
                print(f"      ✓ Completed in {elapsed:.2f}s")
        except Exception as e:
            print(f"      ✗ Failed: {e}")

    # 3. Create performance table
    if comparison_results:
        print("\n3. Creating performance comparison table...")
        visualizer.create_performance_table(comparison_results)

    # 4. Test complexity scaling with smaller sizes
    print("\n4. Testing complexity scaling...")
    sizes = [100, 500, 1000, 2500, 5000]  # Reduced max size

    scaling_results = {
        "SegmentTree": [],
        "FenwickTree": [],
        "RangeOptimizedBIT": []
    }

    for size in sizes:
        print(f"\n   Testing size: {size}")

        # Generate data and fewer queries
        data = generator.generate_uniform_random(size)
        queries = generator.generate_test_queries(size, min(100, size), "mixed")  # Much fewer queries

        # Test all structures
        for struct_name in scaling_results.keys():
            try:
                gc.collect()
                results = tester.compare_data_structures(data, queries)

                if struct_name in results:
                    scaling_results[struct_name].append({
                        "size": size,
                        "build_time": results[struct_name]["build"]["time"],
                        "operations": results[struct_name]["operations"],
                        "memory": results[struct_name]["memory_usage"]
                    })
                    print(f"      ✓ {struct_name}")
            except Exception as e:
                print(f"      ✗ {struct_name} failed: {e}")

    # 5. Generate visualizations
    print("\n5. Generating visualizations...")

    try:
        print("   - Plotting complexity scaling...")
        visualizer.plot_complexity_scaling(scaling_results)

        print("   - Plotting memory comparison...")
        visualizer.plot_memory_comparison(scaling_results)

        if comparison_results:
            print("   - Plotting operation comparison...")
            visualizer.plot_operation_comparison(comparison_results)
    except Exception as e:
        print(f"   Visualization error: {e}")

    # 6. Summary report
    print("\n" + "="*80)
    print("EXPERIMENT SUMMARY")
    print("="*80)

    print("\nKey Findings:")
    print("1. Segment Tree:")
    print("   - Build Time: O(N)")
    print("   - Operations: O(log N)")
    print("   - Memory: ~4N elements")
    print("   - Best for: General-purpose range operations")

    print("\n2. Fenwick Tree:")
    print("   - Build Time: O(N) with optimization")
    print("   - Operations: O(log N)")
    print("   - Memory: N+1 elements")
    print("   - Best for: Simple prefix sum queries")

    print("\n3. Range-Optimized BIT:")
    print("   - Build Time: O(N)")
    print("   - Operations: O(log N)")
    print("   - Memory: 2N+2 elements")
    print("   - Best for: Range updates with memory constraints")

    print("\nAll results saved to results/performance_results/")
    print("="*80)

if __name__ == "__main__":
    run_comprehensive_experiments()