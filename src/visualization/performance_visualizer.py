import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Dict, List, Any
import os

class PerformanceVisualizer:
    """
    Create comprehensive visualizations for performance analysis.
    """

    def __init__(self, output_dir: str = "results/performance_results"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 8)
        plt.rcParams['font.size'] = 12

    def plot_complexity_scaling(self, scaling_results: Dict[str, List[Dict]]):
        """
        Plot how operation times scale with array size to verify O(log N) complexity.
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # Extract data
        for ds_name, results in scaling_results.items():
            sizes = [r["size"] for r in results]
            build_times = [r["build_time"] for r in results]

            # Operation times (if available)
            point_update_times = []
            range_query_times = []
            range_update_times = []

            for r in results:
                if "point_update" in r["operations"]:
                    point_update_times.append(r["operations"]["point_update"]["avg_time"])
                if "range_query" in r["operations"]:
                    range_query_times.append(r["operations"]["range_query"]["avg_time"])
                if "range_update" in r["operations"]:
                    range_update_times.append(r["operations"]["range_update"]["avg_time"])

            # Plot build time
            axes[0, 0].plot(sizes, build_times, marker='o', label=ds_name, linewidth=2)

            # Plot point update time
            if point_update_times:
                axes[0, 1].plot(sizes, point_update_times, marker='s', label=ds_name, linewidth=2)

            # Plot range query time
            if range_query_times:
                axes[1, 0].plot(sizes, range_query_times, marker='^', label=ds_name, linewidth=2)

            # Plot range update time
            if range_update_times:
                axes[1, 1].plot(sizes, range_update_times, marker='d', label=ds_name, linewidth=2)

        # Add theoretical O(log N) reference line
        sizes_arr = np.array(sorted(set(sum([list(r.keys()) for r in scaling_results.values()], []))))
        log_n = np.log2(sizes_arr)
        log_n_normalized = log_n * (0.01)  # Scale for visibility

        for ax in axes.flat[1:]:  # Skip build time
            ax.plot(sizes_arr, log_n_normalized, 'k--', alpha=0.5, label='O(log N) reference')

        # Configure axes
        axes[0, 0].set_title('Build Time Complexity', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Array Size (N)')
        axes[0, 0].set_ylabel('Time (ms)')
        axes[0, 0].set_xscale('log')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].set_title('Point Update Time Complexity', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Array Size (N)')
        axes[0, 1].set_ylabel('Time (ms)')
        axes[0, 1].set_xscale('log')
        axes[0, 1].set_yscale('log')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        axes[1, 0].set_title('Range Query Time Complexity', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Array Size (N)')
        axes[1, 0].set_ylabel('Time (ms)')
        axes[1, 0].set_xscale('log')
        axes[1, 0].set_yscale('log')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        axes[1, 1].set_title('Range Update Time Complexity', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Array Size (N)')
        axes[1, 1].set_ylabel('Time (ms)')
        axes[1, 1].set_xscale('log')
        axes[1, 1].set_yscale('log')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

        plt.suptitle('Time Complexity Analysis: O(log N) Verification', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'complexity_scaling.png'), dpi=300, bbox_inches='tight')
        plt.show()

    def plot_memory_comparison(self, scaling_results: Dict[str, List[Dict]]):
        """
        Create bar chart comparing memory usage across data structures.
        """
        fig, ax = plt.subplots(figsize=(12, 8))

        # Prepare data for the largest size
        max_size_data = {}
        for ds_name, results in scaling_results.items():
            if results:
                largest = max(results, key=lambda x: x["size"])
                max_size_data[ds_name] = {
                    "size": largest["size"],
                    "memory": largest["memory"]
                }

        # Create bar chart
        names = list(max_size_data.keys())
        memories = [max_size_data[name]["memory"] for name in names]
        colors = ['#2E86AB', '#A23B72', '#F18F01']

        bars = ax.bar(names, memories, color=colors, edgecolor='black', linewidth=2)

        # Add value labels on bars
        for bar, mem in zip(bars, memories):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{mem:,.0f}\nelements',
                    ha='center', va='bottom', fontweight='bold')

        # Add theoretical values as reference lines
        n = max_size_data[names[0]]["size"] if max_size_data else 10000
        ax.axhline(y=4*n, color='red', linestyle='--', alpha=0.5, label=f'4N = {4*n:,}')
        ax.axhline(y=2*n, color='orange', linestyle='--', alpha=0.5, label=f'2N = {2*n:,}')
        ax.axhline(y=n, color='green', linestyle='--', alpha=0.5, label=f'N = {n:,}')

        ax.set_ylabel('Memory Usage (Array Elements)', fontsize=12)
        ax.set_title(f'Memory Footprint Comparison (N = {n:,})', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'memory_comparison.png'), dpi=300, bbox_inches='tight')
        plt.show()

    def plot_operation_comparison(self, comparison_results: Dict[str, Any]):
        """
        Create detailed comparison of operation times.
        """
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        operations = ["point_update", "range_query", "range_update"]
        operation_names = ["Point Update", "Range Query", "Range Update"]

        for idx, (op, op_name) in enumerate(zip(operations, operation_names)):
            data_for_plot = []

            for ds_name, results in comparison_results.items():
                if "operations" in results and op in results["operations"]:
                    op_data = results["operations"][op]
                    data_for_plot.append({
                        "Data Structure": ds_name,
                        "Average Time (ms)": op_data["avg_time"],
                        "Std Dev": op_data["std_time"]
                    })

            if data_for_plot:
                df = pd.DataFrame(data_for_plot)

                # Create bar plot with error bars
                x = np.arange(len(df))
                colors = ['#2E86AB', '#A23B72', '#F18F01'][:len(df)]

                bars = axes[idx].bar(x, df["Average Time (ms)"],
                                     yerr=df["Std Dev"],
                                     capsize=5,
                                     color=colors,
                                     edgecolor='black',
                                     linewidth=2)

                # Add value labels
                for bar, val in zip(bars, df["Average Time (ms)"]):
                    height = bar.get_height()
                    axes[idx].text(bar.get_x() + bar.get_width()/2., height,
                                   f'{val:.4f}',
                                   ha='center', va='bottom',
                                   fontweight='bold')

                axes[idx].set_xticks(x)
                axes[idx].set_xticklabels(df["Data Structure"], rotation=45, ha='right')
                axes[idx].set_ylabel('Time (ms)')
                axes[idx].set_title(f'{op_name} Performance', fontweight='bold')
                axes[idx].grid(True, alpha=0.3, axis='y')

        plt.suptitle('Operation Performance Comparison (N = 10,000)', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'operation_comparison.png'), dpi=300, bbox_inches='tight')
        plt.show()

    def create_performance_table(self, comparison_results: Dict[str, Any], filename: str = "performance_table.csv"):
        """
        Create a detailed performance comparison table.
        """
        rows = []

        for ds_name, results in comparison_results.items():
            row = {
                "Data Structure": ds_name,
                "Build Time (ms)": results["build"]["time"],
                "Memory Usage (elements)": results["memory_usage"]
            }

            # Add operation times
            for op in ["point_update", "range_query", "range_update"]:
                if "operations" in results and op in results["operations"]:
                    row[f"{op}_avg_time"] = results["operations"][op]["avg_time"]
                else:
                    row[f"{op}_avg_time"] = "N/A"

            rows.append(row)

        df = pd.DataFrame(rows)

        # Save to CSV
        output_path = os.path.join(self.output_dir, filename)
        df.to_csv(output_path, index=False)

        # Display formatted table
        print("\n" + "="*80)
        print("PERFORMANCE COMPARISON TABLE (N = 10,000)")
        print("="*80)
        print(df.to_string(index=False))
        print("="*80)

        return df