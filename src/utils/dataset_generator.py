import numpy as np
import pandas as pd
from typing import List, Tuple, Optional
import json
import os

class DatasetGenerator:
    """
    Generate various types of datasets for testing range query data structures.
    """

    @staticmethod
    def generate_uniform_random(size: int, min_val: float = 0, max_val: float = 1000) -> np.ndarray:
        """Generate uniformly distributed random dataset."""
        np.random.seed(42)  # For reproducibility
        return np.random.uniform(min_val, max_val, size)

    @staticmethod
    def generate_normal_distribution(size: int, mean: float = 500, std: float = 100) -> np.ndarray:
        """Generate normally distributed dataset."""
        np.random.seed(42)
        return np.random.normal(mean, std, size)

    @staticmethod
    def generate_skewed_distribution(size: int, skewness: float = 5) -> np.ndarray:
        """Generate skewed distribution using gamma distribution."""
        np.random.seed(42)
        return np.random.gamma(skewness, 2, size) * 100

    @staticmethod
    def generate_time_series(size: int, trend: float = 0.1, seasonality: bool = True) -> np.ndarray:
        """Generate synthetic time series data."""
        np.random.seed(42)
        t = np.arange(size)

        # Trend component
        trend_component = trend * t

        # Seasonal component
        if seasonality:
            seasonal_component = 10 * np.sin(2 * np.pi * t / 50) + 5 * np.cos(2 * np.pi * t / 100)
        else:
            seasonal_component = 0

        # Random noise
        noise = np.random.normal(0, 5, size)

        return 100 + trend_component + seasonal_component + noise

    @staticmethod
    def generate_sparse_data(size: int, sparsity: float = 0.9) -> np.ndarray:
        """Generate sparse dataset with many zeros."""
        np.random.seed(42)
        data = np.random.uniform(0, 1000, size)
        mask = np.random.random(size) < sparsity
        data[mask] = 0
        return data

    @staticmethod
    def generate_test_queries(array_size: int, num_queries: int,
                              query_type: str = "mixed") -> List[Tuple]:
        """
        Generate test queries for benchmarking.

        Args:
            array_size: Size of the array
            num_queries: Number of queries to generate
            query_type: Type of queries ("point_update", "range_query", "range_update", "mixed")

        Returns:
            List of tuples (operation_type, parameters)
        """
        np.random.seed(42)
        queries = []

        for _ in range(num_queries):
            if query_type == "point_update":
                idx = np.random.randint(0, array_size)
                value = np.random.uniform(0, 1000)
                queries.append(("point_update", (idx, value)))

            elif query_type == "range_query":
                l = np.random.randint(0, array_size)
                r = np.random.randint(l, min(l + array_size // 10, array_size))
                queries.append(("range_query", (l, r)))

            elif query_type == "range_update":
                l = np.random.randint(0, array_size)
                r = np.random.randint(l, min(l + array_size // 10, array_size))
                value = np.random.uniform(-100, 100)
                queries.append(("range_update", (l, r, value)))

            elif query_type == "mixed":
                op = np.random.choice(["point_update", "range_query", "range_update"], p=[0.3, 0.4, 0.3])
                if op == "point_update":
                    idx = np.random.randint(0, array_size)
                    value = np.random.uniform(0, 1000)
                    queries.append(("point_update", (idx, value)))
                elif op == "range_query":
                    l = np.random.randint(0, array_size)
                    r = np.random.randint(l, min(l + array_size // 10, array_size))
                    queries.append(("range_query", (l, r)))
                else:  # range_update
                    l = np.random.randint(0, array_size)
                    r = np.random.randint(l, min(l + array_size // 10, array_size))
                    value = np.random.uniform(-100, 100)
                    queries.append(("range_update", (l, r, value)))

        return queries

    @staticmethod
    def save_dataset(data: np.ndarray, queries: List[Tuple], filename: str, directory: str = "data/generated_datasets"):
        """Save dataset and queries to files."""
        os.makedirs(directory, exist_ok=True)

        # Save data as CSV
        pd.DataFrame(data, columns=["value"]).to_csv(
            os.path.join(directory, f"{filename}_data.csv"), index=False
        )

        # Save queries as JSON
        queries_serializable = []
        for op, params in queries:
            queries_serializable.append({
                "operation": op,
                "parameters": params
            })

        with open(os.path.join(directory, f"{filename}_queries.json"), "w") as f:
            json.dump(queries_serializable, f, indent=2)

    @staticmethod
    def load_dataset(filename: str, directory: str = "data/generated_datasets") -> Tuple[np.ndarray, List[Tuple]]:
        """Load dataset and queries from files."""
        # Load data
        data = pd.read_csv(os.path.join(directory, f"{filename}_data.csv"))["value"].values

        # Load queries
        with open(os.path.join(directory, f"{filename}_queries.json"), "r") as f:
            queries_data = json.load(f)

        queries = []
        for q in queries_data:
            queries.append((q["operation"], tuple(q["parameters"])))

        return data, queries