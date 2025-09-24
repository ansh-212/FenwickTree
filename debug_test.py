import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_structures.segment_tree import SegmentTree
import time

print("Testing Segment Tree with small dataset...")

# Start with tiny dataset
data = [1, 3, 5, 7, 9]
print(f"Data: {data}")

try:
    print("Building tree...")
    start = time.time()
    st = SegmentTree(data)
    print(f"Build time: {time.time() - start:.4f}s")

    print("Testing range query...")
    start = time.time()
    result = st.range_query(1, 3)
    print(f"Query result: {result}, Time: {time.time() - start:.4f}s")

    print("Testing point update...")
    start = time.time()
    st.point_update(2, 10)
    print(f"Update time: {time.time() - start:.4f}s")

    print("Testing range update...")
    start = time.time()
    st.range_update(1, 3, 5)
    print(f"Range update time: {time.time() - start:.4f}s")

    print("\nAll basic operations work!")

except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()