import numpy as np
import pandas as pd

from pageguard.eval.cascade import top_k


def test_top_k_per_page():
    blocks = pd.DataFrame({"variant_id": ["a", "a", "a", "b", "b"]}, index=[10, 11, 12, 13, 14])
    pre = np.array([0.1, 0.9, 0.5, 0.2, 0.3])
    assert top_k(blocks, pre, 1).tolist() == [False, True, False, False, True]
    assert top_k(blocks, pre, 2).tolist() == [False, True, True, True, True]
