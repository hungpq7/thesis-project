import numpy as np
from buyrank.model.metrics import recall_at_k

def test_recall():
    assert recall_at_k([1, 0, 1, 0], [0.8, 0.1, 0.9, 0.2], .5) == 1
    assert recall_at_k([0, 0], [1, 2], .5) == 0
