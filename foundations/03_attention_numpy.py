"""
Chapter 6: self-attention by hand, in NumPy.

Reproduces the chapter's worked example for the token "Java" attending to
"learning" and "backend". No API key, no downloads.

Run: python foundations/03_attention_numpy.py
"""

import numpy as np

java     = np.array([0.6, 0.6, 0.2])
learning = np.array([0.8, 0.1, 0.3])
backend  = np.array([0.9, 0.0, 0.4])
others   = np.stack([learning, backend])

scores  = others @ java                            # [0.60, 0.62]
weights = np.exp(scores - scores.max())            # stable softmax: subtract the max first
weights = weights / weights.sum()                  # [0.495, 0.505]
print(weights @ others)                            # ≈ [0.8505, 0.0495, 0.3505]
