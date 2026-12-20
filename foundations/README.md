# foundations: Part 1 in code (Chapters 2, 3 and 6)

Part 1 is mostly concepts. These three short scripts let you check the chapters' numbers yourself.

**Run any file from the repository root:** `python foundations/<file>.py`

| File | Chapter | What it shows | Needs |
|---|---|---|---|
| `01_count_tokens.py` | 2 | Token counts for plain English vs JSON, using `messages.count_tokens` | `ANTHROPIC_API_KEY` (counting is free) |
| `02_embedding_similarity.py` | 3 | Cosine similarity: related sentences score about 0.51, unrelated about 0.00 | first run downloads all-MiniLM-L6-v2 |
| `03_attention_numpy.py` | 6 | The Java attention example: scores, softmax weights, weighted sum | nothing |

## Expected output

- **`01_count_tokens.py`** prints two counts. The JSON line costs more tokens per character than the English line. Exact numbers depend on the model's tokenizer.
- **`02_embedding_similarity.py`** prints about `0.51` and about `0.00`. Small differences come from library versions.
- **`03_attention_numpy.py`** prints `[0.8505... 0.0495... 0.3505...]`, which matches the chapter's `[0.85, 0.05, 0.35]` after rounding.
