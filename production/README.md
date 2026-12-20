# production: Part 6 in code (Chapters 36 to 38)

Small, importable building blocks from the production chapters.

**Run any file from the repository root:** `python production/<file>.py`

| File | Chapter | What it shows | Needs |
|---|---|---|---|
| `cost.py` | 36, 38 | `call_cost(usage)`: dollars per response, including cache reads and writes; `run_cost(usages)`: the sum over every model call in a run | nothing |
| `trajectory.py` | 37 | `check_trajectory`: were the expected tools called, in order, within budget, without repeats? | nothing |

## Expected output

- **`cost.py`** prints `Chapter 36 run cost: $0.0117` (the trace's three calls, about $0.012), then `Chapter 38 run cost: $0.0219` and `at 500 runs/day: $10.95/day` (about $0.022 and $11 a day).
- **`trajectory.py`** prints `{'tool_calls': ['get_glue_job_status', 'search_runbook'], 'expected_order': True, 'within_budget': True, 'repeated_calls': 0}`.

Prices in `cost.py` are Sonnet 5.5 list prices at the time of writing. Check the current pricing page before you use them for budgets.
