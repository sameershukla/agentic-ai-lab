"""
Chapter 36: the dollar cost of one model call, and of a whole agent run.

call_cost(usage) prices one response from its usage block; run_cost(usages) sums
every model call in a run (agent steps, retries, graders, reflection). Prices are
Sonnet 5.5 list prices at the time of writing; check the pricing page before
relying on them.

Run: python production/cost.py   (prints the chapter's worked examples; no API key)
"""

from types import SimpleNamespace

PRICES = {"input": 2.00, "output": 10.00,              # $ per million tokens,
          "cache_read": 0.10, "cache_write": 2.50}    # Sonnet 5.5, 5-minute cache


def call_cost(usage) -> float:
    """Dollar cost of one model response, from its usage block."""
    return (usage.input_tokens * PRICES["input"]
            + usage.output_tokens * PRICES["output"]
            + (usage.cache_read_input_tokens or 0) * PRICES["cache_read"]
            + (usage.cache_creation_input_tokens or 0) * PRICES["cache_write"]) / 1_000_000


def run_cost(usages) -> float:
    """Dollar cost of one agent run: the sum over every model call it made,
    including retries, graders and reflection steps."""
    return sum(call_cost(u) for u in usages)


if __name__ == "__main__":
    def usage(i, o):
        return SimpleNamespace(input_tokens=i, output_tokens=o,
                               cache_read_input_tokens=None, cache_creation_input_tokens=None)

    # Chapter 36's trace: three model calls, 2,100 input and 747 output tokens in all.
    trace = [usage(352, 60), usage(475, 70), usage(1273, 617)]
    print(f"Chapter 36 run cost: ${run_cost(trace):.4f}")          # about $0.012
    # Chapter 38's larger example run: 6,717 input and 847 output tokens.
    big = call_cost(usage(6717, 847))
    print(f"Chapter 38 run cost: ${big:.4f}")                     # about $0.022
    print(f"at 500 runs/day: ${big * 500:.2f}/day")               # about $11/day
