"""
Offline tests for the Part 1 and Part 6 building blocks: the numbers printed in
the book and the trajectory checker.
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from langchain_core.messages import AIMessage, HumanMessage

ROOT = Path(__file__).resolve().parent.parent


def load(rel: str):
    spec = importlib.util.spec_from_file_location(Path(rel).stem, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cost = load("production/cost.py")
trajectory = load("production/trajectory.py")


def test_attention_matches_chapter_6():
    java, learning, backend = np.array([0.6, 0.6, 0.2]), np.array([0.8, 0.1, 0.3]), np.array([0.9, 0.0, 0.4])
    others = np.stack([learning, backend])
    weights = np.exp(others @ java) / np.exp(others @ java).sum()
    assert np.allclose(weights, [0.495, 0.505], atol=0.001)
    assert np.allclose(weights @ others, [0.85, 0.05, 0.35], atol=0.001)


def _usage(i, o, cr=None, cw=None):
    return SimpleNamespace(input_tokens=i, output_tokens=o,
                           cache_read_input_tokens=cr, cache_creation_input_tokens=cw)


def test_call_cost_matches_chapter_38_example():
    assert round(cost.call_cost(_usage(6717, 847)), 4) == 0.0219


def test_call_cost_counts_cache_tokens():
    assert cost.call_cost(_usage(0, 0, 1_000_000, 1_000_000)) == 0.10 + 2.50


def test_run_cost_sums_every_call_in_the_chapter_36_trace():
    trace = [_usage(352, 60), _usage(475, 70), _usage(1273, 617)]
    assert sum(u.input_tokens + u.output_tokens for u in trace) == 2847
    assert round(cost.run_cost(trace), 4) == 0.0117


def _call(name, i):
    return AIMessage(content="", tool_calls=[{"name": name, "args": {}, "id": f"t{i}"}])


def test_trajectory_in_order_with_gaps():
    msgs = [HumanMessage(content="q"), _call("get_glue_job_status", 1), _call("other", 2), _call("search_runbook", 3)]
    r = trajectory.check_trajectory(msgs, ["get_glue_job_status", "search_runbook"])
    assert r["expected_order"] and r["within_budget"] and r["repeated_calls"] == 0


def test_trajectory_wrong_order_and_repeats():
    msgs = [_call("search_runbook", 1), _call("get_glue_job_status", 2), _call("get_glue_job_status", 3)]
    r = trajectory.check_trajectory(msgs, ["get_glue_job_status", "search_runbook"], max_tool_calls=2)
    assert not r["expected_order"]
    assert not r["within_budget"]
    assert r["repeated_calls"] == 1
