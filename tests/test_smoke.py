"""
Smoke tests: run every demo that needs no API key and no model download,
and assert it exits cleanly. Catches syntax errors, bad imports, and
broken sample data before a reader does.
"""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

# Pure-Python demos — fast, deterministic, no network.
OFFLINE_SCRIPTS = [
    "agentic_ai/01_minimal_langgraph_chatbot.py",
    "agentic_ai/02_two_node_workflow.py",
    "agentic_ai/03_conditional_routing.py",
    "rag/chunking/01_chunking_demo.py",
    "rag/chunking/02_recursive_char_text_splitter_demo.py",
    "rag/chunking/03_chunk_with_metadata.py",
    "advance-rag/hybrid_search/02_rrf_demo.py",
    "advance-rag/query_transformation/00_query_transformation_overview.py",
    "advance-rag/query_transformation/01_query_expansion_demo.py",
    "advance-rag/ragas/01_ragas_demo.py",
    "foundations/03_attention_numpy.py",
    "production/cost.py",
    "production/trajectory.py",
]


@pytest.mark.parametrize("script", OFFLINE_SCRIPTS)
def test_offline_script_runs(script: str):
    result = subprocess.run(
        [sys.executable, str(ROOT / script)],
        capture_output=True, text=True, timeout=120,
        env={"PYTHONWARNINGS": "error::SyntaxWarning", "PATH": "/usr/bin:/bin"},
    )
    assert result.returncode == 0, f"{script} failed:\n{result.stderr}"


def test_all_sources_compile():
    """Every .py file in the repo must at least byte-compile without warnings."""
    files = [
        p for p in ROOT.rglob("*.py")
        if ".venv" not in p.parts and ".git" not in p.parts
    ]
    result = subprocess.run(
        [sys.executable, "-W", "error::SyntaxWarning", "-m", "compileall", "-q", *map(str, files)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_toy_ragas_metrics_reward_a_correct_answer():
    """Regression: the hand-rolled metrics used to return 0.0 for a perfect answer."""
    sys.path.insert(0, str(ROOT / "advance-rag" / "ragas"))
    import importlib
    demo = importlib.import_module("01_ragas_demo")

    assert demo.faithfulness(demo.generated_answer, demo.retrieved_docs) == 1.0
    assert demo.context_recall(demo.retrieved_docs, demo.ground_truth_answer) == 1.0
    # exactly one of the three retrieved docs is relevant
    assert abs(demo.context_precision(demo.retrieved_docs, demo.ground_truth_answer) - 1 / 3) < 1e-9
